#!/usr/bin/env python3
"""
Exporta MobileNetV2_w5.pth (PyTorch) a formato ONNX con dos salidas en una sola pasada:
  - prob: probabilidad escalar [1, 1] tras torch.sigmoid(logit)
  - cam:  mapa de activacion de clase [1, 1, 224, 224] en [0, 1] calculado directamente
          desde model.features[-1] ([1, 1280, 7, 7]) y model.classifier.weight ([1, 1280]).

Uso:
  python3 extensions/tbcad/scripts/export_onnx.py \
    --weights /ruta/a/MobileNetV2_w5.pth \
    --output platform/app/public/models/tbcad_mobilenetv2.onnx
"""

import argparse
import inspect
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def load_mobilenetv2(weights_path: Path) -> nn.Module:
    """Carga MobileNetV2 con classifier = nn.Linear(1280, 1) desde un checkpoint .pth."""
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False

    checkpoint = torch.load(weights_path, **load_kwargs)

    if isinstance(checkpoint, nn.Module):
        model = checkpoint
        model.eval()
        return model

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Formato de checkpoint no soportado: {type(checkpoint)}")

    # Soportar tanto state_dict plano como diccionarios envueltos
    for key in ("model_state_dict", "state_dict", "model"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            state_dict = checkpoint[key]
            break
    else:
        state_dict = checkpoint

    # Remover prefijo 'module.' si el modelo fue entrenado con DataParallel
    cleaned_state_dict = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }

    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Linear(1280, 1)
    model.load_state_dict(cleaned_state_dict, strict=True)
    model.eval()
    return model


class TBCADMobileNetV2ONNX(nn.Module):
    """Wrapper exportable a ONNX que retorna (prob, cam) sin backpropagation."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.features = backbone.features

        if isinstance(backbone.classifier, nn.Linear):
            self.classifier = backbone.classifier
        elif isinstance(backbone.classifier, nn.Sequential):
            linears = [m for m in backbone.classifier.modules() if isinstance(m, nn.Linear)]
            if len(linears) != 1:
                raise ValueError(
                    f"Se esperaba una unica capa nn.Linear en classifier, encontradas: {len(linears)}"
                )
            self.classifier = linears[0]
        else:
            raise TypeError(f"Tipo de classifier no soportado: {type(backbone.classifier)}")

        if self.classifier.in_features != 1280 or self.classifier.out_features != 1:
            raise ValueError(
                f"Se esperaba nn.Linear(1280, 1), recibido: "
                f"nn.Linear({self.classifier.in_features}, {self.classifier.out_features})"
            )

    def forward(self, x: torch.Tensor):
        # 1) Feature map objetivo: salida de model.features[-1] -> [1, 1280, 7, 7] (con ReLU6)
        feat = self.features(x)

        # 2) Rama de clasificacion exacta de torchvision MobileNetV2
        pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)  # [1, 1280]
        logit = self.classifier(pooled)                          # [1, 1]
        prob = torch.sigmoid(logit)                              # [1, 1]

        # 3) Rama CAM directa: suma ponderada por classifier.weight ([1, 1280]) -> ReLU -> 224x224
        cam_weights = self.classifier.weight.view(1, 1280, 1, 1)
        cam = F.conv2d(feat, cam_weights, bias=None)             # [1, 1, 7, 7]
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)

        # Normalizacion min-max segura a [0, 1]
        cam_min = torch.min(cam)
        cam_max = torch.max(cam)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)       # [1, 1, 224, 224]

        return prob, cam


def export_model(weights_path: Path, output_path: Path, opset: int) -> None:
    model = load_mobilenetv2(weights_path)
    wrapper = TBCADMobileNetV2ONNX(model)
    wrapper.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    export_kwargs = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["prob", "cam"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        pt_prob, pt_cam = wrapper(dummy_input)
        torch.onnx.export(wrapper, dummy_input, str(output_path), **export_kwargs)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"ONNX exportado correctamente en: {output_path} ({size_mb:.2f} MB)")

    try:
        import onnx

        onnx_model = onnx.load(str(output_path), load_external_data=True)
        if onnx_model.ir_version > 9:
            onnx_model.ir_version = 9
        onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)
        onnx.checker.check_model(onnx_model)
        print(f"Verificacion estructural ONNX (IR v{onnx_model.ir_version}, archivo unico): OK")
    except ImportError:
        print("Nota: instala 'onnx' si deseas validar el grafo exportado.")

    try:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_prob, ort_cam = session.run(None, {"input": dummy_input.numpy()})
        prob_diff = float(np.max(np.abs(pt_prob.numpy() - ort_prob)))
        cam_diff = float(np.max(np.abs(pt_cam.numpy() - ort_cam)))
        print(f"Verificacion numerica PyTorch vs ONNXRuntime -> max_diff prob={prob_diff:.2e}, cam={cam_diff:.2e}")
    except ImportError:
        print("Nota: instala 'onnxruntime' si deseas verificar equivalencia numerica.")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    default_output = repo_root / "platform" / "app" / "public" / "models" / "tbcad_mobilenetv2.onnx"

    parser = argparse.ArgumentParser(description="Exporta MobileNetV2_w5.pth a ONNX para TB-CAD.")
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Ruta al archivo .pth entrenado (ej. MobileNetV2_w5.pth).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Ruta de salida del archivo .onnx (por defecto: {default_output}).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=14,
        help="Version de opset ONNX (por defecto: 14).",
    )
    args = parser.parse_args()

    export_model(args.weights.resolve(), args.output.resolve(), args.opset)


if __name__ == "__main__":
    main()
