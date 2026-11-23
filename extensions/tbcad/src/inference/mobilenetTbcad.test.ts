import {
  formatOrtError,
  prepareOnnxModelBytes,
  preprocessDicomToTensor,
  TBCADAnalysisError,
  TBCAD_INPUT_SIZE,
  TBCAD_THRESHOLD_PROB,
  TBCAD_THRESHOLD_SCORE,
} from './mobilenetTbcad';

jest.mock('@cornerstonejs/core', () => ({
  cache: { getImage: jest.fn() },
  getEnabledElement: jest.fn(),
  getEnabledElements: jest.fn(() => []),
  metaData: { get: jest.fn() },
  utilities: {
    resolveWasmBasePath: jest.fn(() => '/ort/'),
    resolveApplicationUrl: jest.fn((p: string) => `/${p}`),
  },
}));

jest.mock('onnxruntime-web', () => ({
  env: { wasm: {} },
  Tensor: jest.fn(),
  InferenceSession: { create: jest.fn() },
}));

describe('TB-CAD MobileNetV2 preprocessing & calibration', () => {
  const planeSize = TBCAD_INPUT_SIZE * TBCAD_INPUT_SIZE;
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];

  it('uses calibrated clinical threshold tau* = 0.67 (67/100)', () => {
    expect(TBCAD_THRESHOLD_PROB).toBe(0.67);
    expect(TBCAD_THRESHOLD_SCORE).toBe(67);
  });

  it('scales MONOCHROME2 pixels to [0, 1], resizes to 224x224, replicates 3 channels, and applies ImageNet norm', () => {
    const width = 448;
    const height = 448;
    const pixelData = new Uint16Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        // Left half = 1000 (min -> 0.0), right half = 3000 (max -> 1.0)
        pixelData[y * width + x] = x < width / 2 ? 1000 : 3000;
      }
    }

    const tensor = preprocessDicomToTensor({
      imageId: 'test-m2',
      width,
      height,
      pixelData,
      numberOfComponents: 1,
      isMonochrome1: false,
      slope: 1,
      intercept: 0,
    });

    expect(tensor).toBeInstanceOf(Float32Array);
    expect(tensor.length).toBe(3 * planeSize);

    // Far left pixel (col 0) should be normalized from 0.0
    for (let c = 0; c < 3; c++) {
      const val = tensor[c * planeSize];
      expect(val).toBeCloseTo((0 - mean[c]) / std[c], 4);
    }

    // Far right pixel (col 223) should be normalized from 1.0
    for (let c = 0; c < 3; c++) {
      const val = tensor[c * planeSize + (TBCAD_INPUT_SIZE - 1)];
      expect(val).toBeCloseTo((1 - mean[c]) / std[c], 4);
    }
  });

  it('inverts MONOCHROME1 pixels so dense structures stay bright like MONOCHROME2', () => {
    const width = 224;
    const height = 224;
    const pixelData = new Uint16Array(width * height);
    pixelData.fill(4095);
    for (let x = 0; x < width; x++) {
      pixelData[x] = 0;
    }

    const tensor = preprocessDicomToTensor({
      imageId: 'test-m1',
      width,
      height,
      pixelData,
      numberOfComponents: 1,
      isMonochrome1: true,
      slope: 1,
      intercept: 0,
    });

    // Pixel (0, 0) was min (0) -> inverted to 1.0
    expect(tensor[0]).toBeCloseTo((1 - mean[0]) / std[0], 5);
    // Pixel (0, 223) was max (4095) -> inverted to 0.0
    expect(tensor[(height - 1) * width]).toBeCloseTo((0 - mean[0]) / std[0], 5);
  });

  it('handles constant-value images safely without NaN', () => {
    const pixelData = new Uint16Array(224 * 224).fill(512);
    const tensor = preprocessDicomToTensor({
      imageId: 'test-flat',
      width: 224,
      height: 224,
      pixelData,
      numberOfComponents: 1,
      isMonochrome1: false,
      slope: 1,
      intercept: 0,
    });

    expect(Number.isFinite(tensor[0])).toBe(true);
    expect(tensor[0]).toBeCloseTo((0 - mean[0]) / std[0], 5);
  });
});

function encodeStringEntry(key: string, value: string): number[] {
  const toBytes = (s: string) => Array.from(s, ch => ch.charCodeAt(0));
  const kb = toBytes(key);
  const vb = toBytes(value);
  return [0x0a, kb.length, ...kb, 0x12, vb.length, ...vb];
}

function buildSyntheticExternalOnnx(irVersion: number): Uint8Array {
  const locEntry = encodeStringEntry('location', 'weights.onnx.data');
  const offEntry = encodeStringEntry('offset', '1');
  const lenEntry = encodeStringEntry('length', '4');

  // TensorProto with external_data (field 13 = tag 0x6a) and data_location=1 (field 14 = tag 0x70)
  const tensorBytes = [
    0x08,
    0x02, // dims: [2]
    0x10,
    0x01, // data_type: FLOAT
    0x6a,
    locEntry.length,
    ...locEntry,
    0x6a,
    offEntry.length,
    ...offEntry,
    0x6a,
    lenEntry.length,
    ...lenEntry,
    0x70,
    0x01, // data_location = EXTERNAL (1)
  ];

  // GraphProto with initializer (field 5 = tag 0x2a)
  const graphBytes = [0x2a, tensorBytes.length, ...tensorBytes];

  // ModelProto with ir_version (field 1 = tag 0x08) and graph (field 7 = tag 0x3a)
  return new Uint8Array([0x08, irVersion, 0x3a, graphBytes.length, ...graphBytes]);
}

describe('TB-CAD ONNX IR & external data compatibility helpers', () => {
  it('formats numeric WASM exceptions clearly without hiding behind generic fallback', () => {
    const msg = formatOrtError(9400304);
    expect(msg).toContain('9400304');
    expect(msg).toContain('IR <= 9');
  });

  it('leaves IR<=9 models without external data untouched', async () => {
    const simpleModel = new Uint8Array([0x08, 0x08]); // ir_version = 8, no graph
    const loader = jest.fn();
    const result = await prepareOnnxModelBytes(simpleModel, loader);
    expect(result).toBe(simpleModel);
    expect(loader).not.toHaveBeenCalled();
  });

  it('downgrades IR 10 -> 9 and inlines external_data slices into TensorProto.raw_data', async () => {
    const onnxBytes = buildSyntheticExternalOnnx(10);
    const extBytes = new Uint8Array([0x99, 0x11, 0x22, 0x33, 0x44, 0xaa]);

    const prepared = await prepareOnnxModelBytes(onnxBytes, async loc => {
      expect(loc).toBe('weights.onnx.data');
      return extBytes;
    });

    // ir_version downgraded from 10 to 9
    expect(prepared[0]).toBe(0x08);
    expect(prepared[1]).toBe(0x09);

    // raw_data field 9 (tag 0x4a, len 4, bytes [0x11, 0x22, 0x33, 0x44]) is present
    const seq = Array.from(prepared);
    const idx = seq.findIndex(
      (b, i) =>
        b === 0x4a &&
        seq[i + 1] === 0x04 &&
        seq[i + 2] === 0x11 &&
        seq[i + 3] === 0x22 &&
        seq[i + 4] === 0x33 &&
        seq[i + 5] === 0x44
    );
    expect(idx).toBeGreaterThan(-1);
  });

  it('throws TBCADAnalysisError if external_data slice exceeds file length', async () => {
    const onnxBytes = buildSyntheticExternalOnnx(10);
    await expect(
      prepareOnnxModelBytes(onnxBytes, async () => new Uint8Array([0x01, 0x02]))
    ).rejects.toBeInstanceOf(TBCADAnalysisError);
  });
});
