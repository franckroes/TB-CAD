import React, { useEffect, useRef } from 'react';
import { EVENTS, getEnabledElement } from '@cornerstonejs/core';
import { useTBCADStore, TBCADTab } from './stores/store';
import { TBCAD_THRESHOLD_PROB } from './inference/mobilenetTbcad';
import {
  Button,
  Badge,
  Label,
  PanelSection,
  ScrollArea,
  Switch,
  Slider,
  Checkbox,
  Input,
  Tabs,
  TabsList,
  TabsTrigger,
  TabsContent,
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
  ToggleGroup,
  ToggleGroupItem,
  Icons,
} from '@ohif/ui-next';

// ---------------------------------------------------------------------------
// Clase CSS reutilizable para textareas — usa tokens de diseño de OHIF/shadcn
// ---------------------------------------------------------------------------
const textareaClass =
  'w-full rounded-md border border-input bg-background px-3 py-2 text-xs text-foreground ' +
  'placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 ' +
  'focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50 resize-none';

// ---------------------------------------------------------------------------
// Pasos reales de la inferencia (para mostrar en phase === 'running')
// ---------------------------------------------------------------------------
const INFERENCE_STEPS = [
  'Verificación de imagen DICOM en viewport',
  'Preprocesamiento 224×224 (normalización ImageNet)',
  'Inferencia local ONNX (MobileNetV2)',
  'Generación de mapa CAM y borrador diagnóstico',
];

// ---------------------------------------------------------------------------
// Opciones de discrepancia médico-IA
// ---------------------------------------------------------------------------
const DISCREPANCY_OPTIONS = [
  { value: 'dac', label: 'La puntuación DAC no coincide con mi lectura' },
  { value: 'mapa', label: 'El mapa de calor resalta una zona normal' },
  { value: 'texto', label: 'Inconsistencias en el borrador o códigos' },
  { value: 'otro', label: 'Otra discrepancia' },
] as const;

const HEATMAP_ID = 'tbcad-heatmap-overlay';

// ---------------------------------------------------------------------------
// Colormap radiológico (#2244ff -> #00ccff -> #ffff00 -> #ff8800 -> #ff1e1e)
// Coincide con la barra de la leyenda y atenúa activaciones bajas (<= 0.08)
// ---------------------------------------------------------------------------
function valueToHeatmapRgba(v: number): [number, number, number, number] {
  const clamped = Math.min(1, Math.max(0, v));
  if (clamped <= 0.08) {
    return [0, 0, 0, 0];
  }

  const alpha = Math.round(255 * Math.pow((clamped - 0.08) / 0.92, 0.85));

  const stops: ReadonlyArray<[number, number, number, number]> = [
    [0.0, 34, 68, 255],
    [0.25, 0, 204, 255],
    [0.5, 255, 255, 0],
    [0.75, 255, 136, 0],
    [1.0, 255, 30, 30],
  ];

  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, r0, g0, b0] = stops[i];
    const [t1, r1, g1, b1] = stops[i + 1];
    if (clamped <= t1) {
      const f = (clamped - t0) / (t1 - t0);
      return [
        Math.round(r0 + (r1 - r0) * f),
        Math.round(g0 + (g1 - g0) * f),
        Math.round(b0 + (b1 - b0) * f),
        alpha,
      ];
    }
  }

  return [255, 30, 30, alpha];
}

function buildHeatmapOffscreenCanvas(
  camMap: Float32Array,
  width: number,
  height: number
): HTMLCanvasElement {
  const offscreen = document.createElement('canvas');
  offscreen.width = width;
  offscreen.height = height;
  const ctx = offscreen.getContext('2d');
  if (!ctx) {
    return offscreen;
  }

  const imgData = ctx.createImageData(width, height);
  const dst = imgData.data;
  const len = Math.min(camMap.length, width * height);

  for (let i = 0; i < len; i++) {
    const [r, g, b, a] = valueToHeatmapRgba(camMap[i]);
    const p = i * 4;
    dst[p] = r;
    dst[p + 1] = g;
    dst[p + 2] = b;
    dst[p + 3] = a;
  }

  ctx.putImageData(imgData, 0, 0);
  return offscreen;
}

// ---------------------------------------------------------------------------
// Dibuja el mapa CAM real en el canvas overlay usando las coordenadas del
// viewport de Cornerstone (pan, zoom, rotación y flip sincronizados)
// ---------------------------------------------------------------------------
function drawCamHeatmap(
  canvas: HTMLCanvasElement,
  element: HTMLDivElement,
  offscreen: HTMLCanvasElement | null,
  opacity: number
): void {
  const enabled = getEnabledElement(element);
  if (!enabled?.viewport) {
    return;
  }

  const { viewport } = enabled;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }

  canvas.width = element.clientWidth;
  canvas.height = element.clientHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!offscreen || offscreen.width <= 0 || offscreen.height <= 0) {
    return;
  }

  const imageData = (viewport as any).getImageData?.();
  if (!imageData?.imageData) {
    return;
  }
  const dims = imageData.imageData.getDimensions() as [number, number, number];
  const [imgW, imgH] = dims;
  if (imgW <= 0 || imgH <= 0) {
    return;
  }

  const world00 = [0, 0, 0] as [number, number, number];
  const world10 = [0, 0, 0] as [number, number, number];
  const world01 = [0, 0, 0] as [number, number, number];
  imageData.imageData.indexToWorld([0, 0, 0], world00);
  imageData.imageData.indexToWorld([imgW, 0, 0], world10);
  imageData.imageData.indexToWorld([0, imgH, 0], world01);

  const p00 = viewport.worldToCanvas(world00);
  const p10 = viewport.worldToCanvas(world10);
  const p01 = viewport.worldToCanvas(world01);

  ctx.save();
  ctx.setTransform(
    (p10[0] - p00[0]) / offscreen.width,
    (p10[1] - p00[1]) / offscreen.width,
    (p01[0] - p00[0]) / offscreen.height,
    (p01[1] - p00[1]) / offscreen.height,
    p00[0],
    p00[1]
  );
  ctx.globalAlpha = opacity / 100;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(offscreen, 0, 0);
  ctx.restore();
}

// ---------------------------------------------------------------------------
// Componente: canvas overlay del mapa CAM real sincronizado con Cornerstone
// ---------------------------------------------------------------------------
const CAMHeatmapOverlay = ({
  heat,
  camMap,
  camWidth,
  camHeight,
  opacity,
}: {
  heat: boolean;
  camMap: Float32Array | null;
  camWidth: number;
  camHeight: number;
  opacity: number;
}) => {
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const opacityRef = useRef(opacity);

  useEffect(() => {
    offscreenRef.current = camMap ? buildHeatmapOffscreenCanvas(camMap, camWidth, camHeight) : null;
    const canvas = document.getElementById(HEATMAP_ID) as HTMLCanvasElement | null;
    const element = document.querySelector('.cornerstone-viewport-element') as HTMLDivElement | null;
    if (canvas && element) {
      drawCamHeatmap(canvas, element, offscreenRef.current, opacityRef.current);
    }
  }, [camMap, camWidth, camHeight]);

  useEffect(() => {
    opacityRef.current = opacity;
    const canvas = document.getElementById(HEATMAP_ID) as HTMLCanvasElement | null;
    const element = document.querySelector('.cornerstone-viewport-element') as HTMLDivElement | null;
    if (canvas && element) {
      drawCamHeatmap(canvas, element, offscreenRef.current, opacity);
    }
  }, [opacity]);

  useEffect(() => {
    if (!heat) {
      document.getElementById(HEATMAP_ID)?.remove();
      return;
    }

    let active = true;

    const mount = (): boolean => {
      const element = document.querySelector('.cornerstone-viewport-element') as HTMLDivElement | null;
      if (!element) {
        return false;
      }

      let canvas = document.getElementById(HEATMAP_ID) as HTMLCanvasElement | null;
      if (!canvas) {
        canvas = document.createElement('canvas');
        canvas.id = HEATMAP_ID;
        Object.assign(canvas.style, {
          position: 'absolute',
          inset: '0',
          width: '100%',
          height: '100%',
          pointerEvents: 'none',
          zIndex: '9999',
        });
        element.appendChild(canvas);
      }

      drawCamHeatmap(canvas, element, offscreenRef.current, opacityRef.current);

      const onRender = (evt: Event) => {
        const detail = (evt as CustomEvent).detail;
        const el: HTMLDivElement = detail?.element ?? element;
        if (canvas) {
          drawCamHeatmap(canvas, el, offscreenRef.current, opacityRef.current);
        }
      };
      element.addEventListener(EVENTS.IMAGE_RENDERED, onRender);

      (canvas as any).__tbcadCleanup = () => {
        element.removeEventListener(EVENTS.IMAGE_RENDERED, onRender);
      };
      return true;
    };

    const tryMount = (attempt: number) => {
      if (!active) {
        return;
      }
      if (!mount() && attempt < 20) {
        setTimeout(() => tryMount(attempt + 1), 300);
      }
    };
    tryMount(0);

    return () => {
      active = false;
      const c = document.getElementById(HEATMAP_ID) as any;
      c?.__tbcadCleanup?.();
      c?.remove();
    };
  }, [heat]);

  return null;
};

// ---------------------------------------------------------------------------
// Leyenda del Mapa de Calor — overlay en esquina inferior-izquierda del viewport
// ---------------------------------------------------------------------------
const LEGEND_ID = 'tbcad-heatmap-legend';

const HeatmapLegend = ({ heat }: { heat: boolean }) => {
  useEffect(() => {
    const getOrCreate = (): HTMLDivElement | null => {
      const el = document.querySelector('.cornerstone-viewport-element') as HTMLElement | null;
      if (!el) return null;

      let legend = document.getElementById(LEGEND_ID) as HTMLDivElement | null;
      if (!legend) {
        legend = document.createElement('div');
        legend.id = LEGEND_ID;

        // Contenedor principal de la leyenda
        Object.assign(legend.style, {
          position: 'absolute',
          bottom: '16px',
          left: '16px',
          zIndex: '10000',
          pointerEvents: 'none',
          display: 'flex',
          flexDirection: 'column',
          gap: '4px',
          background: 'rgba(0,0,0,0.55)',
          backdropFilter: 'blur(4px)',
          borderRadius: '8px',
          padding: '10px 14px',
          minWidth: '130px',
        });

        // Título
        const title = document.createElement('span');
        title.textContent = 'Mapa de calor';
        Object.assign(title.style, {
          color: '#ffffff',
          fontSize: '12px',
          fontWeight: '600',
          letterSpacing: '0.02em',
          marginBottom: '4px',
        });
        legend.appendChild(title);

        // Fila con barra + etiquetas
        const row = document.createElement('div');
        Object.assign(row.style, {
          display: 'flex',
          alignItems: 'stretch',
          gap: '8px',
        });

        // Barra de gradiente vertical (rojo → amarillo → azul)
        const bar = document.createElement('div');
        Object.assign(bar.style, {
          width: '14px',
          minHeight: '64px',
          borderRadius: '4px',
          flexShrink: '0',
          background: 'linear-gradient(to bottom, #ff1e1e 0%, #ff8800 25%, #ffff00 50%, #00ccff 75%, #2244ff 100%)',
        });

        // Columna de etiquetas
        const labels = document.createElement('div');
        Object.assign(labels.style, {
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          flex: '1',
        });

        const topLabel = document.createElement('span');
        topLabel.textContent = 'Alta sospecha';
        Object.assign(topLabel.style, {
          color: '#ffffff',
          fontSize: '11px',
          lineHeight: '1.3',
        });

        const botLabel = document.createElement('span');
        botLabel.textContent = 'Baja sospecha';
        Object.assign(botLabel.style, {
          color: '#ffffff',
          fontSize: '11px',
          lineHeight: '1.3',
        });

        labels.appendChild(topLabel);
        labels.appendChild(botLabel);
        row.appendChild(bar);
        row.appendChild(labels);
        legend.appendChild(row);
        el.appendChild(legend);
      }
      return legend;
    };

    let active = true;

    if (heat) {
      const tryMount = (attempt: number) => {
        if (!active) {
          return;
        }
        const lg = getOrCreate();
        if (!lg && attempt < 20) {
          setTimeout(() => tryMount(attempt + 1), 300);
        }
      };
      tryMount(0);
    } else {
      const lg = document.getElementById(LEGEND_ID);
      lg?.remove();
    }

    return () => {
      active = false;
      const lg = document.getElementById(LEGEND_ID);
      lg?.remove();
    };
  }, [heat]);

  return null;
};

// ---------------------------------------------------------------------------
// Panel principal — componente raíz de la extensión TB-CAD
// ---------------------------------------------------------------------------
export default function TBCADPanel() {
  const {
    phase,
    tab,
    elapsed,
    inferenceStep,
    dacScore,
    rawProbability,
    dacThreshold,
    errorMessage,
    camMap,
    camWidth,
    camHeight,
    heat,
    opacity,
    reviewed,
    report,
    isSaved,
    isSaving,
    savedTimestamp,
    discrepancyModalOpen,
    showJson,
    discrepancy,
    activeModel,
    doctor,
    setTab,
    startAnalysis,
    cancelAnalysis,
    toggleHeatmap,
    setOpacity,
    updateReportField,
    setReviewed,
    saveEvaluation,
    openDiscrepancyModal,
    closeDiscrepancyModal,
    setDiscrepancyType,
    setDiscrepancyText,
    setDiscrepancyCapture,
    submitDiscrepancy,
    toggleShowJson,
    resetState,
  } = useTBCADStore();

  const isAbnormal =
    rawProbability !== null ? rawProbability >= TBCAD_THRESHOLD_PROB : dacScore >= dacThreshold;
  const progressPercent = Math.min(
    95,
    Math.round(((inferenceStep + 0.5) / INFERENCE_STEPS.length) * 100)
  );
  const currentStep = inferenceStep;

  const getFhirJson = () =>
    JSON.stringify(
      {
        resourceType: 'DiagnosticReport',
        status: 'final',
        category: [{ coding: [{ system: 'http://terminology.hl7.org/CodeSystem/v2-0074', code: 'RAD', display: 'Radiology' }] }],
        code: { coding: [{ system: 'urn:cpms', code: '71010', display: 'Radiografía de tórax PA' }] },
        effectiveDateTime: new Date().toISOString(),
        issued: new Date().toISOString(),
        performer: [{ reference: `Practitioner/CMP-${doctor.cmp}`, display: doctor.name }],
        conclusion: report.imp,
        extension: [
          {
            url: 'urn:tbcad:ai-evaluation',
            valueString: `TB-CAD ${activeModel} · DAC ${dacScore} (prob=${rawProbability !== null ? rawProbability.toFixed(4) : 'N/A'}, τ*=${TBCAD_THRESHOLD_PROB}, ${isAbnormal ? 'Anormal' : 'Normal'})`,
          },
        ],
      },
      null,
      2
    );

  return (
    <div className="flex h-full w-full flex-col bg-background text-foreground select-none">
      <CAMHeatmapOverlay
        heat={heat}
        camMap={camMap}
        camWidth={camWidth}
        camHeight={camHeight}
        opacity={opacity}
      />
      <HeatmapLegend heat={heat} />

      {/* ── Header ── */}
      <div className="flex items-center justify-between border-b border-border px-3 py-2.5 bg-muted/20">
        <div className="flex items-center gap-2">
          <Badge variant="default" className="font-semibold">TB-CAD</Badge>
          <span className="text-xs text-muted-foreground">{activeModel}</span>
        </div>
        <Badge
          variant={
            (isAbnormal && phase === 'done') || phase === 'fail' || phase === 'invalid'
              ? 'destructive'
              : 'secondary'
          }
        >
          {phase === 'done'
            ? isAbnormal
              ? 'Anormal'
              : 'Normal'
            : phase === 'fail' || phase === 'invalid'
            ? 'Error'
            : 'Tórax PA'}
        </Badge>
      </div>

      {/* ── Tabs (solo cuando hay resultados) ── */}
      {phase === 'done' && (
        <div className="border-b border-border px-3 pt-2 bg-muted/10">
          <Tabs value={tab} onValueChange={val => setTab(val as TBCADTab)} className="w-full">
            <TabsList className="grid w-full grid-cols-2">
              <TabsTrigger value="res">Evaluación</TabsTrigger>
              <TabsTrigger value="det">Detalles</TabsTrigger>
            </TabsList>
            {/* TabsContent vacíos — el contenido se renderiza abajo según tab+phase */}
            <TabsContent value="res" />
            <TabsContent value="det" />
          </Tabs>
        </div>
      )}

      {/* ── Cuerpo scrollable ── */}
      <ScrollArea className="flex-1 min-h-0 px-3 py-2">

        {/* ════ PHASE: IDLE ════ */}
        {phase === 'idle' && (
          <div className="space-y-3 py-1">
            <PanelSection defaultOpen={true}>
              <PanelSection.Header>Verificación del Estudio</PanelSection.Header>
              <PanelSection.Content>
                <div className="space-y-2 p-2 text-xs">
                  {['Paciente en población objetivo (≥15 años)', 'Radiografía de tórax frontal AP/PA', 'Imagen compatible con TB-CAD'].map(msg => (
                    <div key={msg} className="flex items-center gap-2 text-primary">
                      <Icons.StatusSuccess className="h-4 w-4" />
                      <span>{msg}</span>
                    </div>
                  ))}
                </div>
              </PanelSection.Content>
            </PanelSection>

            <PanelSection defaultOpen={true}>
              <PanelSection.Header>Análisis Asistido</PanelSection.Header>
              <PanelSection.Content>
                <div className="space-y-3 p-2 text-xs">
                  <p className="text-muted-foreground leading-relaxed">
                    La imagen se muestra sin alteraciones por defecto. Al iniciar el análisis se calculará la
                    puntuación DAC con MobileNetV2 (umbral τ* = 0.67) y se habilitará el mapa de calor CAM.
                  </p>
                  <Button variant="default" className="w-full" onClick={startAnalysis}>
                    Analizar radiografía
                  </Button>
                  <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                    <Icons.Info className="h-3.5 w-3.5" />
                    <span>Inferencia 100% local en navegador mediante ONNX Runtime Web.</span>
                  </div>
                </div>
              </PanelSection.Content>
            </PanelSection>
          </div>
        )}

        {/* ════ PHASE: RUNNING ════ */}
        {phase === 'running' && (
          <div className="space-y-3 py-2">
            <PanelSection defaultOpen={true}>
              <PanelSection.Header>Procesando Inferencia</PanelSection.Header>
              <PanelSection.Content>
                <div className="space-y-3 p-2 text-xs">
                  <div className="space-y-2">
                    {INFERENCE_STEPS.map((step, idx) => (
                      <div
                        key={idx}
                        className={`flex items-center gap-2 ${
                          idx < currentStep
                            ? 'text-muted-foreground'
                            : idx === currentStep
                            ? 'text-foreground font-medium'
                            : 'text-muted-foreground/50'
                        }`}
                      >
                        <div className="flex h-4 w-4 items-center justify-center">
                          {idx < currentStep ? (
                            <Icons.StatusSuccess className="h-4 w-4 text-primary" />
                          ) : idx === currentStep ? (
                            <Icons.LoadingSpinner className="h-3.5 w-3.5 animate-spin text-primary" />
                          ) : (
                            <div className="h-2 w-2 rounded-full border border-border" />
                          )}
                        </div>
                        <span>{step}</span>
                      </div>
                    ))}
                  </div>

                  <div className="h-1.5 w-full rounded-full bg-muted overflow-hidden">
                    <div className="h-full bg-primary transition-all duration-150" style={{ width: `${progressPercent}%` }} />
                  </div>

                  <div className="flex justify-between text-[11px] text-muted-foreground">
                    <span>{elapsed.toFixed(1)} s</span>
                    <span>ONNX Runtime Web (WASM)</span>
                  </div>

                  <Button variant="outline" size="sm" className="w-full" onClick={cancelAnalysis}>
                    Cancelar análisis
                  </Button>
                </div>
              </PanelSection.Content>
            </PanelSection>
          </div>
        )}

        {/* ════ PHASE: FAIL / INVALID ════ */}
        {(phase === 'fail' || phase === 'invalid') && (
          <div className="space-y-3 py-2">
            <PanelSection defaultOpen={true}>
              <PanelSection.Header>
                {phase === 'invalid' ? 'Estudio no listo' : 'Error de inferencia'}
              </PanelSection.Header>
              <PanelSection.Content>
                <div className="space-y-3 p-2 text-xs">
                  <div className="rounded border border-destructive/40 bg-destructive/10 p-2.5 text-destructive">
                    <div className="font-semibold mb-1">
                      {phase === 'invalid'
                        ? 'No se pudo leer la radiografía activa'
                        : 'No se pudo completar el análisis TB-CAD'}
                    </div>
                    <p className="text-[11px] leading-relaxed break-words">
                      {errorMessage || 'Ocurrió un error inesperado durante la inferencia local.'}
                    </p>
                  </div>
                  <div className="flex gap-2">
                    <Button variant="default" size="sm" className="flex-1" onClick={startAnalysis}>
                      Reintentar
                    </Button>
                    <Button variant="outline" size="sm" className="flex-1" onClick={resetState}>
                      Volver
                    </Button>
                  </div>
                </div>
              </PanelSection.Content>
            </PanelSection>
          </div>
        )}

        {/* ════ PHASE: DONE → TAB RESULTADOS ════ */}
        {phase === 'done' && tab === 'res' && (
          <div className="space-y-3 py-1">
            {!isSaved ? (
              <>
                {/* Puntuación DAC */}
                <PanelSection defaultOpen={true}>
                  <PanelSection.Header>Puntuación DAC</PanelSection.Header>
                  <PanelSection.Content>
                    <div className="p-2 space-y-2.5">
                      <div className="flex items-baseline justify-between">
                        <span className={`text-4xl font-extrabold tracking-tight ${isAbnormal ? 'text-destructive' : 'text-primary'}`}>
                          {dacScore}
                          <span className="text-xs font-normal text-muted-foreground ml-1">/ 100</span>
                        </span>
                        <Badge variant={isAbnormal ? 'destructive' : 'default'}>
                          {isAbnormal ? 'Anormal' : 'Normal'}
                        </Badge>
                      </div>

                      <div className="relative h-2 w-full rounded-full bg-muted overflow-hidden">
                        <div className={`h-full ${isAbnormal ? 'bg-destructive' : 'bg-primary'}`} style={{ width: `${dacScore}%` }} />
                      </div>

                      <div className="flex justify-between text-[11px] text-muted-foreground">
                        <span>0 (Normal)</span>
                        <span>Umbral: {dacThreshold} (τ* = 0.67)</span>
                        <span>100 (Anormal)</span>
                      </div>

                      {/* Banner de resultado — según umbral calibrado 0.67 */}
                      {isAbnormal ? (
                        <div className="rounded border border-destructive/30 bg-destructive/10 p-2 text-xs text-destructive">
                          <div className="font-semibold mb-0.5">Alerta positiva de triaje OMS (≥ 67)</div>
                          <p className="text-[11px] leading-tight">
                            La puntuación CAD supera el umbral clínico calibrado (τ* = 0.67). Se recomienda continuar la evaluación diagnóstica según el protocolo correspondiente.
                          </p>
                        </div>
                      ) : (
                        <div className="space-y-2">
                          <div className="rounded border border-primary/30 bg-primary/10 p-2 text-xs text-primary">
                            <div className="font-semibold mb-0.5 flex items-center gap-1">
                              <Icons.StatusSuccess className="h-3.5 w-3.5" />
                              Resultado de tamizaje normal
                            </div>
                            <p className="text-[11px] leading-tight text-primary/80">
                              La puntuación CAD se encuentra por debajo del umbral (τ* = 0.67). No se identifican patrones radiológicos sugestivos de TB activa.
                            </p>
                          </div>

                          <div className="rounded border border-border bg-muted/20 p-2 text-xs space-y-1">
                            <div className="font-medium text-foreground text-[11px]">Recomendaciones de seguimiento</div>
                            {[
                              'Continuar con seguimiento clínico rutinario.',
                              'Reevaluar si el paciente desarrolla síntomas.',
                              'Documentar resultado en el expediente clínico.',
                            ].map(rec => (
                              <div key={rec} className="flex items-start gap-1.5 text-muted-foreground">
                                <span className="mt-0.5 text-primary">›</span>
                                <span className="text-[11px] leading-tight">{rec}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Controles visuales integrados */}
                      <div className="pt-2 mt-2 border-t border-border/50 space-y-3">
                        <div className="flex items-center justify-between">
                          <Label>Mostrar mapa de calor CAM</Label>
                          <Switch checked={heat} onCheckedChange={toggleHeatmap} disabled={!camMap} />
                        </div>

                        <div className="space-y-1.5 pt-1">
                          <div className="flex justify-between text-[11px] text-muted-foreground">
                            <Label>Opacidad</Label>
                            <span>{opacity}%</span>
                          </div>
                          <Slider
                            value={[opacity]}
                            onValueChange={vals => setOpacity(Number(vals[0]))}
                            onValueCommit={vals => setOpacity(Number(vals[0]))}
                            min={10}
                            max={100}
                            step={1}
                            disabled={!heat}
                            className="cursor-pointer py-2"
                          />
                        </div>
                      </div>
                    </div>
                  </PanelSection.Content>
                </PanelSection>

                {/* Informe radiológico */}
                <div className="space-y-3 pt-2 border-t border-border/50">
                  <PanelSection defaultOpen={true}>
                    <PanelSection.Header>Informe Radiográfico</PanelSection.Header>
                    <PanelSection.Content>
                      <div className="p-2 space-y-2.5 text-xs">
                        <div className="space-y-1">
                          <Label className="text-[11px] text-muted-foreground">Estudio y Técnica</Label>
                          <textarea
                            rows={2}
                            value={report.tec}
                            onChange={e => updateReportField('tec', e.target.value)}
                            className={textareaClass}
                          />
                        </div>
                        <div className="space-y-1">
                          <Label className="text-[11px] text-muted-foreground">Hallazgos</Label>
                          <textarea
                            rows={4}
                            value={report.hall}
                            onChange={e => updateReportField('hall', e.target.value)}
                            className={textareaClass}
                            placeholder="Ingrese los hallazgos radiológicos..."
                          />
                        </div>
                        <div className="space-y-1">
                          <Label className="text-[11px] text-muted-foreground">Conclusión</Label>
                          <textarea
                            rows={3}
                            value={report.imp}
                            onChange={e => updateReportField('imp', e.target.value)}
                            className={textareaClass}
                            placeholder="Ingrese la impresión diagnóstica o conclusión..."
                          />
                        </div>
                      </div>
                    </PanelSection.Content>
                  </PanelSection>

                  {/* Acciones finales */}
                  <div className="px-1 space-y-3 pt-2 text-xs">
                    <div className="rounded border border-border bg-muted/20 p-2.5">
                      <label className="flex items-start gap-2 text-xs cursor-pointer">
                        <Checkbox
                          checked={reviewed}
                          onCheckedChange={checked => setReviewed(!!checked)}
                          className="mt-0.5"
                        />
                        <span className="text-muted-foreground leading-tight">
                          Confirmo la revisión del estudio y valido el informe bajo criterio médico.
                        </span>
                      </label>
                    </div>

                    <div className="flex gap-2 pb-1">
                      <Button
                        variant={isAbnormal ? 'default' : 'outline'}
                        size="sm"
                        className="flex-1"
                        disabled={!reviewed || isSaving}
                        onClick={saveEvaluation}
                      >
                        {isSaving
                          ? 'Guardando...'
                          : isAbnormal
                          ? 'Guardar Evaluación'
                          : 'Archivar como Normal'}
                      </Button>
                      <Button variant="ghost" size="sm" onClick={startAnalysis}>
                        Reanalizar
                      </Button>
                    </div>
                  </div>
                </div>
              </>
            ) : (
              <div className="flex flex-col items-center justify-center p-6 text-center space-y-4 h-full mt-8">
                <div className={`h-12 w-12 rounded-full flex items-center justify-center ${isAbnormal ? 'bg-destructive/10' : 'bg-primary/10'}`}>
                  <Icons.StatusSuccess className={`h-6 w-6 ${isAbnormal ? 'text-destructive' : 'text-primary'}`} />
                </div>
                <div>
                  <h3 className="font-semibold text-lg text-foreground">
                    {isAbnormal ? 'Evaluación enviada' : 'Estudio archivado'}
                  </h3>
                  <p className="text-xs text-muted-foreground mt-1">
                    {isAbnormal
                      ? 'El informe fue recibido correctamente por SIH SALUS.'
                      : 'El resultado normal fue registrado en el expediente clínico.'}
                  </p>
                </div>

                <div className="text-xs text-muted-foreground bg-muted/30 p-3 rounded w-full border border-border/50 text-left space-y-0.5">
                  <div className="font-medium text-foreground text-[11px] mb-2 uppercase tracking-wider">Estado: recepción confirmada</div>
                  <div><strong>Usuario:</strong> {doctor.name} (CMP {doctor.cmp})</div>
                  <div><strong>Fecha/hora:</strong> {savedTimestamp}</div>
                </div>

                <div className="w-full pt-4 space-y-2">
                  <Button variant="outline" size="sm" className="w-full" onClick={toggleShowJson}>
                    {showJson ? 'Ocultar' : 'Ver datos estructurados (FHIR)'}
                  </Button>
                  {showJson && (
                    <pre className="mt-2 p-2 text-left rounded border border-border bg-muted/40 text-[10px] font-mono overflow-x-auto max-h-48 text-muted-foreground">
                      {getFhirJson()}
                    </pre>
                  )}
                  <Button variant="ghost" size="sm" className="w-full" onClick={resetState}>
                    Nuevo análisis
                  </Button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ════ PHASE: DONE → TAB DETALLES ════ */}
        {phase === 'done' && tab === 'det' && (
          <div className="space-y-4 px-1 py-2">
            <div>
              <Label className="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">Transparencia y Trazabilidad</Label>
              <div className="mt-2 p-2 space-y-2 text-xs text-muted-foreground rounded border border-border/50 bg-muted/10">
                {[
                  ['Modelo', activeModel],
                  ['Entrada', '224×224 RGB (ImageNet, sin CLAHE)'],
                  ['Umbral clínico', `${dacThreshold}/100 (τ* = ${TBCAD_THRESHOLD_PROB})`],
                  ['Probabilidad sigmoid', rawProbability !== null ? `${(rawProbability * 100).toFixed(2)}%` : '—'],
                  ['Población objetivo', '≥ 15 años'],
                  ['Fecha de inferencia', new Date().toLocaleDateString('es-PE')],
                  ['Tiempo de procesamiento', `${elapsed.toFixed(2)} s`],
                  ['Puntuación CAD', `${dacScore}/100`],
                ].map(([label, value]) => (
                  <div key={label} className="flex justify-between border-b border-border/40 pb-1 last:border-0 last:pb-0">
                    <span>{label}</span>
                    <span className="text-foreground font-medium">{value}</span>
                  </div>
                ))}

                <div className="mt-3 rounded border border-border bg-muted/30 p-2">
                  <div className="flex items-start gap-1.5">
                    <Icons.Info className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                    <p className="text-[11px] leading-tight text-foreground">
                      <strong>Advertencia:</strong> Este resultado constituye apoyo al tamizaje y no reemplaza la evaluación profesional (D.S. 115-2025-PCM).
                    </p>
                  </div>
                </div>
              </div>
            </div>

            <div className="border-t border-border/50 pt-3">
              <Label className="text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">Reporte de discrepancias</Label>
              <div className="mt-2 text-xs text-muted-foreground space-y-2">
                <p className="leading-tight px-1">
                  Ayúdanos a mejorar el modelo reportando falsos positivos, falsos negativos o fallos de mapa de calor.
                </p>
                <Button variant="outline" size="sm" className="w-full" onClick={openDiscrepancyModal}>
                  Reportar discrepancia
                </Button>
              </div>
            </div>
          </div>
        )}
      </ScrollArea>

      {/* ── Footer disclaimer (RNF-13) ── */}
      <div className="border-t border-border px-3 py-2 bg-muted/20 text-[11px] text-muted-foreground flex items-center gap-1.5">
        <Icons.Info className="h-3.5 w-3.5 shrink-0" />
        <span className="leading-tight flex-1">Borrador de apoyo asistido por IA. Requiere validación médica independiente.</span>
      </div>


      {/* ════ DIALOG: REPORTAR DISCREPANCIA ════ */}
      <Dialog open={discrepancyModalOpen} onOpenChange={open => !open && closeDiscrepancyModal()}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>Reportar Discrepancia</DialogTitle>
            <DialogDescription>
              Registra discordancias observadas para auditoría y mejora continua.
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-3 py-2 text-xs">
            {/* Radio group nativo OHIF mediante ToggleGroup */}
            <div className="space-y-1">
              <Label className="text-muted-foreground">Tipo de discrepancia</Label>
              <ToggleGroup
                type="single"
                value={discrepancy.type}
                onValueChange={val => val && setDiscrepancyType(val)}
                className="flex flex-col items-start gap-1"
              >
                {DISCREPANCY_OPTIONS.map(opt => (
                  <ToggleGroupItem
                    key={opt.value}
                    value={opt.value}
                    className="w-full justify-start h-auto px-3 py-2 text-xs font-normal"
                  >
                    {opt.label}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
            </div>

            <div className="space-y-1">
              <Label className="text-muted-foreground">Comentario adicional (opcional)</Label>
              <Input
                value={discrepancy.txt}
                onChange={e => setDiscrepancyText(e.target.value)}
                placeholder="Detalla la observación..."
              />
            </div>

            <label className="flex items-center gap-2 cursor-pointer">
              <Checkbox
                checked={discrepancy.cap}
                onCheckedChange={checked => setDiscrepancyCapture(!!checked)}
              />
              <span>Adjuntar captura de pantalla actual</span>
            </label>
          </div>

          <DialogFooter>
            <Button variant="ghost" onClick={closeDiscrepancyModal}>Cancelar</Button>
            <Button variant="default" disabled={!discrepancy.type} onClick={submitDiscrepancy}>
              Enviar reporte
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
