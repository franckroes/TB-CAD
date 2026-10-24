import React, { useEffect } from 'react';
import { EVENTS, getEnabledElement } from '@cornerstonejs/core';
import { useTBCADStore } from './stores/store';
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
  Select,
  SelectTrigger,
  SelectValue,
  SelectContent,
  SelectItem,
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
// Pasos de la inferencia (para mostrar en phase === 'running')
// ---------------------------------------------------------------------------
const INFERENCE_STEPS = [
  'Verificación de integridad DICOM',
  'Preprocesamiento de contraste (CLAHE)',
  'Inferencia local en CPU/GPU',
  'Generación de mapa y borrador diagnóstico',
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


// ---------------------------------------------------------------------------
// Hotspots del mapa de calor — coordenadas en fracción de la imagen DICOM
// [fx, fy] = fracción de ancho/alto de la imagen (0-1)
// [rx, ry] = radio de la elipse también como fracción de las dimensiones
// ---------------------------------------------------------------------------
const HEATMAP_HOTSPOTS = [
  { fx: 0.38, fy: 0.28, rx: 0.20, ry: 0.14, r: 255, g: 30,  b: 0,   a: 0.90 },
  { fx: 0.63, fy: 0.22, rx: 0.13, ry: 0.09, r: 255, g: 80,  b: 0,   a: 0.70 },
  { fx: 0.41, fy: 0.40, rx: 0.08, ry: 0.06, r: 255, g: 200, b: 0,   a: 0.45 },
] as const;

const HEATMAP_ID = 'tbcad-heatmap-overlay';

// ---------------------------------------------------------------------------
// Dibuja los hotspots en el canvas overlay usando las coordenadas actuales
// del viewport de Cornerstone (pan + zoom sincronizado)
// ---------------------------------------------------------------------------
function drawHeatmap(canvas: HTMLCanvasElement, element: HTMLElement, opacity: number) {
  const enabled = getEnabledElement(element);
  if (!enabled?.viewport) return;

  const { viewport } = enabled;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // Tamaño del canvas = tamaño CSS del elemento (sin escalar por dpr para overlay)
  canvas.width  = element.clientWidth;
  canvas.height = element.clientHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Dimensiones de la imagen para convertir fracciones → índices
  const imageData = (viewport as any).getImageData?.();
  if (!imageData?.imageData) return;
  const dims = imageData.imageData.getDimensions() as [number, number, number];
  const [imgW, imgH] = dims;

  // Escala de un píxel de imagen en coordenadas de canvas (para los radios)
  const worldOrigin = [0, 0, 0] as [number, number, number];
  const worldOneX   = [0, 0, 0] as [number, number, number];
  imageData.imageData.indexToWorld([0, 0, 0], worldOrigin);
  imageData.imageData.indexToWorld([1, 0, 0], worldOneX);
  const c0 = viewport.worldToCanvas(worldOrigin);
  const c1 = viewport.worldToCanvas(worldOneX);
  const pxPerImgPx = Math.sqrt((c1[0] - c0[0]) ** 2 + (c1[1] - c0[1]) ** 2);

  ctx.globalAlpha = opacity / 100;
  ctx.globalCompositeOperation = 'screen';

  for (const spot of HEATMAP_HOTSPOTS) {
    // Centro del hotspot en coordenadas de canvas
    const worldCenter = [0, 0, 0] as [number, number, number];
    imageData.imageData.indexToWorld([spot.fx * imgW, spot.fy * imgH, 0], worldCenter);
    const [cx, cy] = viewport.worldToCanvas(worldCenter);

    // Radio en píxeles de canvas
    const radiusX = spot.rx * imgW * pxPerImgPx;
    const radiusY = spot.ry * imgH * pxPerImgPx;

    // Gradiente radial elíptico (escalamos con save/restore + scale)
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, radiusY / radiusX);

    const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, radiusX);
    grad.addColorStop(0,    `rgba(${spot.r},${spot.g},${spot.b},${spot.a})`);
    grad.addColorStop(0.45, `rgba(${spot.r},${Math.min(spot.g + 90, 255)},${spot.b},${spot.a * 0.6})`);
    grad.addColorStop(1,    'rgba(0,0,0,0)');

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(0, 0, radiusX, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------
// Componente: canvas overlay de mapa de calor sincronizado con Cornerstone
// ---------------------------------------------------------------------------
const HardcodedHeatmap = ({ heat, opacity }: { heat: boolean; opacity: number }) => {

  // Efecto 1: montar/desmontar el canvas y suscribirse a IMAGE_RENDERED
  useEffect(() => {
    if (!heat) {
      document.getElementById(HEATMAP_ID)?.remove();
      return;
    }

    let canvas: HTMLCanvasElement | null = null;
    let element: HTMLElement | null = null;

    const mount = () => {
      element = document.querySelector('.cornerstone-viewport-element') as HTMLElement | null;
      if (!element) return false;

      canvas = document.getElementById(HEATMAP_ID) as HTMLCanvasElement | null;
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

      // Dibujamos inmediatamente con el estado actual
      drawHeatmap(canvas, element, opacity);

      // Nos suscribimos a cada re-render del viewport para redibujar
      const onRender = (evt: Event) => {
        const detail = (evt as CustomEvent).detail;
        const el: HTMLElement = detail?.element ?? element;
        if (canvas) drawHeatmap(canvas, el, opacity);
      };
      element.addEventListener(EVENTS.IMAGE_RENDERED, onRender);

      // Guardamos referencia para cleanup
      (canvas as any).__tbcadCleanup = () => {
        element?.removeEventListener(EVENTS.IMAGE_RENDERED, onRender);
      };
      return true;
    };

    // Reintento si el viewport aún no está montado
    let tries = 0;
    const tryMount = () => {
      if (!mount() && tries < 20) {
        tries++;
        setTimeout(tryMount, 300);
      }
    };
    tryMount();

    return () => {
      const c = document.getElementById(HEATMAP_ID) as any;
      c?.__tbcadCleanup?.();
      c?.remove();
    };
  }, [heat]); // eslint-disable-line react-hooks/exhaustive-deps

  // Efecto 2: redibujar cuando cambia la opacidad sin recrear el canvas
  useEffect(() => {
    const canvas = document.getElementById(HEATMAP_ID) as HTMLCanvasElement | null;
    const element = document.querySelector('.cornerstone-viewport-element') as HTMLElement | null;
    if (canvas && element) drawHeatmap(canvas, element, opacity);
  }, [opacity]);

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

    if (heat) {
      let tries = 0;
      const tryMount = () => {
        const lg = getOrCreate();
        if (!lg && tries < 20) {
          tries++;
          setTimeout(tryMount, 300);
        }
      };
      tryMount();
    } else {
      const lg = document.getElementById(LEGEND_ID);
      lg?.remove();
    }

    return () => {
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
    scenario,
    phase,
    tab,
    elapsed,
    dacScore,
    dacThreshold,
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
    toggleScenario,
  } = useTBCADStore();

  const isAbnormal = dacScore >= dacThreshold;
  const progressPercent = Math.min(100, Math.round((elapsed / 6.2) * 100));
  const currentStep = elapsed < 1.1 ? 0 : elapsed < 2.4 ? 1 : elapsed < 5.1 ? 2 : 3;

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

        extension: [{ url: 'urn:tbcad:ai-evaluation', valueString: `TB-CAD v${activeModel} · DAC ${dacScore} (${isAbnormal ? 'Anormal' : 'Normal'})` }],
      },
      null,
      2
    );

  return (
    <div className="flex h-full w-full flex-col bg-background text-foreground select-none">
      <HardcodedHeatmap heat={heat} opacity={opacity} />
      <HeatmapLegend heat={heat} />

      {/* ── Header ── */}
      <div className="flex items-center justify-between border-b border-border px-3 py-2.5 bg-muted/20">
        <div className="flex items-center gap-2">
          <Badge variant="default" className="font-semibold">TB-CAD</Badge>
          <span className="text-xs text-muted-foreground">v{activeModel}</span>
        </div>
        <Badge variant={isAbnormal && phase === 'done' ? 'destructive' : 'secondary'}>
          {phase === 'done' ? (isAbnormal ? 'Anormal' : 'Normal') : 'Tórax PA'}
        </Badge>
      </div>

      {/* ── Tabs (solo cuando hay resultados) ── */}
      {phase !== 'idle' && phase !== 'running' && (
        <div className="border-b border-border px-3 pt-2 bg-muted/10">
          <Tabs value={tab} onValueChange={val => setTab(val as any)} className="w-full">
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
                    puntuación DAC y se habilitará el mapa de calor explicativo.
                  </p>
                  <Button variant="default" className="w-full" onClick={startAnalysis}>
                    Analizar radiografía
                  </Button>
                  <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                    <Icons.Info className="h-3.5 w-3.5" />
                    <span>Procesamiento local sin dependencia de servicios externos de IA.</span>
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
                    <span>Timeout: 12.0 s</span>
                  </div>

                  <Button variant="outline" size="sm" className="w-full" onClick={cancelAnalysis}>
                    Cancelar análisis
                  </Button>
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
                    <span>Umbral: {dacThreshold}</span>
                    <span>100 (Anormal)</span>
                  </div>

                  {/* Banner de resultado — varía según escenario */}
                  {isAbnormal ? (
                    <div className="rounded border border-destructive/30 bg-destructive/10 p-2 text-xs text-destructive">
                      <div className="font-semibold mb-0.5">Resultado de tamizaje anormal</div>
                      <p className="text-[11px] leading-tight">
                        La puntuación CAD supera el umbral configurado. Se recomienda continuar la evaluación diagnóstica según el protocolo correspondiente.
                      </p>
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {/* Banner verde — resultado negativo */}
                      <div className="rounded border border-primary/30 bg-primary/10 p-2 text-xs text-primary">
                        <div className="font-semibold mb-0.5 flex items-center gap-1">
                          <Icons.StatusSuccess className="h-3.5 w-3.5" />
                          Resultado de tamizaje normal
                        </div>
                        <p className="text-[11px] leading-tight text-primary/80">
                          La puntuación CAD se encuentra por debajo del umbral. No se identifican patrones radiológicos sugestivos de TB activa.
                        </p>
                      </div>

                      {/* Recomendaciones de seguimiento */}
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
                      <Label>Mostrar mapa de calor</Label>
                      <Switch checked={heat} onCheckedChange={toggleHeatmap} />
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

                {/* Acciones finales (Fuera de subviñeta) */}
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

                <div className="w-full pt-4">
                  <Button variant="outline" size="sm" className="w-full" onClick={toggleShowJson}>
                    {showJson ? 'Ocultar' : 'Ver datos estructurados (FHIR)'}
                  </Button>
                  {showJson && (
                    <pre className="mt-2 p-2 text-left rounded border border-border bg-muted/40 text-[10px] font-mono overflow-x-auto max-h-48 text-muted-foreground">
                      {getFhirJson()}
                    </pre>
                  )}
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
                  ['Modelo', 'TB-CAD-CXR'],
                  ['Versión', `v${activeModel}`],
                  ['Modalidad', 'CXR AP/PA'],
                  ['Población objetivo', '≥ 15 años'],
                  ['Fecha de inferencia', new Date().toLocaleDateString('es-PE')],
                  ['Tiempo de procesamiento', `${elapsed.toFixed(1)} s`],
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
        {/* [PROTOTIPO] Toggle oculto — clic para alternar escenario Normal / Anormal */}
        <button
          onClick={toggleScenario}
          title={`[Prototipo] Escenario: ${scenario}`}
          className={
            'shrink-0 w-3 h-3 rounded-full opacity-20 hover:opacity-60 transition-opacity cursor-pointer border-0 outline-none ' +
            (scenario === 'normal' ? 'bg-primary' : 'bg-amber-500')
          }
        />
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
