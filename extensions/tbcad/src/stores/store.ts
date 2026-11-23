import { create } from 'zustand';
import {
  formatOrtError,
  runTBCADAnalysis,
  TBCADAnalysisError,
  TBCAD_INPUT_SIZE,
  TBCAD_THRESHOLD_SCORE,
} from '../inference/mobilenetTbcad';

// ---------------------------------------------------------------------------
// Tipos del dominio TB-CAD
// ---------------------------------------------------------------------------

/** Informe diagnóstico editable generado o redactado manualmente */
export interface TBCADReport {
  tec: string;  // Técnica radiológica
  hall: string; // Hallazgos
  imp: string;  // Impresión diagnóstica
}

/** Registro de discrepancia médico-IA para auditoría */
export interface TBCADDiscrepancy {
  type: string;  // Código de categoría
  txt: string;   // Comentario libre
  cap: boolean;  // ¿Adjuntar captura?
}

/** Fases del ciclo de vida del análisis */
export type TBCADPhase = 'idle' | 'running' | 'done' | 'fail' | 'invalid';

/** Pestañas del panel lateral */
export type TBCADTab = 'res' | 'det';

// ---------------------------------------------------------------------------
// Generador de borrador de informe según resultado real del modelo
// ---------------------------------------------------------------------------

export function buildTBCADReport(
  dacScore: number,
  isAbnormal: boolean,
  modality?: string,
  viewPosition?: string
): TBCADReport {
  const proj = viewPosition ? `, proyección ${viewPosition}` : '';
  const mod = modality || 'CR/DX';
  const tec = `Radiografía de tórax${proj}, adquisición ${mod}. Escala de grises normalizada [0, 1] y redimensionada a 224×224 px para inferencia local TB-CAD (sin filtros de contraste).`;

  if (isAbnormal) {
    return {
      tec,
      hall: '',
      imp: `Puntuación CAD: ${dacScore}/100 (umbral clínico ≥ ${TBCAD_THRESHOLD_SCORE}). Resultado de tamizaje clasificado como anormal según el punto de corte calibrado (τ* = 0.67). Requiere interpretación médica y continuación del algoritmo diagnóstico correspondiente.`,
    };
  }

  return {
    tec,
    hall: 'Campos pulmonares sin opacidades, consolidaciones ni infiltrados sugestivos de TB activa. Silueta cardiomediastínica dentro de límites normales. Ángulos costofrénicos libres. Sin adenopatías hiliares evidentes.',
    imp: `Puntuación CAD: ${dacScore}/100 (umbral clínico ≥ ${TBCAD_THRESHOLD_SCORE}). Resultado de tamizaje clasificado como normal. No se identifican patrones radiológicos sugestivos de tuberculosis pulmonar activa. Se recomienda seguimiento clínico rutinario según protocolo institucional.`,
  };
}

// ---------------------------------------------------------------------------
// Interfaz del store (estado + acciones)
// ---------------------------------------------------------------------------

export interface TBCADState {
  // --- Estado del análisis ---
  phase: TBCADPhase;
  tab: TBCADTab;
  elapsed: number;             // Segundos transcurridos de inferencia
  inferenceStep: number;       // Paso actual (0..3)
  dacScore: number;            // Puntuación DAC (0-100)
  rawProbability: number | null; // Probabilidad sigmoid cruda [0, 1]
  dacThreshold: number;        // Umbral clínico calibrado (67 ↔ τ* = 0.67)
  errorMessage: string | null;
  analyzedImageId: string | null;

  // --- Mapa de calor CAM real ---
  camMap: Float32Array | null;
  camWidth: number;
  camHeight: number;
  heat: boolean;               // Heatmap CAM activo
  opacity: number;             // Opacidad del overlay (10-100)

  // --- Flujo del informe ---
  reviewed: boolean;           // Médico ha confirmado lectura
  report: TBCADReport;

  // --- Estado de guardado ---
  isSaved: boolean;
  isSaving: boolean;
  savedTimestamp: string | null;

  // --- Discrepancias ---
  discrepancyModalOpen: boolean;
  discrepancy: TBCADDiscrepancy;

  // --- Miscelánea ---
  showJson: boolean;
  activeModel: string;
  doctor: { name: string; cmp: string };

  // --- Acciones ---
  setPhase: (phase: TBCADPhase) => void;
  setTab: (tab: TBCADTab) => void;
  startAnalysis: () => Promise<void>;
  cancelAnalysis: () => void;
  toggleHeatmap: () => void;
  setHeatmap: (val: boolean) => void;
  setOpacity: (val: number) => void;

  updateReportField: (field: keyof TBCADReport, value: string) => void;
  setReviewed: (val: boolean) => void;
  saveEvaluation: () => Promise<void>;
  openDiscrepancyModal: () => void;
  closeDiscrepancyModal: () => void;
  setDiscrepancyType: (type: string) => void;
  setDiscrepancyText: (txt: string) => void;
  setDiscrepancyCapture: (cap: boolean) => void;
  submitDiscrepancy: () => void;
  toggleShowJson: () => void;
  resetState: () => void;
}

// ---------------------------------------------------------------------------
// Control de ejecución concurrente y cancelación
// ---------------------------------------------------------------------------

let activeController: AbortController | null = null;
let elapsedTimer: ReturnType<typeof setInterval> | null = null;

function stopActiveExecution(): void {
  if (activeController) {
    activeController.abort();
    activeController = null;
  }
  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

// ---------------------------------------------------------------------------
// Store Zustand — accesible como hook React o con .getState() fuera de React
// ---------------------------------------------------------------------------

export const useTBCADStore = create<TBCADState>((set) => ({
  phase: 'idle',
  tab: 'res',
  elapsed: 0,
  inferenceStep: 0,
  dacScore: 0,
  rawProbability: null,
  dacThreshold: TBCAD_THRESHOLD_SCORE,
  errorMessage: null,
  analyzedImageId: null,

  camMap: null,
  camWidth: TBCAD_INPUT_SIZE,
  camHeight: TBCAD_INPUT_SIZE,
  heat: false,
  opacity: 72,

  reviewed: false,
  report: buildTBCADReport(0, false),
  isSaved: false,
  isSaving: false,
  savedTimestamp: null,

  discrepancyModalOpen: false,
  discrepancy: { type: '', txt: '', cap: true },
  showJson: false,
  activeModel: 'MobileNetV2-w5',
  doctor: { name: 'Dr. Carlos Mendoza Ruiz', cmp: '045678' },

  setPhase: phase => set({ phase }),
  setTab: tab => set({ tab }),

  /** Ejecuta la inferencia real MobileNetV2 ONNX en el navegador */
  startAnalysis: async () => {
    stopActiveExecution();

    const controller = new AbortController();
    activeController = controller;
    const t0 = performance.now();

    set({
      phase: 'running',
      tab: 'res',
      elapsed: 0,
      inferenceStep: 0,
      errorMessage: null,
      heat: false,
      camMap: null,
      rawProbability: null,
      reviewed: false,
      isSaved: false,
      isSaving: false,
      savedTimestamp: null,
      showJson: false,
    });

    elapsedTimer = setInterval(() => {
      if (activeController === controller) {
        set({ elapsed: (performance.now() - t0) / 1000 });
      }
    }, 100);

    try {
      const result = await runTBCADAnalysis({
        signal: controller.signal,
        onStep: step => {
          if (activeController === controller) {
            set({ inferenceStep: step });
          }
        },
      });

      if (activeController !== controller || controller.signal.aborted) {
        return;
      }

      if (elapsedTimer) {
        clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
      activeController = null;

      set({
        phase: 'done',
        tab: 'res',
        elapsed: result.elapsedSec,
        inferenceStep: 3,
        dacScore: result.dacScore,
        rawProbability: result.prob,
        camMap: result.cam,
        camWidth: result.camWidth,
        camHeight: result.camHeight,
        analyzedImageId: result.imageId,
        heat: result.isAbnormal,
        report: buildTBCADReport(
          result.dacScore,
          result.isAbnormal,
          result.modality,
          result.viewPosition
        ),
      });
    } catch (err) {
      if (controller.signal.aborted || (err instanceof Error && err.name === 'AbortError')) {
        return;
      }

      if (elapsedTimer) {
        clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
      if (activeController === controller) {
        activeController = null;
      }

      const kind = err instanceof TBCADAnalysisError ? err.kind : 'fail';
      const message = formatOrtError(err);
      console.error('[TB-CAD]', err);

      set({
        phase: kind,
        errorMessage: message,
        heat: false,
        camMap: null,
      });
    }
  },

  cancelAnalysis: () => {
    stopActiveExecution();
    set({ phase: 'idle', elapsed: 0, inferenceStep: 0, errorMessage: null });
  },

  toggleHeatmap: () => set(s => ({ heat: s.camMap ? !s.heat : false })),
  setHeatmap: val => set(s => ({ heat: s.camMap ? val : false })),
  setOpacity: opacity => set({ opacity }),

  updateReportField: (field, value) => set(s => ({ report: { ...s.report, [field]: value } })),

  setReviewed: reviewed => set({ reviewed }),

  saveEvaluation: async () => {
    set({ isSaving: true });
    await new Promise(r => setTimeout(r, 400));
    set({
      isSaving: false,
      isSaved: true,
      savedTimestamp: new Date().toLocaleString('es-PE'),
    });
  },

  openDiscrepancyModal: () => set({ discrepancyModalOpen: true }),
  closeDiscrepancyModal: () => set({ discrepancyModalOpen: false }),
  setDiscrepancyType: type => set(s => ({ discrepancy: { ...s.discrepancy, type } })),
  setDiscrepancyText: txt => set(s => ({ discrepancy: { ...s.discrepancy, txt } })),
  setDiscrepancyCapture: cap => set(s => ({ discrepancy: { ...s.discrepancy, cap } })),
  submitDiscrepancy: () => set({ discrepancyModalOpen: false }),

  toggleShowJson: () => set(s => ({ showJson: !s.showJson })),

  resetState: () => {
    stopActiveExecution();
    set({
      phase: 'idle',
      tab: 'res',
      elapsed: 0,
      inferenceStep: 0,
      dacScore: 0,
      rawProbability: null,
      errorMessage: null,
      analyzedImageId: null,
      camMap: null,
      camWidth: TBCAD_INPUT_SIZE,
      camHeight: TBCAD_INPUT_SIZE,
      heat: false,
      opacity: 72,
      reviewed: false,
      report: buildTBCADReport(0, false),
      isSaved: false,
      isSaving: false,
      discrepancyModalOpen: false,
      showJson: false,
      savedTimestamp: null,
    });
  },
}));
