import { create } from 'zustand';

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
export type TBCADTab = 'res' | 'inf' | 'det';

/** Escenario de prototipo — controla si el resultado es anormal o normal */
export type TBCADScenario = 'abnormal' | 'normal';

// ---------------------------------------------------------------------------
// Datos de ejemplo (sustituir por llamada real al modelo ONNX)
// ---------------------------------------------------------------------------

export const DEFAULT_REPORT_ABNORMAL: TBCADReport = {
  tec: 'Radiografía de tórax, proyección posteroanterior (PA), adquisición CR. Imagen con ajuste de contraste (CLAHE) para el análisis asistido.',
  hall: '',
  imp: 'Puntuación CAD: 87/100. Resultado de tamizaje clasificado como anormal según el umbral configurado. Requiere interpretación médica y continuación del algoritmo diagnóstico correspondiente.',
};

export const DEFAULT_REPORT_NORMAL: TBCADReport = {
  tec: 'Radiografía de tórax, proyección posteroanterior (PA), adquisición CR. Imagen con ajuste de contraste (CLAHE) para el análisis asistido.',
  hall: 'Campos pulmonares sin opacidades, consolidaciones ni infiltrados sugestivos de TB activa. Silueta cardiomediastínica dentro de límites normales. Ángulos costofrénicos libres. Sin adenopatías hiliares evidentes.',
  imp: 'Puntuación CAD: 12/100. Resultado de tamizaje clasificado como normal. No se identifican hallazgos radiológicos sugestivos de tuberculosis pulmonar activa. Se recomienda seguimiento clínico rutinario según protocolo institucional.',
};

// Mantener compatibilidad con código existente
export const DEFAULT_REPORT = DEFAULT_REPORT_ABNORMAL;

// ---------------------------------------------------------------------------
// Interfaz del store (estado + acciones)
// ---------------------------------------------------------------------------

export interface TBCADState {
  // --- Escenario de prototipo ---
  scenario: TBCADScenario;

  // --- Estado del análisis ---
  phase: TBCADPhase;
  tab: TBCADTab;
  elapsed: number;       // Segundos transcurridos de inferencia
  dacScore: number;      // Puntuación DAC (0-100)
  dacThreshold: number;  // Umbral de clasificación (≥ → anormal)

  // --- Controles visuales de viewport ---
  heat: boolean;            // Heatmap Grad-CAM activo
  opacity: number;          // Opacidad del overlay (10-100)

  // --- Flujo del informe ---
  reviewed: boolean;  // Médico ha confirmado lectura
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
  setElapsed: (elapsed: number) => void;
  startAnalysis: () => void;
  cancelAnalysis: () => void;
  toggleHeatmap: () => void;
  setHeatmap: (val: boolean) => void;
  setOpacity: (val: number) => void;
  toggleScenario: () => void;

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
// Timer interno para simular la inferencia (reemplazar por llamada ONNX real)
// ---------------------------------------------------------------------------

let runTimer: ReturnType<typeof setInterval> | null = null;

// ---------------------------------------------------------------------------
// Store Zustand — accesible como hook React o con .getState() fuera de React
// ---------------------------------------------------------------------------

export const useTBCADStore = create<TBCADState>((set, get) => ({
  scenario: 'abnormal',
  phase: 'idle',
  tab: 'res',
  elapsed: 0,
  dacScore: 87,
  dacThreshold: 50,
  heat: false,
  opacity: 72,
  reviewed: false,
  report: { ...DEFAULT_REPORT_ABNORMAL },
  isSaved: false,
  isSaving: false,
  discrepancyModalOpen: false,
  showJson: false,
  discrepancy: { type: '', txt: '', cap: true },
  activeModel: '1.3.0',
  doctor: { name: 'Dr. Carlos Mendoza Ruiz', cmp: '045678' },
  savedTimestamp: null,

  setPhase: phase => set({ phase }),
  setTab: tab => set({ tab }),
  setElapsed: elapsed => set({ elapsed }),

  /** Inicia el temporizador de simulación de inferencia local */
  startAnalysis: () => {
    if (runTimer) clearInterval(runTimer);
    const { scenario } = get();
    const t0 = performance.now();
    set({ phase: 'running', elapsed: 0, tab: 'res', heat: false });
    runTimer = setInterval(() => {
      const elapsed = (performance.now() - t0) / 1000;
      if (elapsed >= 6.2) {
        if (runTimer) clearInterval(runTimer);
        runTimer = null;
        // Al finalizar la inferencia, fijar el score según escenario
        const isNormal = scenario === 'normal';
        set({
          phase: 'done',
          elapsed: 6.2,
          tab: 'res',
          dacScore: isNormal ? 12 : 87,
          report: isNormal ? { ...DEFAULT_REPORT_NORMAL } : { ...DEFAULT_REPORT_ABNORMAL },
        });
      } else {
        set({ elapsed });
      }
    }, 100);
  },

  cancelAnalysis: () => {
    if (runTimer) { clearInterval(runTimer); runTimer = null; }
    set({ phase: 'idle', elapsed: 0 });
  },

  toggleHeatmap: () => set(s => ({ heat: !s.heat })),
  setHeatmap: val => set({ heat: val }),
  setOpacity: opacity => set({ opacity }),

  /**
   * [PROTOTIPO] Alterna entre escenario anormal (TB detectada) y normal (sin TB).
   * Resetea el estado de análisis para poder re-ejecutar el flujo correspondiente.
   */
  toggleScenario: () => {
    const { scenario } = get();
    const next: TBCADScenario = scenario === 'abnormal' ? 'normal' : 'abnormal';
    if (runTimer) { clearInterval(runTimer); runTimer = null; }
    set({
      scenario: next,
      phase: 'idle',
      tab: 'res',
      elapsed: 0,
      heat: false,
      dacScore: next === 'normal' ? 12 : 87,
      report: next === 'normal' ? { ...DEFAULT_REPORT_NORMAL } : { ...DEFAULT_REPORT_ABNORMAL },
      reviewed: false,
      isSaved: false,
      isSaving: false,
      savedTimestamp: null,
      discrepancyModalOpen: false,
      showJson: false,
    });
  },

  updateReportField: (field, value) => set(s => ({ report: { ...s.report, [field]: value } })),

  setReviewed: reviewed => set({ reviewed }),

  saveEvaluation: async () => {
    set({ isSaving: true });
    await new Promise(r => setTimeout(r, 800));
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
    if (runTimer) { clearInterval(runTimer); runTimer = null; }
    set({
      scenario: 'abnormal',
      phase: 'idle',
      tab: 'res',
      elapsed: 0,
      heat: false,
      opacity: 72,
      reviewed: false,
      report: { ...DEFAULT_REPORT_ABNORMAL },
      isSaved: false,
      isSaving: false,
      discrepancyModalOpen: false,
      showJson: false,
      savedTimestamp: null,
    });
  },
}));
