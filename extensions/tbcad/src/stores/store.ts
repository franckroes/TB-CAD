import { create } from 'zustand';

// ---------------------------------------------------------------------------
// Tipos del dominio TB-CAD
// ---------------------------------------------------------------------------

/** Zona pulmonar determinante identificada por el modelo Grad-CAM */
export interface TBCADZone {
  name: string;
  desc: string;
  /** Porcentaje de contribución a la puntuación DAC (0-100) */
  value: number;
  /** Color hex para la superposición en viewport */
  color: string;
  /** Rectángulo [x, y, ancho, alto] relativo al canvas de referencia 900x980 */
  rect: [number, number, number, number];
}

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

// ---------------------------------------------------------------------------
// Datos de ejemplo (sustituir por llamada real al modelo ONNX)
// ---------------------------------------------------------------------------

export const DEFAULT_REPORT: TBCADReport = {
  tec: 'Radiografía de tórax, proyección posteroanterior (PA), adquisición CR. Imagen con ajuste de contraste (CLAHE) para el análisis asistido.',
  hall: 'Opacidad de bordes mal definidos en el campo medio-superior del pulmón derecho. Área de menor extensión en el campo superior del pulmón izquierdo. Leve aumento de la trama en el campo inferior derecho. Silueta cardiomediastínica sin alteraciones evidentes.',
  imp: 'Puntuación DAC 87/100 (anormal). Hallazgos que sugieren compromiso pulmonar compatible con tuberculosis. Se recomienda confirmación bacteriológica y correlación clínica.',
};

export const DEFAULT_ZONES: TBCADZone[] = [
  {
    name: 'Pulmón derecho · campo medio-superior',
    desc: 'Lado izquierdo de la imagen (marcador R)',
    value: 58,
    color: '#f0605d',
    rect: [190, 305, 190, 190],
  },
  {
    name: 'Pulmón izquierdo · campo superior',
    desc: 'Lado derecho de la imagen',
    value: 27,
    color: '#f2a93b',
    rect: [545, 305, 110, 110],
  },
  {
    name: 'Pulmón derecho · campo inferior',
    desc: 'Lado izquierdo de la imagen (marcador R)',
    value: 15,
    color: '#5b93f5',
    rect: [225, 545, 90, 90],
  },
];

// ---------------------------------------------------------------------------
// Interfaz del store (estado + acciones)
// ---------------------------------------------------------------------------

export interface TBCADState {
  // --- Estado del análisis ---
  phase: TBCADPhase;
  tab: TBCADTab;
  elapsed: number;       // Segundos transcurridos de inferencia
  dacScore: number;      // Puntuación DAC (0-100)
  dacThreshold: number;  // Umbral de clasificación (≥ → anormal)
  zones: TBCADZone[];

  // --- Controles visuales de viewport ---
  heat: boolean;            // Heatmap Grad-CAM activo
  zonesVisible: boolean;    // Superposición de zonas numeradas
  highlightedZone: number | null;
  opacity: number;          // Opacidad del overlay (10-100)

  // --- Flujo del informe ---
  draftVisible: boolean;
  rejected: boolean;
  manual: boolean;    // Informe redactado manualmente (sin IA)
  reviewed: boolean;  // Médico ha confirmado lectura
  edited: boolean;    // Informe ha sido modificado
  report: TBCADReport;

  // --- Codificación clínica ---
  cieCode: string;
  nets: boolean;   // Solicitud NETLAB
  sigtb: boolean;  // Precargar en SIGTB

  // --- Firma digital DNIe ---
  isSigned: boolean;
  isSigning: boolean;
  signModalOpen: boolean;
  pin: string;
  signedTimestamp: string | null;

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
  toggleZones: () => void;
  setZonesVisible: (val: boolean) => void;
  setHighlightedZone: (idx: number | null) => void;
  setOpacity: (val: number) => void;
  showDraft: () => void;
  rejectDraft: () => void;
  restoreDraft: () => void;
  setManualReport: () => void;
  updateReportField: (field: keyof TBCADReport, value: string) => void;
  setCieCode: (code: string) => void;
  setNets: (val: boolean) => void;
  setSigtb: (val: boolean) => void;
  setReviewed: (val: boolean) => void;
  openSignModal: () => void;
  closeSignModal: () => void;
  setPin: (pin: string) => void;
  confirmSign: () => Promise<void>;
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
  phase: 'idle',
  tab: 'res',
  elapsed: 0,
  dacScore: 87,
  dacThreshold: 50,
  zones: DEFAULT_ZONES,
  heat: false,
  zonesVisible: false,
  highlightedZone: null,
  opacity: 72,
  draftVisible: false,
  rejected: false,
  manual: false,
  reviewed: false,
  edited: false,
  report: { ...DEFAULT_REPORT },
  cieCode: 'A16.2',
  nets: true,
  sigtb: true,
  isSigned: false,
  isSigning: false,
  signModalOpen: false,
  discrepancyModalOpen: false,
  showJson: false,
  pin: '',
  discrepancy: { type: '', txt: '', cap: true },
  activeModel: '1.3.0',
  doctor: { name: 'Dr. Carlos Mendoza Ruiz', cmp: '045678' },
  signedTimestamp: null,

  setPhase: phase => set({ phase }),
  setTab: tab => set({ tab }),
  setElapsed: elapsed => set({ elapsed }),

  /** Inicia el temporizador de simulación de inferencia local */
  startAnalysis: () => {
    if (runTimer) clearInterval(runTimer);
    const t0 = performance.now();
    set({ phase: 'running', elapsed: 0, tab: 'res', heat: false, zonesVisible: false, draftVisible: false });
    runTimer = setInterval(() => {
      const elapsed = (performance.now() - t0) / 1000;
      if (elapsed >= 6.2) {
        if (runTimer) clearInterval(runTimer);
        runTimer = null;
        set({ phase: 'done', elapsed: 6.2, tab: 'res' });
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
  toggleZones: () => set(s => ({ zonesVisible: !s.zonesVisible, highlightedZone: s.zonesVisible ? null : s.highlightedZone })),
  setZonesVisible: val => set({ zonesVisible: val, highlightedZone: val ? get().highlightedZone : null }),
  setHighlightedZone: idx => set(s => ({ highlightedZone: s.highlightedZone === idx ? null : idx, zonesVisible: true })),
  setOpacity: opacity => set({ opacity }),

  showDraft: () => set({ draftVisible: true }),
  rejectDraft: () => set({ rejected: true, draftVisible: false, reviewed: false }),
  restoreDraft: () => set({ rejected: false, manual: false, draftVisible: true, report: { ...DEFAULT_REPORT }, edited: false }),
  setManualReport: () => set({ rejected: false, manual: true, draftVisible: true, report: { tec: DEFAULT_REPORT.tec, hall: '', imp: '' }, edited: true }),

  updateReportField: (field, value) => set(s => ({ report: { ...s.report, [field]: value }, edited: true })),

  setCieCode: cieCode => set({ cieCode }),
  setNets: nets => set({ nets }),
  setSigtb: sigtb => set({ sigtb }),
  setReviewed: reviewed => set({ reviewed }),

  openSignModal: () => set({ signModalOpen: true }),
  closeSignModal: () => set({ signModalOpen: false, pin: '' }),
  setPin: pin => set({ pin: pin.replace(/\D/g, '') }),

  /** Simula la firma con DNIe — reemplazar por integración PKCS#11 real */
  confirmSign: async () => {
    set({ isSigning: true });
    await new Promise(r => setTimeout(r, 1200));
    set({
      isSigning: false,
      signModalOpen: false,
      isSigned: true,
      tab: 'inf',
      signedTimestamp: new Date().toLocaleString('es-PE'),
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
      phase: 'idle',
      tab: 'res',
      elapsed: 0,
      heat: false,
      zonesVisible: false,
      highlightedZone: null,
      opacity: 72,
      draftVisible: false,
      rejected: false,
      manual: false,
      reviewed: false,
      edited: false,
      report: { ...DEFAULT_REPORT },
      isSigned: false,
      isSigning: false,
      signModalOpen: false,
      discrepancyModalOpen: false,
      showJson: false,
      pin: '',
      signedTimestamp: null,
    });
  },
}));
