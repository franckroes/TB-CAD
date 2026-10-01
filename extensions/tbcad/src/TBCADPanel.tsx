import React from 'react';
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
// Opciones CIE-10 para el select de diagnóstico
// ---------------------------------------------------------------------------
const CIE10_OPTIONS = [
  { value: 'A16.2', label: 'A16.2 · Tuberculosis pulmonar' },
  { value: 'R91', label: 'R91 · Hallazgo anormal en imagen de pulmón' },
  { value: 'Z11.1', label: 'Z11.1 · Pesquisa de tuberculosis' },
] as const;

// ---------------------------------------------------------------------------
// Panel principal — componente raíz de la extensión TB-CAD
// ---------------------------------------------------------------------------
export default function TBCADPanel() {
  const {
    phase,
    tab,
    elapsed,
    dacScore,
    dacThreshold,
    zones,
    heat,
    zonesVisible,
    highlightedZone,
    opacity,
    draftVisible,
    rejected,
    manual,
    reviewed,
    edited,
    report,
    cieCode,
    nets,
    sigtb,
    isSigned,
    isSigning,
    signModalOpen,
    discrepancyModalOpen,
    showJson,
    pin,
    discrepancy,
    activeModel,
    doctor,
    signedTimestamp,
    setTab,
    startAnalysis,
    cancelAnalysis,
    toggleHeatmap,
    toggleZones,
    setHighlightedZone,
    setOpacity,
    showDraft,
    rejectDraft,
    restoreDraft,
    setManualReport,
    updateReportField,
    setCieCode,
    setNets,
    setSigtb,
    setReviewed,
    openSignModal,
    closeSignModal,
    setPin,
    confirmSign,
    openDiscrepancyModal,
    closeDiscrepancyModal,
    setDiscrepancyType,
    setDiscrepancyText,
    setDiscrepancyCapture,
    submitDiscrepancy,
    toggleShowJson,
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
        conclusionCode: [{ coding: [{ system: 'http://hl7.org/fhir/sid/icd-10', code: cieCode }] }],
        extension: [{ url: 'urn:tbcad:ai-evaluation', valueString: `TB-CAD v${activeModel} · DAC ${dacScore} (${isAbnormal ? 'Anormal' : 'Normal'})` }],
      },
      null,
      2
    );

  return (
    <div className="flex h-full w-full flex-col bg-background text-foreground select-none">

      {/* ── Header ── */}
      <div className="flex items-center justify-between border-b border-border px-3 py-2.5 bg-muted/20">
        <div className="flex items-center gap-2">
          <Badge variant="default" className="font-semibold">TB-CAD</Badge>
          <span className="text-xs text-muted-foreground">v{activeModel}</span>
        </div>
        <Badge variant={isAbnormal && phase === 'done' ? 'destructive' : 'secondary'}>
          {phase === 'done' ? (isAbnormal ? 'Presuntivo TB' : 'Normal') : 'Tórax PA'}
        </Badge>
      </div>

      {/* ── Tabs (solo cuando hay resultados) ── */}
      {phase !== 'idle' && phase !== 'running' && (
        <div className="border-b border-border px-3 pt-2 bg-muted/10">
          <Tabs value={tab} onValueChange={val => setTab(val as any)} className="w-full">
            <TabsList className="grid w-full grid-cols-3">
              <TabsTrigger value="res">Resultados</TabsTrigger>
              <TabsTrigger value="inf">Informe</TabsTrigger>
              <TabsTrigger value="det">Detalles</TabsTrigger>
            </TabsList>
            {/* TabsContent vacíos — el contenido se renderiza abajo según tab+phase */}
            <TabsContent value="res" />
            <TabsContent value="inf" />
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
                  {['Archivo DICOM íntegro', 'Modalidad CR/DX (Tórax PA)', 'Matriz de píxeles adecuada'].map(msg => (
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
                    <span>Inferencia local sin conexión externa (&lt; 9 s).</span>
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

                  {isAbnormal && (
                    <div className="rounded border border-destructive/30 bg-destructive/10 p-2 text-xs text-destructive">
                      <div className="font-semibold mb-0.5">Sospecha de Tuberculosis</div>
                      <p className="text-[11px] leading-tight">
                        Puntuación sugerente de patología activa. Se recomienda confirmación bacteriológica.
                      </p>
                    </div>
                  )}
                </div>
              </PanelSection.Content>
            </PanelSection>

            {/* Zonas determinantes */}
            <PanelSection defaultOpen={true}>
              <PanelSection.Header>Zonas Determinantes</PanelSection.Header>
              <PanelSection.Content>
                <div className="p-2 space-y-1.5">
                  {zones.map((zone, idx) => (
                    <Button
                      key={idx}
                      variant="ghost"
                      onClick={() => setHighlightedZone(idx)}
                      className={`w-full h-auto flex-col items-start rounded p-2 text-xs border transition-colors ${
                        highlightedZone === idx
                          ? 'border-primary bg-primary/10'
                          : 'border-border/50'
                      }`}
                    >
                      <div className="flex w-full items-center justify-between mb-1">
                        <span className="font-medium text-foreground">{idx + 1}. {zone.name}</span>
                        <span className="font-semibold text-primary">{zone.value}%</span>
                      </div>
                      <div className="h-1 w-full rounded-full bg-muted overflow-hidden">
                        <div className="h-full bg-primary" style={{ width: `${zone.value}%` }} />
                      </div>
                      <div className="text-[10px] text-muted-foreground mt-1">{zone.desc}</div>
                    </Button>
                  ))}
                </div>
              </PanelSection.Content>
            </PanelSection>

            {/* Controles visuales */}
            <PanelSection defaultOpen={true}>
              <PanelSection.Header>Controles Visuales</PanelSection.Header>
              <PanelSection.Content>
                <div className="p-2 space-y-3 text-xs">
                  <div className="flex items-center justify-between">
                    <Label>Mostrar mapa de calor</Label>
                    <Switch checked={heat} onCheckedChange={toggleHeatmap} />
                  </div>
                  <div className="flex items-center justify-between">
                    <Label>Mostrar zonas numeradas</Label>
                    <Switch checked={zonesVisible} onCheckedChange={toggleZones} />
                  </div>
                  <div className="space-y-1.5 pt-1">
                    <div className="flex justify-between text-[11px] text-muted-foreground">
                      <Label>Opacidad</Label>
                      <span>{opacity}%</span>
                    </div>
                    <Slider
                      value={[opacity]}
                      onValueChange={vals => setOpacity(vals[0])}
                      min={10}
                      max={100}
                      disabled={!heat}
                    />
                  </div>
                </div>
              </PanelSection.Content>
            </PanelSection>

            <div className="flex gap-2 pt-1">
              <Button variant="outline" size="sm" className="flex-1" onClick={openDiscrepancyModal}>
                Reportar discrepancia
              </Button>
              <Button variant="default" size="sm" className="flex-1" onClick={() => setTab('inf')}>
                Revisar borrador
              </Button>
            </div>
          </div>
        )}

        {/* ════ PHASE: DONE → TAB INFORME ════ */}
        {phase === 'done' && tab === 'inf' && (
          <div className="space-y-3 py-1">
            {/* Borrador oculto inicialmente (evita sesgo cognitivo) */}
            {!draftVisible && !isSigned && !rejected && (
              <PanelSection defaultOpen={true}>
                <PanelSection.Header>Lectura Clínica Inicial</PanelSection.Header>
                <PanelSection.Content>
                  <div className="p-3 text-center space-y-2 text-xs">
                    <p className="text-muted-foreground leading-relaxed">
                      El borrador permanece oculto para evitar sesgo en la lectura independiente.
                    </p>
                    <Button variant="default" size="sm" onClick={showDraft}>
                      Mostrar borrador de IA
                    </Button>
                  </div>
                </PanelSection.Content>
              </PanelSection>
            )}

            {/* Borrador rechazado */}
            {rejected && (
              <PanelSection defaultOpen={true}>
                <PanelSection.Header>Borrador Rechazado</PanelSection.Header>
                <PanelSection.Content>
                  <div className="p-3 text-center space-y-2 text-xs">
                    <p className="text-muted-foreground">El rechazo ha sido registrado en la auditoría del sistema.</p>
                    <div className="flex gap-2 justify-center">
                      <Button variant="outline" size="sm" onClick={restoreDraft}>Restaurar</Button>
                      <Button variant="default" size="sm" onClick={setManualReport}>Redactar manual</Button>
                    </div>
                  </div>
                </PanelSection.Content>
              </PanelSection>
            )}

            {/* Editor del informe */}
            {draftVisible && !isSigned && (
              <div className="space-y-3">
                <PanelSection defaultOpen={true}>
                  <PanelSection.Header>Contenido del Informe</PanelSection.Header>
                  <PanelSection.Content>
                    <div className="p-2 space-y-2.5 text-xs">
                      <div className="flex items-center justify-between">
                        <Badge variant="outline">{manual ? 'Manual' : 'Asistido por IA'}</Badge>
                        {edited && <Badge variant="secondary">Modificado</Badge>}
                      </div>

                      <div className="space-y-1">
                        <Label className="text-[11px] text-muted-foreground">Técnica</Label>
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
                        />
                      </div>
                      <div className="space-y-1">
                        <Label className="text-[11px] text-muted-foreground">Impresión Diagnóstica</Label>
                        <textarea
                          rows={3}
                          value={report.imp}
                          onChange={e => updateReportField('imp', e.target.value)}
                          className={textareaClass}
                        />
                      </div>
                    </div>
                  </PanelSection.Content>
                </PanelSection>

                <PanelSection defaultOpen={true}>
                  <PanelSection.Header>Codificación y Procedimientos</PanelSection.Header>
                  <PanelSection.Content>
                    <div className="p-2 space-y-2 text-xs">
                      <div className="flex justify-between text-muted-foreground">
                        <span>CPMS</span>
                        <span className="font-mono text-foreground">71010 (Radiografía de tórax)</span>
                      </div>

                      <div className="space-y-1">
                        <Label className="text-muted-foreground">Diagnóstico sugerido (CIE-10)</Label>
                        <Select value={cieCode} onValueChange={setCieCode}>
                          <SelectTrigger className="h-8 text-xs">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            {CIE10_OPTIONS.map(opt => (
                              <SelectItem key={opt.value} value={opt.value} className="text-xs">
                                {opt.label}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      </div>

                      <div className="space-y-1.5 pt-1">
                        <label className="flex items-center gap-2 cursor-pointer">
                          <Checkbox checked={nets} onCheckedChange={checked => setNets(!!checked)} />
                          <span>Solicitud bacteriológica (NETLAB)</span>
                        </label>
                        <label className="flex items-center gap-2 cursor-pointer">
                          <Checkbox checked={sigtb} onCheckedChange={checked => setSigtb(!!checked)} />
                          <span>Precargar puntuación DAC en SIGTB</span>
                        </label>
                      </div>
                    </div>
                  </PanelSection.Content>
                </PanelSection>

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

                <div className="flex gap-2">
                  <Button variant="outline" size="sm" onClick={rejectDraft}>Rechazar</Button>
                  <Button
                    variant="default"
                    size="sm"
                    className="flex-1"
                    disabled={!reviewed}
                    onClick={openSignModal}
                  >
                    Firmar informe
                  </Button>
                </div>
              </div>
            )}

            {/* Informe firmado */}
            {isSigned && (
              <PanelSection defaultOpen={true}>
                <PanelSection.Header>Informe Validado</PanelSection.Header>
                <PanelSection.Content>
                  <div className="p-3 space-y-2 text-xs">
                    <div className="flex items-center gap-2 text-primary font-medium">
                      <Icons.StatusSuccess className="h-4 w-4" />
                      <span>Firmado digitalmente con DNIe</span>
                    </div>
                    <div className="text-muted-foreground">{doctor.name} · CMP {doctor.cmp}</div>
                    <div className="text-[11px] text-muted-foreground">{signedTimestamp}</div>

                    <div className="pt-2">
                      <Button variant="outline" size="sm" className="w-full" onClick={toggleShowJson}>
                        {showJson ? 'Ocultar' : 'Ver'} DiagnosticReport FHIR
                      </Button>
                      {showJson && (
                        <pre className="mt-2 p-2 rounded border border-border bg-muted/40 text-[10px] font-mono overflow-x-auto max-h-48 text-muted-foreground">
                          {getFhirJson()}
                        </pre>
                      )}
                    </div>
                  </div>
                </PanelSection.Content>
              </PanelSection>
            )}
          </div>
        )}

        {/* ════ PHASE: DONE → TAB DETALLES ════ */}
        {phase === 'done' && tab === 'det' && (
          <div className="space-y-3 py-1">
            <PanelSection defaultOpen={true}>
              <PanelSection.Header>Modelo y Parámetros</PanelSection.Header>
              <PanelSection.Content>
                <div className="p-2 space-y-2 text-xs text-muted-foreground">
                  {[
                    ['Versión', `v${activeModel}`],
                    ['Hash SHA-256', 'a91f…7c2e'],
                    ['Tiempo de inferencia', `${elapsed.toFixed(1)} s`],
                    ['Población validada', '> 15 años · PA'],
                  ].map(([label, value]) => (
                    <div key={label} className="flex justify-between">
                      <span>{label}</span>
                      <span className="text-foreground">{value}</span>
                    </div>
                  ))}
                </div>
              </PanelSection.Content>
            </PanelSection>
          </div>
        )}
      </ScrollArea>

      {/* ── Footer disclaimer (RNF-13) ── */}
      <div className="border-t border-border px-3 py-2 bg-muted/20 text-[11px] text-muted-foreground flex items-center gap-1.5">
        <Icons.Info className="h-3.5 w-3.5 shrink-0" />
        <span className="leading-tight">Borrador de apoyo asistido por IA. Requiere validación médica independiente.</span>
      </div>

      {/* ════ DIALOG: FIRMA DIGITAL DNIe ════ */}
      <Dialog open={signModalOpen} onOpenChange={open => !open && closeSignModal()}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>Firma Digital del Informe</DialogTitle>
            <DialogDescription>
              Valida el informe diagnóstico mediante certificado digital de DNIe.
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-3 py-2 text-xs">
            <div className="rounded border border-border p-2.5 space-y-1.5 bg-muted/20">
              {['Lector de DNIe detectado', 'Certificado vigente'].map(msg => (
                <div key={msg} className="flex items-center gap-2 text-primary">
                  <Icons.StatusSuccess className="h-4 w-4" />
                  <span>{msg}</span>
                </div>
              ))}
            </div>

            <div className="space-y-1">
              <Label className="text-muted-foreground">PIN del DNIe (4-8 dígitos)</Label>
              <Input
                type="password"
                maxLength={8}
                value={pin}
                onChange={e => setPin(e.target.value)}
                placeholder="••••••"
                className="text-center font-mono tracking-widest"
              />
            </div>

            <div className="text-muted-foreground text-[11px]">
              <div>Médico: {doctor.name}</div>
              <div>Colegiatura: {doctor.cmp}</div>
            </div>
          </div>

          <DialogFooter>
            <Button variant="ghost" onClick={closeSignModal} disabled={isSigning}>Cancelar</Button>
            <Button variant="default" disabled={pin.length < 4 || isSigning} onClick={confirmSign}>
              {isSigning ? 'Firmando…' : 'Firmar y Enviar'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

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
