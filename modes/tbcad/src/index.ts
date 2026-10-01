/**
 * @file index.ts — Modo TB-CAD para OHIF Viewer
 *
 * Define cómo se presenta la aplicación cuando el usuario abre un estudio
 * compatible con TB-CAD (radiografía de tórax CR/DX):
 *
 *  - Layout: panel izq. (miniaturas) + viewport Cornerstone + panel der. (TB-CAD + medidas)
 *  - Toolbar: botón TB-CAD + herramientas de visualización + medidas
 *  - Tool Groups: mouse buttons mapeados a WindowLevel/Pan/Zoom/Scroll
 *
 * Estructura de este archivo:
 *   1. Constantes de referencias a módulos OHIF
 *   2. toolbarButtons — configuración de la barra de herramientas
 *   3. initToolGroups — setup de mouse/touch bindings en Cornerstone
 *   4. modeFactory — función principal que OHIF llama para construir el modo
 */

import type { Button } from '@ohif/core/types';
import i18n from 'i18next';

export const id = '@ohif/mode-tbcad';

// ---------------------------------------------------------------------------
// 1. Referencias a módulos de otras extensiones
//    Formato: '<extensionId>.<tipoModulo>.<nombre>'
// ---------------------------------------------------------------------------

const MODULES = {
  // Layout y SOP handler
  viewerLayout: '@ohif/extension-default.layoutTemplateModule.viewerLayout',
  sopClassHandler: '@ohif/extension-default.sopClassHandlerModule.stack',
  thumbnailList: '@ohif/extension-default.panelModule.seriesList',
  // Cornerstone viewport y panel de medidas
  cornerstoneViewport: '@ohif/extension-cornerstone.viewportModule.cornerstone',
  measurementsPanel: '@ohif/extension-cornerstone.panelModule.panelMeasurement',
  // Panel propio de TB-CAD
  tbcadPanel: '@ohif/extension-tbcad.panelModule.tbcadPanel',
};

// ---------------------------------------------------------------------------
// 2. Toolbar buttons
//    uiType válidos: 'ohif.toolButton' | 'ohif.toolButtonList' | 'ohif.layoutSelector'
//    Cualquier otro valor causa crash en _mapButtonToDisplay (ToolbarService.ts)
// ---------------------------------------------------------------------------

/** Opciones de comando comunes para activar una herramienta del mouse */
const setToolActive = {
  commandName: 'setToolActiveToolbar',
  commandOptions: { toolGroupIds: ['default'] },
};

const toolbarButtons: Button[] = [
  // --- Botón principal TB-CAD ---
  // Llama al comando 'runTBCADInference' registrado en getCommandsModule
  {
    id: 'TBCADAction',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tab-linear',
      label: 'TB-CAD',
      tooltip: 'Ejecutar análisis asistido de tuberculosis (TB-CAD)',
      commands: { commandName: 'runTBCADInference' },
      evaluate: 'evaluate.action',
    },
  },

  // --- Dropdown de herramientas de medición ---
  // buttonSection 'measurementSection' se rellena por separado en onModeEnter
  {
    id: 'MeasurementTools',
    uiType: 'ohif.toolButtonList',
    props: { buttonSection: 'measurementSection' },
  },

  // --- Herramientas de visualización ---
  {
    id: 'WindowLevel',
    uiType: 'ohif.toolButton',
    props: {
      type: 'tool',
      icon: 'tool-window-level',
      label: i18n.t('Buttons:Window Level'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'Zoom',
    uiType: 'ohif.toolButton',
    props: {
      type: 'tool',
      icon: 'tool-zoom',
      label: i18n.t('Buttons:Zoom'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'Pan',
    uiType: 'ohif.toolButton',
    props: {
      type: 'tool',
      icon: 'tool-move',
      label: i18n.t('Buttons:Pan'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'Reset',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tool-reset',
      label: i18n.t('Buttons:Reset View'),
      tooltip: i18n.t('Buttons:Reset View'),
      commands: 'resetViewport',
      evaluate: 'evaluate.action',
    },
  },

  // --- Herramientas de medición (van al measurementSection) ---
  {
    id: 'Length',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tool-length',
      label: i18n.t('Buttons:Length'),
      tooltip: i18n.t('Buttons:Length Tool'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'Bidirectional',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tool-bidirectional',
      label: i18n.t('Buttons:Bidirectional'),
      tooltip: i18n.t('Buttons:Bidirectional Tool'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'ArrowAnnotate',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tool-annotate',
      label: i18n.t('Buttons:Annotation'),
      tooltip: i18n.t('Buttons:Arrow Annotate'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'EllipticalROI',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tool-ellipse',
      label: i18n.t('Buttons:Ellipse'),
      tooltip: i18n.t('Buttons:Ellipse ROI'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'RectangleROI',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tool-rectangle',
      label: i18n.t('Buttons:Rectangle'),
      tooltip: i18n.t('Buttons:Rectangle ROI'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
  {
    id: 'CircleROI',
    uiType: 'ohif.toolButton',
    props: {
      icon: 'tool-circle',
      label: i18n.t('Buttons:Circle'),
      tooltip: i18n.t('Buttons:Circle Tool'),
      commands: setToolActive,
      evaluate: 'evaluate.cornerstoneTool',
    },
  },
];

// ---------------------------------------------------------------------------
// 3. initToolGroups — mouse/touch bindings para Cornerstone
//    Se llama una vez en onModeEnter. El ID 'default' debe coincidir con
//    commandOptions.toolGroupIds en setToolActive arriba.
// ---------------------------------------------------------------------------

function initToolGroups(extensionManager, toolGroupService, commandsManager) {
  const { toolNames, Enums } = extensionManager.getModuleEntry(
    '@ohif/extension-cornerstone.utilityModule.tools'
  ).exports;

  toolGroupService.createToolGroupAndAddTools('default', {
    active: [
      // Botón izquierdo: windowing
      { toolName: toolNames.WindowLevel, bindings: [{ mouseButton: Enums.MouseBindings.Primary }] },
      // Botón central: pan
      { toolName: toolNames.Pan, bindings: [{ mouseButton: Enums.MouseBindings.Auxiliary }] },
      // Botón derecho + 2 dedos: zoom
      { toolName: toolNames.Zoom, bindings: [{ mouseButton: Enums.MouseBindings.Secondary }, { numTouchPoints: 2 }] },
      // Rueda + 3 dedos: scroll de pila
      { toolName: toolNames.StackScroll, bindings: [{ mouseButton: Enums.MouseBindings.Wheel }, { numTouchPoints: 3 }] },
    ],
    passive: [
      // Medidas — se activan desde el toolbar
      { toolName: toolNames.Length },
      { toolName: toolNames.ArrowAnnotate },
      { toolName: toolNames.Bidirectional },
      { toolName: toolNames.DragProbe },
      { toolName: toolNames.EllipticalROI },
      { toolName: toolNames.CircleROI },
      { toolName: toolNames.RectangleROI },
      { toolName: toolNames.Angle },
      { toolName: toolNames.CobbAngle },
      { toolName: toolNames.PlanarFreehandROI },
    ],
    enabled: [{ toolName: toolNames.ImageOverlayViewer }],
    disabled: [{ toolName: toolNames.Crosshairs }],
  });
}

// ---------------------------------------------------------------------------
// 4. modeFactory — función principal del modo
// ---------------------------------------------------------------------------

const extensionDependencies = {
  '@ohif/extension-default': '^3.0.0',
  '@ohif/extension-cornerstone': '^3.0.0',
  '@ohif/extension-tbcad': '^3.0.0',
};

function modeFactory({ modeConfiguration }) {
  return {
    id,
    routeName: 'tbcad',
    displayName: 'TB-CAD (Tórax PA)',

    /**
     * Valida que el estudio sea una radiografía de tórax (CR o DX).
     * OHIF llama a esto antes de cargar el modo.
     */
    isValidMode({ modalities }) {
      const list = (modalities || '').split('\\');
      const valid = list.includes('CR') || list.includes('DX');
      return {
        valid,
        description: valid
          ? 'Estudio compatible con TB-CAD (Radiografía de tórax CR/DX)'
          : 'TB-CAD solo procesa radiografías de tórax de modalidad CR o DX',
      };
    },

    /**
     * Se ejecuta al entrar al modo — inicializa herramientas y toolbar.
     * IMPORTANTE: onModeEnter y onModeExit son manejados por el Mode.tsx de OHIF;
     * no son hooks de React, no se deben usar reglas de hooks aquí.
     */
    onModeEnter({ servicesManager, extensionManager, commandsManager }: withAppTypes) {
      const { measurementService, toolbarService, toolGroupService } =
        servicesManager.services as AppTypes.Services;

      measurementService.clearMeasurements();
      initToolGroups(extensionManager, toolGroupService, commandsManager);

      // Registrar botones y definir qué aparece en la barra primaria
      toolbarService.register(toolbarButtons);
      toolbarService.updateSection(toolbarService.sections.primary, [
        'TBCADAction',
        'WindowLevel',
        'Zoom',
        'Pan',
        'Reset',
        'MeasurementTools',
      ]);

      // Sección desplegable de medidas (referenciada por MeasurementTools)
      toolbarService.updateSection(toolbarService.sections.measurementSection, [
        'Length',
        'Bidirectional',
        'ArrowAnnotate',
        'EllipticalROI',
        'RectangleROI',
        'CircleROI',
      ]);
    },

    /** Se ejecuta al salir del modo — limpia todos los recursos */
    onModeExit({ servicesManager }: withAppTypes) {
      const { toolGroupService, syncGroupService, cornerstoneViewportService, uiDialogService, uiModalService, commandsManager } =
        servicesManager.services as AppTypes.Services;

      try {
        commandsManager.runCommand('resetTBCAD');
      } catch {
        // El comando puede no estar registrado si la extensión falló al cargar
      }

      uiDialogService.hideAll();
      uiModalService.hide();
      toolGroupService.destroy();
      syncGroupService?.destroy();
      cornerstoneViewportService.destroy();
    },

    routes: [
      {
        path: 'tbcad',
        layoutTemplate: () => ({
          id: MODULES.viewerLayout,
          props: {
            leftPanels: [MODULES.thumbnailList],
            leftPanelResizable: true,
            rightPanels: [MODULES.tbcadPanel, MODULES.measurementsPanel],
            rightPanelResizable: true,
            viewports: [
              {
                namespace: MODULES.cornerstoneViewport,
                displaySetsToDisplay: [MODULES.sopClassHandler],
              },
            ],
          },
        }),
      },
    ],

    extensions: extensionDependencies,
    hangingProtocol: 'default',
    sopClassHandlers: [MODULES.sopClassHandler],
    ...modeConfiguration,
  };
}

// ---------------------------------------------------------------------------
// Exportación principal — objeto modo consumido por OHIF
// ---------------------------------------------------------------------------

export default {
  id,
  modeFactory,
  extensionDependencies,
};
