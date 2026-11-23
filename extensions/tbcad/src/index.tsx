/**
 * @file index.ts — Extensión TB-CAD para OHIF Viewer
 *
 * Registra dos módulos OHIF:
 *  - panelModule  → panel lateral con el flujo completo de análisis
 *  - commandsModule → comandos invocables desde toolbar o teclado
 *
 * El id debe coincidir con la clave en pluginConfig.json.
 */

import React from 'react';
import TBCADPanel from './TBCADPanel';
import { useTBCADStore } from './stores/store';

export const id = '@ohif/extension-tbcad';

// ---------------------------------------------------------------------------
// Panel Module — registra el panel lateral de TB-CAD
// ---------------------------------------------------------------------------

/**
 * getPanelModule devuelve los paneles que esta extensión aporta al layout.
 * El nombre 'tbcadPanel' es el que el modo referencia en su layoutTemplate:
 *   '@ohif/extension-tbcad.panelModule.tbcadPanel'
 */
const getPanelModule = ({ commandsManager, servicesManager, extensionManager }) => {
  return [
    {
      name: 'tbcadPanel',
      iconName: 'tab-linear',
      iconLabel: 'TB-CAD',
      label: 'TB-CAD',
      component: () => <TBCADPanel />,
    },
  ];
};

// ---------------------------------------------------------------------------
// Commands Module — expone acciones invocables vía commandsManager
// ---------------------------------------------------------------------------

/**
 * getCommandsModule registra comandos con nombre que el toolbar y los
 * keybindings pueden invocar con commandsManager.runCommand('nombre').
 * Usa useTBCADStore.getState() en lugar del hook porque los comandos se
 * ejecutan fuera del ciclo de render de React.
 */
const getCommandsModule = ({ servicesManager, commandsManager, extensionManager }) => {
  return {
    actions: {
      runTBCADInference: () => useTBCADStore.getState().startAnalysis(),
      toggleTBCADHeatmap: () => useTBCADStore.getState().toggleHeatmap(),
      resetTBCAD: () => useTBCADStore.getState().resetState(),
    },
    definitions: {
      runTBCADInference: {
        commandFn: () => useTBCADStore.getState().startAnalysis(),
        storeContexts: [],
        description: 'Ejecutar análisis asistido de tuberculosis (TB-CAD)',
      },
      toggleTBCADHeatmap: {
        commandFn: () => useTBCADStore.getState().toggleHeatmap(),
        storeContexts: [],
        description: 'Alternar mapa de calor CAM',
      },
      resetTBCAD: {
        commandFn: () => useTBCADStore.getState().resetState(),
        storeContexts: [],
        description: 'Resetear el estado de TB-CAD',
      },
    },
    defaultContext: 'CORNERSTONE',
  };
};

// ---------------------------------------------------------------------------
// Exportación principal — objeto extensión consumido por ExtensionManager
// ---------------------------------------------------------------------------

export default {
  id,
  getPanelModule,
  getCommandsModule,
};

export { useTBCADStore };
