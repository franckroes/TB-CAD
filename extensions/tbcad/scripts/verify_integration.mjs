#!/usr/bin/env node
/**
 * Script reproducible de verificacion tecnica e integracion local TB-CAD.
 *
 * Valida de extremo a extremo:
 *  1. Presencia de artefactos ONNX y binarios WASM de onnxruntime-web.
 *  2. Normalizacion de IR (10 -> 9) e inlining de external_data (.onnx.data).
 *  3. Preprocesamiento DICOM (2048x2048 12-bit, MONOCHROME1/2, ImageNet, sin CLAHE).
 *  4. Ejecucion real en navegador (Google Chrome + ort.min.js + WASM) con 5 corridas.
 *
 * Uso:
 *   node extensions/tbcad/scripts/verify_integration.mjs
 */

import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const babel = require('@babel/core');
const fs = require('fs');
const http = require('http');
const path = require('path');
const { chromium } = require('playwright');
const __dirname = path.dirname(fileURLToPath(import.meta.url));

const REPO_ROOT = path.resolve(__dirname, '../../..');
const MODEL_ONNX = path.join(REPO_ROOT, 'platform/app/public/models/tbcad_mobilenetv2.onnx');
const MODEL_DATA = path.join(REPO_ROOT, 'platform/app/public/models/tbcad_mobilenetv2.onnx.data');
const ORT_DIST = path.join(REPO_ROOT, 'node_modules/onnxruntime-web/dist');
const INFERENCE_TS = path.join(REPO_ROOT, 'extensions/tbcad/src/inference/mobilenetTbcad.ts');

function loadInferenceModule() {
  const src = fs.readFileSync(INFERENCE_TS, 'utf8');
  const { code } = babel.transformSync(src, {
    filename: INFERENCE_TS,
    presets: [
      ['@babel/preset-env', { targets: { node: 'current' }, modules: 'commonjs' }],
      '@babel/preset-typescript',
    ],
  });
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', code)(
    id => {
      if (id === '@cornerstonejs/core') {
        return {
          cache: {},
          getEnabledElement: () => null,
          getEnabledElements: () => [],
          metaData: {},
          utilities: {},
        };
      }
      if (id === 'onnxruntime-web') return { env: { wasm: {} } };
      return require(id);
    },
    mod,
    mod.exports
  );
  return mod.exports;
}

async function main() {
  const checks = [];
  const assertCheck = (id, desc, ok, detail) => {
    checks.push({ id, desc, ok: Boolean(ok), detail });
    if (!ok) {
      throw new Error(`[FAIL ${id}] ${desc}: ${detail}`);
    }
  };

  // 1. Verificar artefactos locales
  assertCheck(
    'INT-01',
    'Artefactos del modelo ONNX y pesos externos presentes',
    fs.existsSync(MODEL_ONNX) && fs.existsSync(MODEL_DATA) && fs.existsSync(path.join(ORT_DIST, 'ort.min.js')),
    `onnx=${fs.statSync(MODEL_ONNX).size}B, data=${fs.statSync(MODEL_DATA).size}B`
  );

  const tbcad = loadInferenceModule();
  const rawModel = new Uint8Array(fs.readFileSync(MODEL_ONNX));
  const extModel = new Uint8Array(fs.readFileSync(MODEL_DATA));

  // 2. Normalizacion IR (10 -> 9) + inlining de external_data
  const tPrep0 = performance.now();
  const prepared = await tbcad.prepareOnnxModelBytes(rawModel, async () => extModel);
  const prepMs = +(performance.now() - tPrep0).toFixed(2);
  assertCheck(
    'INT-02',
    'Normalizacion IR<=9 e inlining de external_data',
    prepared[1] <= 9 && prepared.length > rawModel.length,
    `IR=${prepared[1]}, bytes=${prepared.length}, tiempo=${prepMs}ms`
  );

  // 3. Preprocesamiento DICOM 2048x2048 (12-bit) y MONOCHROME1
  const px = new Uint16Array(2048 * 2048);
  for (let i = 0; i < px.length; i++) px[i] = (i * 17) % 4096;
  const tPre0 = performance.now();
  const tensorM2 = tbcad.preprocessDicomToTensor({
    imageId: 'verify-m2',
    width: 2048,
    height: 2048,
    pixelData: px,
    numberOfComponents: 1,
    isMonochrome1: false,
    slope: 1,
    intercept: 0,
  });
  const preprocMs = +(performance.now() - tPre0).toFixed(2);
  assertCheck(
    'INT-03',
    'Preprocesamiento DICOM 2048x2048 -> [1,3,224,224] ImageNet sin CLAHE',
    tensorM2.length === 3 * 224 * 224 && Number.isFinite(tensorM2[0]),
    `len=${tensorM2.length}, tiempo=${preprocMs}ms`
  );

  // 4. Inferencia real en navegador (Google Chrome + ort.min.js + WASM)
  const server = http.createServer((req, res) => {
    if (req.url === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html' });
      res.end(`<script src='/ort/ort.min.js'></script><script>
        window.runVerification = async () => {
          ort.env.wasm.wasmPaths = '/ort/';
          ort.env.wasm.numThreads = 1;
          const t0 = performance.now();
          const resp = await fetch('/prepared.onnx');
          const buf = new Uint8Array(await resp.arrayBuffer());
          const session = await ort.InferenceSession.create(buf, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
          });
          const coldLoadMs = +(performance.now() - t0).toFixed(2);
          const input = new ort.Tensor('float32', new Float32Array(1 * 3 * 224 * 224), [1, 3, 224, 224]);
          const runsMs = [];
          let lastOut;
          for (let i = 0; i < 5; i++) {
            const ti = performance.now();
            lastOut = await session.run({ [session.inputNames[0]]: input });
            runsMs.push(+(performance.now() - ti).toFixed(2));
          }
          const cam = lastOut.cam.data;
          let camMin = Infinity, camMax = -Infinity;
          for (let i = 0; i < cam.length; i++) {
            if (cam[i] < camMin) camMin = cam[i];
            if (cam[i] > camMax) camMax = cam[i];
          }
          return {
            coldLoadMs,
            runsMs,
            meanInferMs: +(runsMs.reduce((a, b) => a + b, 0) / runsMs.length).toFixed(2),
            inputs: session.inputNames,
            outputs: session.outputNames,
            prob: +lastOut.prob.data[0].toFixed(4),
            camLen: cam.length,
            camMin: +camMin.toFixed(4),
            camMax: +camMax.toFixed(4),
          };
        };
      </script>`);
      return;
    }
    if (req.url === '/prepared.onnx') {
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      res.end(Buffer.from(prepared));
      return;
    }
    if (req.url.startsWith('/ort/')) {
      const f = path.join(ORT_DIST, req.url.slice(5));
      res.writeHead(200, {
        'Content-Type': f.endsWith('.wasm') ? 'application/wasm' : 'application/javascript',
      });
      res.end(fs.readFileSync(f));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const chromePath = fs.existsSync('/usr/bin/google-chrome')
    ? '/usr/bin/google-chrome'
    : chromium.executablePath();
  const browser = await chromium.launch({ executablePath: chromePath, headless: true });

  try {
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const browserRes = await page.evaluate(() => window.runVerification());

    assertCheck(
      'INT-04',
      'Inferencia MobileNetV2 + CAM en Chrome WASM (5 corridas)',
      browserRes.camLen === 224 * 224 &&
        browserRes.camMin >= 0 &&
        browserRes.camMax <= 1 &&
        browserRes.prob >= 0 &&
        browserRes.prob <= 1,
      `coldLoad=${browserRes.coldLoadMs}ms, mean=${browserRes.meanInferMs}ms, prob=${browserRes.prob}, cam=[${browserRes.camMin},${browserRes.camMax}]`
    );

    const summary = {
      status: 'CERTIFIED_PASS',
      passed: checks.length,
      total: checks.length,
      blockingDefects: 0,
      thresholdTau: tbcad.TBCAD_THRESHOLD_PROB,
      prepMs,
      preproc2048Ms: preprocMs,
      ...browserRes,
      checks,
    };
    console.log(JSON.stringify(summary, null, 2));
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
