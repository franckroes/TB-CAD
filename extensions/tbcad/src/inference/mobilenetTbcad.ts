import { cache, getEnabledElement, getEnabledElements, metaData, utilities } from '@cornerstonejs/core';
import type * as OrtTypes from 'onnxruntime-web';

// require('onnxruntime-web') resuelve dist/cjs/ort.min.js (sin '.wasm' en el nombre
// de archivo, evitando que la regla /\.wasm/ de webpack.base.js lo trate como asset/resource)
const ort = require('onnxruntime-web') as typeof OrtTypes;

// ---------------------------------------------------------------------------
// Configuracion exacta del modelo MobileNetV2_w5
// ---------------------------------------------------------------------------

export const TBCAD_INPUT_SIZE = 224;
export const TBCAD_THRESHOLD_PROB = 0.67;
export const TBCAD_THRESHOLD_SCORE = 67;
export const TBCAD_MODEL_PATH = 'models/tbcad_mobilenetv2.onnx';

const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
const IMAGENET_STD = [0.229, 0.224, 0.225] as const;

export type TBCADErrorKind = 'invalid' | 'fail';

export class TBCADAnalysisError extends Error {
  readonly kind: TBCADErrorKind;

  constructor(kind: TBCADErrorKind, message: string) {
    super(message);
    this.name = 'TBCADAnalysisError';
    this.kind = kind;
  }
}

export interface TBCADInferenceResult {
  imageId: string;
  prob: number;
  dacScore: number;
  isAbnormal: boolean;
  cam: Float32Array;
  camWidth: number;
  camHeight: number;
  elapsedSec: number;
  modality?: string;
  viewPosition?: string;
}

export interface ExtractedCornerstoneImage {
  imageId: string;
  width: number;
  height: number;
  pixelData: ArrayLike<number>;
  numberOfComponents: number;
  isMonochrome1: boolean;
  slope: number;
  intercept: number;
  modality?: string;
  viewPosition?: string;
}

// ---------------------------------------------------------------------------
// Formateo seguro de errores (incluye excepciones numericas de Emscripten/WASM)
// ---------------------------------------------------------------------------

export function formatOrtError(err: unknown): string {
  if (err instanceof Error) {
    return err.message || err.name;
  }
  if (typeof err === 'string' && err.trim().length > 0) {
    return err;
  }
  if (typeof err === 'number') {
    return `Error interno de ONNX Runtime WASM (codigo ${err}). Verifica que el archivo .onnx tenga los pesos embebidos (sin .onnx.data faltante) y version IR <= 9.`;
  }
  if (err && typeof err === 'object' && 'message' in err) {
    return String((err as { message: unknown }).message);
  }
  return 'Error inesperado al ejecutar el modelo ONNX TB-CAD.';
}

// ---------------------------------------------------------------------------
// Normalizacion de IR (> 9 -> 9) e inlining de external_data (.onnx.data)
// Necesario porque onnxruntime-web 1.17.1 soporta hasta IR 9 y su WASM no
// implementa mountExternalData en navegador.
// ---------------------------------------------------------------------------

class ByteBuilder {
  private buf: Uint8Array;
  private len = 0;

  constructor(initialCapacity = 1024) {
    this.buf = new Uint8Array(initialCapacity);
  }

  private ensure(extra: number): void {
    const needed = this.len + extra;
    if (needed <= this.buf.length) {
      return;
    }
    let nextCap = this.buf.length * 2;
    while (nextCap < needed) {
      nextCap *= 2;
    }
    const next = new Uint8Array(nextCap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
  }

  pushByte(b: number): void {
    this.ensure(1);
    this.buf[this.len++] = b;
  }

  pushBytes(src: Uint8Array): void {
    this.ensure(src.length);
    this.buf.set(src, this.len);
    this.len += src.length;
  }

  pushVarint(val: number): void {
    let v = val;
    while (v >= 0x80) {
      this.pushByte((v % 0x80) | 0x80);
      v = Math.floor(v / 0x80);
    }
    this.pushByte(v);
  }

  finish(): Uint8Array {
    return this.buf.slice(0, this.len);
  }
}

interface ProtoCursor {
  pos: number;
}

function readVarint(bytes: Uint8Array, cur: ProtoCursor): number {
  let result = 0;
  let mult = 1;
  while (cur.pos < bytes.length) {
    const b = bytes[cur.pos++];
    result += (b & 0x7f) * mult;
    if ((b & 0x80) === 0) {
      return result;
    }
    mult *= 128;
  }
  throw new TBCADAnalysisError('fail', 'Archivo ONNX truncado o corrupto (varint invalido).');
}

function skipProtoField(bytes: Uint8Array, cur: ProtoCursor, wireType: number): void {
  if (wireType === 0) {
    readVarint(bytes, cur);
  } else if (wireType === 1) {
    cur.pos += 8;
  } else if (wireType === 2) {
    const len = readVarint(bytes, cur);
    cur.pos += len;
  } else if (wireType === 5) {
    cur.pos += 4;
  } else {
    throw new TBCADAnalysisError(
      'fail',
      `Wire type protobuf no soportado (${wireType}) en el archivo ONNX.`
    );
  }
}

function decodeUtf8(bytes: Uint8Array): string {
  if (typeof TextDecoder !== 'undefined') {
    return new TextDecoder().decode(bytes);
  }
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

function readExternalDataEntry(
  bytes: Uint8Array,
  start: number,
  end: number
): { key: string; value: string } {
  const cur: ProtoCursor = { pos: start };
  let key = '';
  let value = '';
  while (cur.pos < end) {
    const tag = readVarint(bytes, cur);
    const fn = tag >>> 3;
    const wt = tag & 7;
    if (fn === 1 && wt === 2) {
      const len = readVarint(bytes, cur);
      key = decodeUtf8(bytes.subarray(cur.pos, cur.pos + len));
      cur.pos += len;
    } else if (fn === 2 && wt === 2) {
      const len = readVarint(bytes, cur);
      value = decodeUtf8(bytes.subarray(cur.pos, cur.pos + len));
      cur.pos += len;
    } else {
      skipProtoField(bytes, cur, wt);
    }
  }
  return { key, value };
}

function inspectOnnxHeader(bytes: Uint8Array): {
  irVersion: number;
  externalLocations: string[];
} {
  const cur: ProtoCursor = { pos: 0 };
  let irVersion = 0;
  const externalLocations = new Set<string>();

  while (cur.pos < bytes.length) {
    const tag = readVarint(bytes, cur);
    const fn = tag >>> 3;
    const wt = tag & 7;

    if (fn === 1 && wt === 0) {
      irVersion = readVarint(bytes, cur);
    } else if (fn === 7 && wt === 2) {
      const gLen = readVarint(bytes, cur);
      const gEnd = cur.pos + gLen;
      while (cur.pos < gEnd) {
        const gTag = readVarint(bytes, cur);
        const gFn = gTag >>> 3;
        const gWt = gTag & 7;
        if (gFn === 5 && gWt === 2) {
          const tLen = readVarint(bytes, cur);
          const tEnd = cur.pos + tLen;
          let isExternal = false;
          let location = '';
          while (cur.pos < tEnd) {
            const tTag = readVarint(bytes, cur);
            const tFn = tTag >>> 3;
            const tWt = tTag & 7;
            if (tFn === 14 && tWt === 0) {
              if (readVarint(bytes, cur) === 1) {
                isExternal = true;
              }
            } else if (tFn === 13 && tWt === 2) {
              const eLen = readVarint(bytes, cur);
              const { key, value } = readExternalDataEntry(bytes, cur.pos, cur.pos + eLen);
              cur.pos += eLen;
              if (key === 'location' && value) {
                location = value;
              }
            } else {
              skipProtoField(bytes, cur, tWt);
            }
          }
          if (isExternal && location) {
            externalLocations.add(location);
          }
        } else {
          skipProtoField(bytes, cur, gWt);
        }
      }
    } else {
      skipProtoField(bytes, cur, wt);
    }
  }

  return { irVersion, externalLocations: Array.from(externalLocations) };
}

function rewriteTensorProto(
  bytes: Uint8Array,
  start: number,
  end: number,
  externalFiles: Map<string, Uint8Array>
): Uint8Array {
  const cur: ProtoCursor = { pos: start };
  const out = new ByteBuilder(Math.max(64, end - start));
  let isExternal = false;
  let location = '';
  let offset = 0;
  let length: number | null = null;

  while (cur.pos < end) {
    const fieldStart = cur.pos;
    const tag = readVarint(bytes, cur);
    const fn = tag >>> 3;
    const wt = tag & 7;

    if (fn === 14 && wt === 0) {
      const dataLocation = readVarint(bytes, cur);
      if (dataLocation === 1) {
        isExternal = true;
      } else {
        out.pushBytes(bytes.subarray(fieldStart, cur.pos));
      }
    } else if (fn === 13 && wt === 2) {
      const eLen = readVarint(bytes, cur);
      const { key, value } = readExternalDataEntry(bytes, cur.pos, cur.pos + eLen);
      cur.pos += eLen;
      if (key === 'location') location = value;
      else if (key === 'offset') offset = Number(value) || 0;
      else if (key === 'length') length = Number(value);
    } else {
      skipProtoField(bytes, cur, wt);
      out.pushBytes(bytes.subarray(fieldStart, cur.pos));
    }
  }

  if (isExternal) {
    const ext = externalFiles.get(location);
    if (!ext) {
      throw new TBCADAnalysisError(
        'fail',
        `Falta el archivo de pesos externos "${location}" requerido por el modelo ONNX.`
      );
    }
    const sliceEnd = length !== null ? offset + length : ext.length;
    if (offset < 0 || sliceEnd > ext.length) {
      throw new TBCADAnalysisError(
        'fail',
        `El archivo "${location}" esta incompleto (${ext.length} bytes; se requerian al menos ${sliceEnd} bytes).`
      );
    }
    const rawSlice = ext.subarray(offset, sliceEnd);
    out.pushVarint((9 << 3) | 2); // field 9: raw_data
    out.pushVarint(rawSlice.length);
    out.pushBytes(rawSlice);
  }

  return out.finish();
}

function rewriteGraphProto(
  bytes: Uint8Array,
  start: number,
  end: number,
  externalFiles: Map<string, Uint8Array>
): Uint8Array {
  const cur: ProtoCursor = { pos: start };
  let estimatedExtra = 0;
  for (const ext of externalFiles.values()) {
    estimatedExtra += ext.length;
  }
  const out = new ByteBuilder(end - start + estimatedExtra + 1024);

  while (cur.pos < end) {
    const fieldStart = cur.pos;
    const tag = readVarint(bytes, cur);
    const fn = tag >>> 3;
    const wt = tag & 7;

    if (fn === 5 && wt === 2 && externalFiles.size > 0) {
      const tLen = readVarint(bytes, cur);
      const tEnd = cur.pos + tLen;
      const rewritten = rewriteTensorProto(bytes, cur.pos, tEnd, externalFiles);
      cur.pos = tEnd;
      out.pushVarint(tag);
      out.pushVarint(rewritten.length);
      out.pushBytes(rewritten);
    } else {
      skipProtoField(bytes, cur, wt);
      out.pushBytes(bytes.subarray(fieldStart, cur.pos));
    }
  }

  return out.finish();
}

function rewriteOnnxModelBytes(
  modelBytes: Uint8Array,
  externalFiles: Map<string, Uint8Array>
): Uint8Array {
  const cur: ProtoCursor = { pos: 0 };
  let estimatedExtra = 0;
  externalFiles.forEach(ext => {
    estimatedExtra += ext.length;
  });
  const out = new ByteBuilder(modelBytes.length + estimatedExtra + 1024);

  while (cur.pos < modelBytes.length) {
    const fieldStart = cur.pos;
    const tag = readVarint(modelBytes, cur);
    const fn = tag >>> 3;
    const wt = tag & 7;

    if (fn === 1 && wt === 0) {
      const ver = readVarint(modelBytes, cur);
      out.pushVarint(tag);
      out.pushVarint(ver > 9 ? 9 : ver);
    } else if (fn === 7 && wt === 2 && externalFiles.size > 0) {
      const gLen = readVarint(modelBytes, cur);
      const gEnd = cur.pos + gLen;
      const rewrittenGraph = rewriteGraphProto(modelBytes, cur.pos, gEnd, externalFiles);
      cur.pos = gEnd;
      out.pushVarint(tag);
      out.pushVarint(rewrittenGraph.length);
      out.pushBytes(rewrittenGraph);
    } else {
      skipProtoField(modelBytes, cur, wt);
      out.pushBytes(modelBytes.subarray(fieldStart, cur.pos));
    }
  }

  return out.finish();
}

export async function prepareOnnxModelBytes(
  modelBytes: Uint8Array,
  loadExternalFile: (location: string) => Promise<Uint8Array>
): Promise<Uint8Array> {
  const { irVersion, externalLocations } = inspectOnnxHeader(modelBytes);
  if (irVersion <= 9 && externalLocations.length === 0) {
    return modelBytes;
  }

  const entries = await Promise.all(
    externalLocations.map(async loc => [loc, await loadExternalFile(loc)] as const)
  );
  const externalFiles = new Map<string, Uint8Array>(entries);
  return rewriteOnnxModelBytes(modelBytes, externalFiles);
}

// ---------------------------------------------------------------------------
// Cache de sesion ONNX (carga el modelo una sola vez por sesion de navegador)
// ---------------------------------------------------------------------------

let sessionPromise: Promise<OrtTypes.InferenceSession> | null = null;
let ortEnvConfigured = false;

function configureOrtEnv(): void {
  if (ortEnvConfigured) {
    return;
  }

  ort.env.wasm.wasmPaths = utilities.resolveWasmBasePath('ort/') || '/ort/';
  // Multi-thread WASM requiere SharedArrayBuffer (headers COOP/COEP).
  // En entornos locales sin crossOriginIsolated, forzamos 1 hilo para evitar bloqueos.
  const canUseThreads = typeof self !== 'undefined' && Boolean(self.crossOriginIsolated);
  ort.env.wasm.numThreads = canUseThreads ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  ortEnvConfigured = true;
}

async function fetchBinaryAsset(relativePath: string, signal?: AbortSignal): Promise<Uint8Array> {
  const url = utilities.resolveApplicationUrl(relativePath) || `/${relativePath}`;
  const response = await fetch(url, { signal });

  if (!response.ok) {
    throw new TBCADAnalysisError(
      'fail',
      `No se pudo cargar /${relativePath} (${response.status} ${response.statusText}).`
    );
  }

  const contentType = (response.headers.get('content-type') || '').toLowerCase();
  if (contentType.includes('text/html')) {
    throw new TBCADAnalysisError(
      'fail',
      `No se encontro /${relativePath} (el servidor devolvio HTML por fallback SPA).`
    );
  }

  const buffer = await response.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  if (bytes.length === 0 || bytes[0] === 0x3c) {
    throw new TBCADAnalysisError(
      'fail',
      `El archivo /${relativePath} esta vacio o no es binario valido.`
    );
  }
  return bytes;
}

async function getInferenceSession(signal?: AbortSignal): Promise<OrtTypes.InferenceSession> {
  configureOrtEnv();

  if (!sessionPromise) {
    sessionPromise = (async () => {
      let rawModelBytes: Uint8Array;
      try {
        rawModelBytes = await fetchBinaryAsset(TBCAD_MODEL_PATH, signal);
      } catch (err) {
        if (err instanceof TBCADAnalysisError) {
          throw new TBCADAnalysisError(
            'fail',
            `${err.message} Verifica que el modelo este en platform/app/public/models/ y reinicia el servidor si lo agregaste recien.`
          );
        }
        throw err;
      }

      const modelDir = TBCAD_MODEL_PATH.slice(0, TBCAD_MODEL_PATH.lastIndexOf('/') + 1);
      const preparedBytes = await prepareOnnxModelBytes(rawModelBytes, async location => {
        const cleanName = location.split('/').pop() || location;
        try {
          return await fetchBinaryAsset(`${modelDir}${cleanName}`, signal);
        } catch (_err) {
          throw new TBCADAnalysisError(
            'fail',
            `El modelo ${TBCAD_MODEL_PATH} (~${Math.round(rawModelBytes.length / 1024)} KB) no tiene los pesos embebidos: requiere "${cleanName}" en platform/app/public/models/. Copia "${cleanName}" junto al .onnx (y reinicia el servidor dev) o re-exporta en un solo archivo con extensions/tbcad/scripts/export_onnx.py.`
          );
        }
      });

      try {
        return await ort.InferenceSession.create(preparedBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
      } catch (err) {
        throw new TBCADAnalysisError('fail', formatOrtError(err));
      }
    })().catch(err => {
      // Limpiar cache si falla (o si se cancela) para permitir reintentos
      sessionPromise = null;
      throw err;
    });
  }

  return sessionPromise;
}

// ---------------------------------------------------------------------------
// Extraccion del frame DICOM activo desde Cornerstone
// ---------------------------------------------------------------------------

function resolveActiveViewport(): any {
  const domElement = document.querySelector('.cornerstone-viewport-element') as HTMLDivElement | null;
  if (domElement) {
    const enabled = getEnabledElement(domElement);
    if (enabled?.viewport) {
      return enabled.viewport;
    }
  }

  const allEnabled = getEnabledElements();
  for (const enabled of allEnabled) {
    if (enabled?.viewport) {
      return enabled.viewport;
    }
  }

  return null;
}

export function extractActiveDicomImage(): ExtractedCornerstoneImage {
  const viewport = resolveActiveViewport();
  if (!viewport) {
    throw new TBCADAnalysisError(
      'invalid',
      'No hay un visor radiologico activo. Abre una radiografia de torax CR/DX antes de ejecutar el analisis.'
    );
  }

  const imageId: string | undefined = viewport.getCurrentImageId?.();
  const csImage =
    viewport.getCornerstoneImage?.() ?? (imageId ? cache.getImage(imageId) : undefined);

  if (csImage) {
    const width = Number(csImage.columns || csImage.width || 0);
    const height = Number(csImage.rows || csImage.height || 0);
    const pixelData: ArrayLike<number> | undefined =
      csImage.getPixelData?.() ?? csImage.voxelManager?.getScalarData?.();

    if (!pixelData || width <= 0 || height <= 0) {
      throw new TBCADAnalysisError(
        'invalid',
        'La imagen DICOM aun no ha terminado de cargarse en el visor.'
      );
    }

    const numberOfComponents = Number(
      csImage.numberOfComponents || (csImage.rgba ? 4 : csImage.color ? 3 : 1)
    );
    const photometric: string | undefined =
      csImage.imageFrame?.photometricInterpretation || csImage.photometricInterpretation;
    const isMonochrome1 = photometric
      ? photometric.toUpperCase() === 'MONOCHROME1'
      : Boolean(csImage.invert && !csImage.color);

    const slope =
      typeof csImage.slope === 'number' && Number.isFinite(csImage.slope) ? csImage.slope : 1;
    const intercept =
      typeof csImage.intercept === 'number' && Number.isFinite(csImage.intercept)
        ? csImage.intercept
        : 0;

    let modality: string | undefined = viewport.modality;
    let viewPosition: string | undefined;
    const resolvedImageId = csImage.imageId || imageId || '';

    if (resolvedImageId) {
      try {
        const instanceMeta = metaData.get('instance', resolvedImageId) as
          | { Modality?: string; ViewPosition?: string }
          | undefined;
        const seriesMeta = metaData.get('generalSeriesModule', resolvedImageId) as
          | { modality?: string }
          | undefined;
        modality = modality || instanceMeta?.Modality || seriesMeta?.modality;
        viewPosition = instanceMeta?.ViewPosition;
      } catch {
        // Metadatos opcionales
      }
    }

    return {
      imageId: resolvedImageId,
      width,
      height,
      pixelData,
      numberOfComponents,
      isMonochrome1,
      slope,
      intercept,
      modality,
      viewPosition,
    };
  }

  // Fallback para viewports genericos sin StackViewport.getCornerstoneImage()
  const vpImageData = viewport.getImageData?.();
  if (vpImageData?.imageData && vpImageData.scalarData) {
    const dims = vpImageData.imageData.getDimensions() as [number, number, number];
    const [width, height] = dims;
    if (width > 0 && height > 0) {
      return {
        imageId: imageId || 'viewport-image',
        width,
        height,
        pixelData: vpImageData.scalarData as ArrayLike<number>,
        numberOfComponents: 1,
        isMonochrome1: false,
        slope: 1,
        intercept: 0,
        modality: viewport.modality,
      };
    }
  }

  throw new TBCADAnalysisError(
    'invalid',
    'No se encontraron datos de pixeles DICOM en el visor activo.'
  );
}

// ---------------------------------------------------------------------------
// Preprocesamiento exacto: [0, 1] + MONOCHROME1 -> resize 224x224 -> RGB ImageNet
// (Sin CLAHE ni filtros de contraste)
// ---------------------------------------------------------------------------

interface ResamplePlan {
  starts: Int32Array;
  ends: Int32Array;
  weights: Float32Array[];
}

function buildTrianglePlan(srcLen: number, dstLen: number): ResamplePlan {
  const scale = srcLen / dstLen;
  const support = scale > 1 ? scale : 1;
  const starts = new Int32Array(dstLen);
  const ends = new Int32Array(dstLen);
  const weights: Float32Array[] = new Array(dstLen);

  for (let dst = 0; dst < dstLen; dst++) {
    const center = (dst + 0.5) * scale - 0.5;
    let start = Math.max(0, Math.ceil(center - support));
    let end = Math.min(srcLen - 1, Math.floor(center + support));

    if (start > end) {
      const nearest = Math.min(srcLen - 1, Math.max(0, Math.round(center)));
      start = nearest;
      end = nearest;
      starts[dst] = start;
      ends[dst] = end;
      weights[dst] = new Float32Array([1]);
      continue;
    }

    const len = end - start + 1;
    const w = new Float32Array(len);
    let wSum = 0;

    for (let i = 0; i < len; i++) {
      const dist = Math.abs(start + i - center);
      const weight = Math.max(0, 1 - dist / support);
      w[i] = weight;
      wSum += weight;
    }

    if (wSum > 0) {
      for (let i = 0; i < len; i++) {
        w[i] /= wSum;
      }
    } else {
      w[0] = 1;
    }

    starts[dst] = start;
    ends[dst] = end;
    weights[dst] = w;
  }

  return { starts, ends, weights };
}

function resizeGrayscaleBilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Float32Array {
  if (srcW === dstW && srcH === dstH) {
    return src;
  }

  const xPlan = buildTrianglePlan(srcW, dstW);
  const yPlan = buildTrianglePlan(srcH, dstH);

  // Paso 1: horizontal (srcW x srcH -> dstW x srcH)
  const horiz = new Float32Array(dstW * srcH);
  for (let y = 0; y < srcH; y++) {
    const srcRowOffset = y * srcW;
    const dstRowOffset = y * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const start = xPlan.starts[dx];
      const end = xPlan.ends[dx];
      const w = xPlan.weights[dx];
      let acc = 0;
      for (let sx = start, k = 0; sx <= end; sx++, k++) {
        acc += src[srcRowOffset + sx] * w[k];
      }
      horiz[dstRowOffset + dx] = acc;
    }
  }

  // Paso 2: vertical (dstW x srcH -> dstW x dstH)
  const out = new Float32Array(dstW * dstH);
  for (let dy = 0; dy < dstH; dy++) {
    const start = yPlan.starts[dy];
    const end = yPlan.ends[dy];
    const w = yPlan.weights[dy];
    const dstRowOffset = dy * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      let acc = 0;
      for (let sy = start, k = 0; sy <= end; sy++, k++) {
        acc += horiz[sy * dstW + dx] * w[k];
      }
      out[dstRowOffset + dx] = acc;
    }
  }

  return out;
}

export function preprocessDicomToTensor(image: ExtractedCornerstoneImage): Float32Array {
  const { width, height, pixelData, numberOfComponents, isMonochrome1, slope, intercept } = image;
  const totalPixels = width * height;
  const gray = new Float32Array(totalPixels);

  let minVal = Infinity;
  let maxVal = -Infinity;

  if (numberOfComponents === 1) {
    for (let i = 0; i < totalPixels; i++) {
      const v = pixelData[i] * slope + intercept;
      gray[i] = v;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  } else {
    for (let i = 0; i < totalPixels; i++) {
      const base = i * numberOfComponents;
      const r = pixelData[base];
      const g = pixelData[base + 1];
      const b = pixelData[base + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[i] = lum;
      if (lum < minVal) minVal = lum;
      if (lum > maxVal) maxVal = lum;
    }
  }

  const range = maxVal - minVal;
  if (range > 0) {
    const invRange = 1 / range;
    if (isMonochrome1) {
      for (let i = 0; i < totalPixels; i++) {
        gray[i] = 1 - (gray[i] - minVal) * invRange;
      }
    } else {
      for (let i = 0; i < totalPixels; i++) {
        gray[i] = (gray[i] - minVal) * invRange;
      }
    }
  } else {
    gray.fill(0);
  }

  const resized = resizeGrayscaleBilinear(gray, width, height, TBCAD_INPUT_SIZE, TBCAD_INPUT_SIZE);
  const planeSize = TBCAD_INPUT_SIZE * TBCAD_INPUT_SIZE;
  const tensorData = new Float32Array(3 * planeSize);

  const rMean = IMAGENET_MEAN[0];
  const gMean = IMAGENET_MEAN[1];
  const bMean = IMAGENET_MEAN[2];
  const rInvStd = 1 / IMAGENET_STD[0];
  const gInvStd = 1 / IMAGENET_STD[1];
  const bInvStd = 1 / IMAGENET_STD[2];

  for (let i = 0; i < planeSize; i++) {
    const v = resized[i];
    tensorData[i] = (v - rMean) * rInvStd;
    tensorData[planeSize + i] = (v - gMean) * gInvStd;
    tensorData[2 * planeSize + i] = (v - bMean) * bInvStd;
  }

  return tensorData;
}

// ---------------------------------------------------------------------------
// Orquestador principal de inferencia local
// ---------------------------------------------------------------------------

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('Analisis cancelado', 'AbortError');
  }
}

function yieldToUI(): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, 0));
}

export async function runTBCADAnalysis(options?: {
  onStep?: (stepIndex: number) => void;
  signal?: AbortSignal;
}): Promise<TBCADInferenceResult> {
  const { onStep, signal } = options ?? {};
  const t0 = performance.now();

  // Paso 0: verificar viewport e imagen DICOM
  onStep?.(0);
  await yieldToUI();
  throwIfAborted(signal);
  const image = extractActiveDicomImage();

  // Paso 1: preprocesamiento 224x224 sin CLAHE
  onStep?.(1);
  await yieldToUI();
  throwIfAborted(signal);
  const tensorData = preprocessDicomToTensor(image);
  const inputTensor = new ort.Tensor('float32', tensorData, [
    1,
    3,
    TBCAD_INPUT_SIZE,
    TBCAD_INPUT_SIZE,
  ]);

  // Paso 2: carga e inferencia ONNX en navegador
  onStep?.(2);
  await yieldToUI();
  throwIfAborted(signal);
  const session = await getInferenceSession(signal);
  throwIfAborted(signal);

  const inputName = session.inputNames[0] || 'input';
  let outputs: OrtTypes.InferenceSession.OnnxValueMapType;
  try {
    outputs = await session.run({ [inputName]: inputTensor });
  } catch (err) {
    throw new TBCADAnalysisError('fail', formatOrtError(err));
  }
  throwIfAborted(signal);

  // Paso 3: extraer prob + cam y calibrar con tau* = 0.67
  onStep?.(3);
  const probTensor = outputs.prob ?? outputs[session.outputNames[0]];
  const camTensor = outputs.cam ?? outputs[session.outputNames[1]];

  if (!probTensor || !camTensor) {
    throw new TBCADAnalysisError(
      'fail',
      'El modelo ONNX no devolvio las salidas esperadas (prob, cam). Re-exporta usando export_onnx.py.'
    );
  }

  const rawProb = Math.min(1, Math.max(0, Number(probTensor.data[0])));
  const isAbnormal = rawProb >= TBCAD_THRESHOLD_PROB;
  const rawScore = Math.round(rawProb * 100);
  // Garantiza coherencia estricta entre la alerta (prob >= 0.67) y el umbral visual 67/100
  const dacScore = isAbnormal
    ? Math.max(TBCAD_THRESHOLD_SCORE, Math.min(100, rawScore))
    : Math.min(TBCAD_THRESHOLD_SCORE - 1, Math.max(0, rawScore));

  const expectedCamLen = TBCAD_INPUT_SIZE * TBCAD_INPUT_SIZE;
  const rawCam = camTensor.data as ArrayLike<number>;
  if (rawCam.length !== expectedCamLen) {
    throw new TBCADAnalysisError(
      'fail',
      `Dimension inesperada del mapa CAM (${rawCam.length} elementos; se esperaban ${expectedCamLen}).`
    );
  }

  const cam = Float32Array.from(rawCam);
  const elapsedSec = (performance.now() - t0) / 1000;

  return {
    imageId: image.imageId,
    prob: rawProb,
    dacScore,
    isAbnormal,
    cam,
    camWidth: TBCAD_INPUT_SIZE,
    camHeight: TBCAD_INPUT_SIZE,
    elapsedSec,
    modality: image.modality,
    viewPosition: image.viewPosition,
  };
}
