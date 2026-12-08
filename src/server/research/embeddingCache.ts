/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Persistent Atomic Disk Embedding Cache & Cached Semantic Signal Extractor
 * Caches unit-level sentence embeddings under data/research/embeddings_cache/<model>/<sha256>.json
 * to avoid duplicate Gemini embedding API calls across retries, lambda sweeps, and re-runs.
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import zlib from 'zlib';
import { GoogleGenAI } from '@google/genai';
import { resolveServerGeminiApiKey } from '../credentials.ts';
import { SemanticSignalValue, SentenceUnit } from '../types.ts';
import {
  ALLOWED_EMBEDDING_MODEL_IDS,
  DEFAULT_EMBEDDING_MODEL,
  recordModelCapabilityObservation,
} from '../models.config.ts';
import { computeDisplacementFromEmbeddings } from '../signals/semantic.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DEFAULT_EMBEDDING_CACHE_DIR = path.resolve(
  __dirname,
  '../../../data/research/embeddings_cache'
);

export interface CachedEmbeddingEntry {
  cache_schema_version: '1.0.0';
  model: string;
  text_sha256: string;
  dimension: number;
  vector: number[];
  cached_at: string;
}

interface ConsolidatedEmbeddingBundle {
  bundle_schema_version: '1.0.0';
  model: string;
  updated_at: string;
  entries: Record<string, CachedEmbeddingEntry>;
}

const inMemoryBundleCache = new Map<
  string,
  { mtimeMs: number; entries: Map<string, CachedEmbeddingEntry> }
>();

export function sanitizePathSegment(seg: string): string {
  if (!seg || seg === '.' || seg === '..' || seg.includes('..') || seg.includes('/') || seg.includes('\\')) {
    throw new Error(`Invalid path segment "${seg}".`);
  }
  const cleaned = seg.replace(/[^a-zA-Z0-9._-]/g, '_');
  if (!cleaned || cleaned === '.' || cleaned === '..') {
    throw new Error(`Invalid path segment "${seg}".`);
  }
  return cleaned;
}

export function computeTextSha256(text: string): string {
  return crypto.createHash('sha256').update(text, 'utf8').digest('hex');
}

export function isValidEmbeddingVector(vec: unknown): vec is number[] {
  return (
    Array.isArray(vec) &&
    vec.length > 0 &&
    vec.every((n) => typeof n === 'number' && Number.isFinite(n))
  );
}

function writeBufferAtomic(targetPath: string, content: Buffer | string): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  if (typeof content === 'string') {
    fs.writeFileSync(tmpPath, content, 'utf8');
  } else {
    fs.writeFileSync(tmpPath, content);
  }
  fs.renameSync(tmpPath, targetPath);
}

function resolveCacheFilePath(baseDir: string, modelName: string, textHash: string): string {
  const resolvedBase = path.resolve(baseDir);
  const safeModel = sanitizePathSegment(modelName);
  const safeHash = sanitizePathSegment(textHash);
  const target = path.resolve(resolvedBase, safeModel, `${safeHash}.json`);
  if (!target.startsWith(resolvedBase + path.sep)) {
    throw new Error('Path traversal rejected in embedding cache path resolution.');
  }
  return target;
}

function resolveCacheBundlePath(baseDir: string, modelName: string): string {
  const resolvedBase = path.resolve(baseDir);
  const safeModel = sanitizePathSegment(modelName);
  const target = path.resolve(resolvedBase, `${safeModel}.bundle.json.gz`);
  if (!target.startsWith(resolvedBase + path.sep)) {
    throw new Error('Path traversal rejected in embedding bundle path resolution.');
  }
  return target;
}

function loadBundleEntries(
  modelName: string,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): Map<string, CachedEmbeddingEntry> {
  const bundlePath = resolveCacheBundlePath(cacheDir, modelName);
  if (!fs.existsSync(bundlePath)) {
    return new Map();
  }
  try {
    const stat = fs.statSync(bundlePath);
    const cached = inMemoryBundleCache.get(bundlePath);
    if (cached && cached.mtimeMs === stat.mtimeMs) {
      return cached.entries;
    }
    const rawJson = zlib.gunzipSync(fs.readFileSync(bundlePath)).toString('utf8');
    const parsed = JSON.parse(rawJson) as Partial<ConsolidatedEmbeddingBundle>;
    const entries = new Map<string, CachedEmbeddingEntry>();
    if (parsed?.entries && typeof parsed.entries === 'object') {
      for (const [hash, ent] of Object.entries(parsed.entries)) {
        if (
          ent &&
          ent.model === modelName &&
          ent.text_sha256 === hash &&
          isValidEmbeddingVector(ent.vector) &&
          ent.vector.length === ent.dimension
        ) {
          entries.set(hash, ent);
        }
      }
    }
    inMemoryBundleCache.set(bundlePath, { mtimeMs: stat.mtimeMs, entries });
    return entries;
  } catch {
    return new Map();
  }
}

function persistBundleEntries(
  modelName: string,
  entries: Map<string, CachedEmbeddingEntry>,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): void {
  const bundlePath = resolveCacheBundlePath(cacheDir, modelName);
  const obj: Record<string, CachedEmbeddingEntry> = {};
  for (const k of Array.from(entries.keys()).sort()) {
    obj[k] = entries.get(k)!;
  }
  const payload: ConsolidatedEmbeddingBundle = {
    bundle_schema_version: '1.0.0',
    model: modelName,
    updated_at: new Date().toISOString(),
    entries: obj,
  };
  const gz = zlib.gzipSync(Buffer.from(JSON.stringify(payload), 'utf8'), { level: 6 });
  writeBufferAtomic(bundlePath, gz);
  try {
    const stat = fs.statSync(bundlePath);
    inMemoryBundleCache.set(bundlePath, { mtimeMs: stat.mtimeMs, entries });
  } catch {
    // Non-fatal
  }
}

export function readCachedEmbedding(
  modelName: string,
  textHash: string,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): CachedEmbeddingEntry | null {
  try {
    const bundleEntries = loadBundleEntries(modelName, cacheDir);
    const fromBundle = bundleEntries.get(textHash);
    if (fromBundle) return fromBundle;

    const filePath = resolveCacheFilePath(cacheDir, modelName, textHash);
    if (!fs.existsSync(filePath)) return null;
    const raw = JSON.parse(fs.readFileSync(filePath, 'utf8')) as CachedEmbeddingEntry;
    if (
      !raw ||
      raw.model !== modelName ||
      raw.text_sha256 !== textHash ||
      !isValidEmbeddingVector(raw.vector) ||
      raw.vector.length !== raw.dimension
    ) {
      return null;
    }
    return raw;
  } catch {
    return null;
  }
}

export function writeCachedEmbeddingsBatch(
  newEntries: CachedEmbeddingEntry[],
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): void {
  if (newEntries.length === 0) return;
  const byModel = new Map<string, CachedEmbeddingEntry[]>();
  for (const entry of newEntries) {
    if (!isValidEmbeddingVector(entry.vector)) {
      throw new Error('Cannot cache invalid or non-finite embedding vector.');
    }
    const arr = byModel.get(entry.model) || [];
    arr.push(entry);
    byModel.set(entry.model, arr);
  }
  for (const [modelName, list] of byModel.entries()) {
    const existing = new Map(loadBundleEntries(modelName, cacheDir));
    for (const entry of list) {
      existing.set(entry.text_sha256, entry);
    }
    persistBundleEntries(modelName, existing, cacheDir);
  }
}

export function writeCachedEmbedding(
  entry: CachedEmbeddingEntry,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): void {
  writeCachedEmbeddingsBatch([entry], cacheDir);
}

/**
 * Compacts legacy per-sentence JSON files under <cacheDir>/<model>/*.json into a single
 * gzipped bundle file <cacheDir>/<model>.bundle.json.gz and removes redundant per-unit files.
 */
export function compactEmbeddingCache(
  modelName: string,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): {
  model: string;
  total_bundled_entries: number;
  removed_legacy_files: number;
  bundle_path: string;
  bundle_bytes: number;
} {
  const resolvedBase = path.resolve(cacheDir);
  const safeModel = sanitizePathSegment(modelName);
  const legacyDir = path.resolve(resolvedBase, safeModel);
  const entries = new Map(loadBundleEntries(modelName, cacheDir));
  const removableFiles: string[] = [];

  if (legacyDir.startsWith(resolvedBase + path.sep) && fs.existsSync(legacyDir)) {
    const files = fs.readdirSync(legacyDir).filter((f) => f.endsWith('.json') && !f.includes('.tmp.'));
    for (const file of files) {
      const full = path.resolve(legacyDir, file);
      if (!full.startsWith(legacyDir + path.sep)) continue;
      try {
        const raw = JSON.parse(fs.readFileSync(full, 'utf8')) as CachedEmbeddingEntry;
        if (
          raw &&
          raw.model === modelName &&
          typeof raw.text_sha256 === 'string' &&
          isValidEmbeddingVector(raw.vector) &&
          raw.vector.length === raw.dimension
        ) {
          entries.set(raw.text_sha256, raw);
          removableFiles.push(full);
        }
      } catch {
        // Ignore corrupt legacy entry
      }
    }
  }

  const bundlePath = resolveCacheBundlePath(cacheDir, modelName);
  if (entries.size > 0) {
    persistBundleEntries(modelName, entries, cacheDir);
  }

  let removed = 0;
  for (const full of removableFiles) {
    try {
      fs.unlinkSync(full);
      removed++;
    } catch {
      // Non-fatal
    }
  }
  try {
    if (fs.existsSync(legacyDir) && fs.readdirSync(legacyDir).length === 0) {
      fs.rmdirSync(legacyDir);
    }
  } catch {
    // Non-fatal
  }

  const bundleBytes = fs.existsSync(bundlePath) ? fs.statSync(bundlePath).size : 0;
  return {
    model: modelName,
    total_bundled_entries: entries.size,
    removed_legacy_files: removed,
    bundle_path: bundlePath,
    bundle_bytes: bundleBytes,
  };
}

export interface CachedSemanticExtractionResult {
  values: SemanticSignalValue[];
  model: string;
  units_embedded: number;
  cache_hits: number;
  cache_misses: number;
  embedding_api_calls: number;
  embedding_dimension: number | null;
}

/**
 * Extracts adjacent-unit semantic displacement S_t using atomic per-unit SHA-256 disk caching.
 * Repeated runs or lambda sweeps hit disk cache with zero redundant Gemini embedding API calls.
 */
export async function extractSemanticDynamicsWithCache(
  units: SentenceUnit[],
  options?: {
    model?: string;
    apiKey?: string;
    cacheDir?: string;
    client?: GoogleGenAI;
    embedTextsFn?: (texts: string[], model: string) => Promise<number[][]>;
    mockEmbeddings?: number[][];
  }
): Promise<CachedSemanticExtractionResult> {
  const modelName = (options?.model || DEFAULT_EMBEDDING_MODEL).trim();
  const cacheDir = options?.cacheDir || DEFAULT_EMBEDDING_CACHE_DIR;

  if (
    !options?.mockEmbeddings &&
    !options?.embedTextsFn &&
    !options?.client &&
    !ALLOWED_EMBEDDING_MODEL_IDS.has(modelName)
  ) {
    const allowlistErr = new Error(
      `Embedding model "${modelName}" is not in the server-side allowlist (${Array.from(ALLOWED_EMBEDDING_MODEL_IDS).join(', ')}).`
    );
    (allowlistErr as any).code = 'UNSUPPORTED_EMBEDDING_MODEL';
    (allowlistErr as any).statusCode = 400;
    throw allowlistErr;
  }

  if (units.length === 0) {
    return {
      values: [],
      model: modelName,
      units_embedded: 0,
      cache_hits: 0,
      cache_misses: 0,
      embedding_api_calls: 0,
      embedding_dimension: null,
    };
  }

  // If offline unit test provides explicit positional mockEmbeddings
  if (options?.mockEmbeddings) {
    if (options.mockEmbeddings.length !== units.length) {
      throw new Error(
        `Mock embeddings count (${options.mockEmbeddings.length}) does not match units count (${units.length}).`
      );
    }
    for (let i = 0; i < options.mockEmbeddings.length; i++) {
      if (!isValidEmbeddingVector(options.mockEmbeddings[i])) {
        throw new Error(`Invalid mock embedding vector at unit ${i}.`);
      }
    }
    const values = computeDisplacementFromEmbeddings(options.mockEmbeddings, modelName);
    return {
      values,
      model: modelName,
      units_embedded: units.length,
      cache_hits: 0,
      cache_misses: 0,
      embedding_api_calls: 0,
      embedding_dimension: options.mockEmbeddings[0]?.length ?? null,
    };
  }

  // 1. Check disk cache for each unit
  const unitHashes = units.map((u) => computeTextSha256(u.text));
  const resolvedVectors: (number[] | null)[] = new Array(units.length).fill(null);
  let cacheHits = 0;

  // Deduplicate misses within the same response
  const missIndexByHash = new Map<string, number>();
  const missTexts: string[] = [];
  const missHashes: string[] = [];

  for (let i = 0; i < units.length; i++) {
    const h = unitHashes[i];
    const cached = readCachedEmbedding(modelName, h, cacheDir);
    if (cached) {
      resolvedVectors[i] = cached.vector;
      cacheHits++;
    } else if (!missIndexByHash.has(h)) {
      missIndexByHash.set(h, missTexts.length);
      missTexts.push(units[i].text);
      missHashes.push(h);
    }
  }

  const cacheMisses = units.length - cacheHits;
  let apiCalls = 0;

  // 2. Fetch uncached unique texts if any
  if (missTexts.length > 0) {
    let fetchedVectors: number[][];
    if (options?.embedTextsFn) {
      fetchedVectors = await options.embedTextsFn(missTexts, modelName);
      apiCalls = 1;
    } else {
      const apiKey = resolveServerGeminiApiKey(options?.apiKey);
      if (!apiKey) {
        const keyErr = new Error(
          'GEMINI_API_KEY is not configured in server environment. Cannot extract semantic embeddings for uncached units.'
        );
        (keyErr as any).code = 'MISSING_API_KEY';
        throw keyErr;
      }

      const ai =
        options?.client ||
        new GoogleGenAI({
          apiKey,
          httpOptions: {
            headers: {
              'User-Agent': 'aistudio-build',
            },
          },
        });

      const contents = missTexts.map((txt) => ({ parts: [{ text: txt }] }));
      const response = await ai.models.embedContent({
        model: modelName,
        contents,
      });
      apiCalls = 1;

      const responseEmbeddings = response.embeddings;
      if (!responseEmbeddings || !Array.isArray(responseEmbeddings) || responseEmbeddings.length !== missTexts.length) {
        throw new Error(
          `Gemini embedContent returned ${responseEmbeddings?.length ?? 0} embeddings for ${missTexts.length} uncached units.`
        );
      }

      fetchedVectors = responseEmbeddings.map((e, idx) => {
        if (!e || !isValidEmbeddingVector(e.values)) {
          throw new Error(`Returned embedding at index ${idx} is empty or contains non-finite values.`);
        }
        return e.values;
      });

      if (!options?.client) {
        recordModelCapabilityObservation(modelName, {
          generationStatus: 'supported',
          supportsLogprobs: false,
          logprobsStatus: 'unsupported',
          verifiedInEnvironment: true,
          probeNotes: `Verified live batch embedContent (${fetchedVectors[0]?.length || 0} dimensions).`,
        });
      }
    }

    if (fetchedVectors.length !== missTexts.length) {
      throw new Error(
        `Embedder returned ${fetchedVectors.length} vectors for ${missTexts.length} uncached unique units.`
      );
    }

    // Persist newly fetched embeddings atomically to disk in one consolidated bundle write
    const nowIso = new Date().toISOString();
    const batchToPersist: CachedEmbeddingEntry[] = [];
    for (let m = 0; m < missTexts.length; m++) {
      const vec = fetchedVectors[m];
      if (!isValidEmbeddingVector(vec)) {
        throw new Error(`Invalid non-finite embedding vector returned for miss index ${m}.`);
      }
      batchToPersist.push({
        cache_schema_version: '1.0.0',
        model: modelName,
        text_sha256: missHashes[m],
        dimension: vec.length,
        vector: vec,
        cached_at: nowIso,
      });
    }
    writeCachedEmbeddingsBatch(batchToPersist, cacheDir);

    // Populate resolvedVectors for all missed units
    for (let i = 0; i < units.length; i++) {
      if (resolvedVectors[i] === null) {
        const missIdx = missIndexByHash.get(unitHashes[i]);
        if (missIdx === undefined) {
          throw new Error(`Internal cache resolution mismatch at unit index ${i}.`);
        }
        resolvedVectors[i] = fetchedVectors[missIdx];
      }
    }
  }

  // 3. Enforce uniform non-zero finite dimensions across all units
  const finalVectors = resolvedVectors as number[][];
  const expectedDim = finalVectors[0]?.length || 0;
  if (expectedDim === 0) {
    throw new Error('Embedding dimension cannot be zero.');
  }
  for (let i = 0; i < finalVectors.length; i++) {
    if (!isValidEmbeddingVector(finalVectors[i]) || finalVectors[i].length !== expectedDim) {
      throw new Error(
        `Inconsistent embedding dimension at unit ${i}: expected ${expectedDim}, found ${finalVectors[i]?.length ?? 0}.`
      );
    }
  }

  const values = computeDisplacementFromEmbeddings(finalVectors, modelName);

  return {
    values,
    model: modelName,
    units_embedded: units.length,
    cache_hits: cacheHits,
    cache_misses: cacheMisses,
    embedding_api_calls: apiCalls,
    embedding_dimension: expectedDim,
  };
}
