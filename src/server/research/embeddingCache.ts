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
import { GoogleGenAI } from '@google/genai';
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

function writeFileAtomic(targetPath: string, content: string): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmpPath, content, 'utf8');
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

export function readCachedEmbedding(
  modelName: string,
  textHash: string,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): CachedEmbeddingEntry | null {
  try {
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

export function writeCachedEmbedding(
  entry: CachedEmbeddingEntry,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): void {
  if (!isValidEmbeddingVector(entry.vector)) {
    throw new Error('Cannot cache invalid or non-finite embedding vector.');
  }
  const filePath = resolveCacheFilePath(cacheDir, entry.model, entry.text_sha256);
  writeFileAtomic(filePath, JSON.stringify(entry));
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
      const apiKey = options?.apiKey || process.env.GEMINI_API_KEY;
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

    // Persist newly fetched embeddings atomically to disk
    const nowIso = new Date().toISOString();
    for (let m = 0; m < missTexts.length; m++) {
      const vec = fetchedVectors[m];
      if (!isValidEmbeddingVector(vec)) {
        throw new Error(`Invalid non-finite embedding vector returned for miss index ${m}.`);
      }
      writeCachedEmbedding(
        {
          cache_schema_version: '1.0.0',
          model: modelName,
          text_sha256: missHashes[m],
          dimension: vec.length,
          vector: vec,
          cached_at: nowIso,
        },
        cacheDir
      );
    }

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
