/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Semantic Dynamics Signal Extractor (S_t)
 * Measures adjacent-unit cosine displacement in representation space:
 *   S_t = 1 - cos_sim(e_{t-1}, e_t)  for t >= 1
 *
 * CRITICAL SCIENTIFIC PRINCIPLES:
 * 1. Semantic displacement measures topic or representational drift, NOT factual truth.
 * 2. Unit t=0 has no predecessor; its displacement MUST be null, NEVER an invented zero.
 * 3. Single-unit responses (T=1) have no transition; displacement is null.
 * 4. Embedding calls are NOT target LLM generations. Usage is tracked separately.
 */

import { GoogleGenAI } from '@google/genai';
import { SemanticSignalValue, SentenceUnit } from '../types.ts';
import {
  ALLOWED_EMBEDDING_MODEL_IDS,
  DEFAULT_EMBEDDING_MODEL,
  recordModelCapabilityObservation,
} from '../models.config.ts';
import { resolveServerGeminiApiKey } from '../credentials.ts';

export { DEFAULT_EMBEDDING_MODEL };

/**
 * Calculates cosine similarity between two numeric vectors.
 */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) {
    throw new Error(
      `Dimension mismatch in cosine similarity calculation: ${a.length} vs ${b.length}`
    );
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  if (denominator <= 1e-12) {
    return 0.0;
  }

  const sim = dot / denominator;
  // Numerical clamp to [-1, 1]
  return Math.max(-1.0, Math.min(1.0, sim));
}

/**
 * Computes semantic displacement sequence from an array of embeddings.
 * For t=0: displacement is null (boundary condition).
 * For t>=1: displacement is 1 - cosine_similarity(e_{t-1}, e_t).
 */
export function computeDisplacementFromEmbeddings(
  embeddings: number[][],
  modelName: string
): SemanticSignalValue[] {
  const result: SemanticSignalValue[] = [];

  for (let t = 0; t < embeddings.length; t++) {
    const emb = embeddings[t];
    const dim = emb ? emb.length : null;

    if (t === 0) {
      // First sentence unit has no predecessor; explicitly null
      result.push({
        displacement: null,
        embedding_dimension: dim,
        source: 'gemini_embedding',
        model: modelName,
      });
    } else {
      const prev = embeddings[t - 1];
      if (!emb || !prev || emb.length === 0 || prev.length === 0) {
        throw new Error(`Invalid or empty embedding vector encountered at index ${t}.`);
      }
      const sim = cosineSimilarity(prev, emb);
      const displacement = 1.0 - sim;

      result.push({
        displacement: parseFloat(displacement.toFixed(4)),
        embedding_dimension: dim,
        source: 'gemini_embedding',
        model: modelName,
      });
    }
  }

  return result;
}

/**
 * Fetches embeddings using the Gemini API client and calculates semantic displacement.
 * Supports passing a pre-instantiated client or options for test mocking.
 */
export async function extractSemanticDynamics(
  units: SentenceUnit[],
  options?: {
    model?: string;
    apiKey?: string;
    client?: GoogleGenAI;
    mockEmbeddings?: number[][];
  }
): Promise<{
  values: SemanticSignalValue[];
  call_count: number;
  model: string;
  units_embedded: number;
}> {
  const modelName = (options?.model || DEFAULT_EMBEDDING_MODEL).trim();

  if (!options?.mockEmbeddings && !options?.client && !ALLOWED_EMBEDDING_MODEL_IDS.has(modelName)) {
    const allowlistErr = new Error(
      `Embedding model "${modelName}" is not in the server-side allowlist (${Array.from(ALLOWED_EMBEDDING_MODEL_IDS).join(', ')}).`
    );
    (allowlistErr as any).code = 'UNSUPPORTED_EMBEDDING_MODEL';
    (allowlistErr as any).statusCode = 400;
    throw allowlistErr;
  }

  if (units.length === 0) {
    return { values: [], call_count: 0, model: modelName, units_embedded: 0 };
  }

  // Mathematically, a single sentence (T=1) has no adjacent transition (S_0 = null),
  // so no external embedding API call is needed when live extraction runs on 1 unit.
  if (units.length === 1 && !options?.mockEmbeddings) {
    return {
      values: [
        {
          displacement: null,
          embedding_dimension: null,
          source: 'gemini_embedding',
          model: modelName,
        },
      ],
      call_count: 0,
      model: modelName,
      units_embedded: 0,
    };
  }

  // If mock embeddings provided (for offline unit tests), use them directly
  if (options?.mockEmbeddings) {
    if (options.mockEmbeddings.length !== units.length) {
      throw new Error(
        `Mock embeddings count (${options.mockEmbeddings.length}) does not match units count (${units.length})`
      );
    }
    const values = computeDisplacementFromEmbeddings(options.mockEmbeddings, modelName);
    return {
      values,
      call_count: 0,
      model: modelName,
      units_embedded: units.length,
    };
  }

  // Obtain API client
  const apiKey = resolveServerGeminiApiKey(options?.apiKey);
  if (!apiKey) {
    const authErr = new Error(
      'GEMINI_API_KEY is not configured in server environment. Cannot extract semantic embeddings.'
    );
    (authErr as any).code = 'AUTHENTICATION_REQUIRED';
    (authErr as any).statusCode = 401;
    (authErr as any).actionable_guidance =
      'Configure GEMINI_API_KEY in server environment secrets before running live embedding extraction.';
    throw authErr;
  }

  const ai =
    options?.client ||
    new GoogleGenAI({
      apiKey,
      httpOptions: {
        timeout: 20000,
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });

  // Batch embed all sentence units in a single API call
  // Passing Content objects ensures the API produces one embedding per sentence unit
  const contents = units.map((u) => ({ parts: [{ text: u.text }] }));

  let response: any;
  try {
    response = await ai.models.embedContent({
      model: modelName,
      contents,
    });
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    const errStatus =
      typeof (err as any)?.status === 'number'
        ? (err as any).status
        : typeof (err as any)?.statusCode === 'number'
        ? (err as any).statusCode
        : null;
    if (errStatus === 429 || /429|resource_exhausted|quota/i.test(msg)) {
      const quotaErr = new Error(
        `Embedding model "${modelName}" quota exceeded or unavailable on current tier: ${msg}`
      );
      (quotaErr as any).code = 'QUOTA_EXCEEDED';
      (quotaErr as any).statusCode = 429;
      (quotaErr as any).actionable_guidance =
        'Embedding API quota is exhausted. Wait for quota reset or use Offline demo to inspect cached analyses.';
      throw quotaErr;
    }
    if (
      errStatus === 401 ||
      errStatus === 403 ||
      /401|403|unauthenticated|permission|api key|api_key_invalid/i.test(msg)
    ) {
      const authErr = new Error(`Embedding authentication failure: ${msg}`);
      (authErr as any).code = 'AUTHENTICATION_REQUIRED';
      (authErr as any).statusCode = errStatus === 401 ? 401 : 403;
      (authErr as any).actionable_guidance =
        'Verify that your GEMINI_API_KEY is configured with embedding access.';
      throw authErr;
    }
    if (errStatus === 404 || /404|not_found|no longer available/i.test(msg)) {
      const notFoundErr = new Error(`Embedding model "${modelName}" was not found: ${msg}`);
      (notFoundErr as any).code = 'EMBEDDING_MODEL_NOT_FOUND';
      (notFoundErr as any).statusCode = 404;
      (notFoundErr as any).actionable_guidance =
        'Select a supported embedding model from GET /api/models.';
      throw notFoundErr;
    }
    const svcErr = new Error(`Embedding service unavailable (${modelName}): ${msg}`);
    (svcErr as any).code = 'EMBEDDING_SERVICE_UNAVAILABLE';
    (svcErr as any).statusCode = 503;
    (svcErr as any).actionable_guidance =
      'The embedding service is temporarily unavailable. You can retry analysis without regenerating the answer.';
    throw svcErr;
  }

  const responseEmbeddings = response?.embeddings;
  if (!responseEmbeddings || !Array.isArray(responseEmbeddings) || responseEmbeddings.length === 0) {
    const emptyErr = new Error('Gemini embedContent returned empty embeddings array.');
    (emptyErr as any).code = 'EMBEDDING_SERVICE_UNAVAILABLE';
    (emptyErr as any).statusCode = 502;
    (emptyErr as any).actionable_guidance =
      'The embedding service returned an empty vector list. Retry analysis without regenerating the answer.';
    throw emptyErr;
  }

  const vectorList: number[][] = responseEmbeddings.map((e, idx) => {
    if (!e || !e.values || !Array.isArray(e.values)) {
      const malformedErr = new Error(`Embedding at index ${idx} contains no valid values array.`);
      (malformedErr as any).code = 'EMBEDDING_SERVICE_UNAVAILABLE';
      (malformedErr as any).statusCode = 502;
      throw malformedErr;
    }
    return e.values;
  });

  if (vectorList.length !== units.length) {
    const mismatchErr = new Error(
      `Returned embedding count (${vectorList.length}) did not match submitted sentence count (${units.length}).`
    );
    (mismatchErr as any).code = 'EMBEDDING_SERVICE_UNAVAILABLE';
    (mismatchErr as any).statusCode = 502;
    throw mismatchErr;
  }

  const values = computeDisplacementFromEmbeddings(vectorList, modelName);

  if (!options?.client) {
    recordModelCapabilityObservation(modelName, {
      generationStatus: 'supported',
      supportsLogprobs: false,
      logprobsStatus: 'unsupported',
      verifiedInEnvironment: true,
      probeNotes: `Verified live batch embedContent (${vectorList[0]?.length || 0} dimensions).`,
    });
  }

  return {
    values,
    call_count: 1,
    model: modelName,
    units_embedded: units.length,
  };
}
