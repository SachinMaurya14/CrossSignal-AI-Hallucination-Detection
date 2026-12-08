/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Gemini Inference Engine & Provider-Independent Generation Adapter
 * Enforces single-pass generation with frozen parameters, server-side allowlist validation,
 * runtime capability recording, and strict missing-logprob handling (never -999.0).
 */

import { GoogleGenAI } from '@google/genai';
import crypto from 'crypto';
import {
  ChosenTokenMetadata,
  GenerateRequest,
  GenerateResult,
  LLMGenerationProvider,
  TopCandidateToken,
} from './types.ts';

import {
  DEFAULT_GENERATION_MODEL,
  ALLOWED_GENERATION_MODEL_IDS,
  getEffectiveModelsSnapshot,
  recordModelCapabilityObservation,
} from './models.config.ts';
import { resolveServerGeminiApiKey } from './credentials.ts';

export { DEFAULT_GENERATION_MODEL };
export const MAX_PROMPT_LENGTH = 10000;
export const ALLOWED_MODELS = ALLOWED_GENERATION_MODEL_IDS;

/**
 * Validates the generation request parameters and enforces the server-side model allowlist.
 */
export function validateGenerateRequest(body: unknown): {
  valid: boolean;
  error?: string;
  code?: string;
  data?: GenerateRequest;
} {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return {
      valid: false,
      code: 'INVALID_REQUEST_BODY',
      error: 'Request body must be a JSON object containing a prompt property.',
    };
  }

  const { prompt, model, request_logprobs } = body as Record<string, unknown>;

  if (typeof prompt !== 'string') {
    return {
      valid: false,
      code: 'MISSING_PROMPT',
      error: 'Field "prompt" is required and must be a string.',
    };
  }

  const trimmed = prompt.trim();
  if (trimmed.length === 0) {
    return {
      valid: false,
      code: 'EMPTY_PROMPT',
      error: 'Prompt must not be empty or whitespace only.',
    };
  }

  if (trimmed.length > MAX_PROMPT_LENGTH) {
    return {
      valid: false,
      code: 'PROMPT_TOO_LONG',
      error: `Prompt exceeds maximum allowed length of ${MAX_PROMPT_LENGTH} characters.`,
    };
  }

  if (model !== undefined && typeof model !== 'string') {
    return {
      valid: false,
      code: 'INVALID_MODEL_TYPE',
      error: 'Field "model" must be a string if provided.',
    };
  }

  const modelName =
    typeof model === 'string' && model.trim().length > 0
      ? model.trim()
      : DEFAULT_GENERATION_MODEL;

  if (!ALLOWED_GENERATION_MODEL_IDS.has(modelName)) {
    return {
      valid: false,
      code: 'UNSUPPORTED_MODEL',
      error: `Model "${modelName}" is not in the server-side allowlist. Allowed models: ${Array.from(ALLOWED_GENERATION_MODEL_IDS).join(', ')}.`,
    };
  }

  return {
    valid: true,
    data: {
      prompt: trimmed,
      model: modelName,
      request_logprobs: request_logprobs !== false,
    },
  };
}

/**
 * Normalizes raw token log-probability entries.
 * Never coerces missing or non-finite values to -999.0; returns null instead.
 */
function sanitizeLogProbability(val: unknown): number | null {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return val;
  }
  return null;
}

/**
 * Executes exactly one single-pass generation via Gemini API.
 */
export async function executeSinglePassGeneration(
  params: GenerateRequest,
  options?: {
    apiKey?: string;
    client?: GoogleGenAI;
  }
): Promise<GenerateResult> {
  const startTime = Date.now();
  const requestId = crypto.randomUUID();
  const promptHash = crypto
    .createHash('sha256')
    .update(params.prompt, 'utf8')
    .digest('hex');

  const modelName = (params.model || DEFAULT_GENERATION_MODEL).trim();
  const requestLogprobs = params.request_logprobs !== false;
  const warnings: string[] = [];

  // Enforce allowlist for all non-mocked invocations
  if (!options?.client && !ALLOWED_GENERATION_MODEL_IDS.has(modelName)) {
    const allowlistErr = new Error(
      `Model "${modelName}" is not in the server-side allowlist (${Array.from(ALLOWED_GENERATION_MODEL_IDS).join(', ')}).`
    );
    (allowlistErr as any).code = 'UNSUPPORTED_MODEL';
    (allowlistErr as any).statusCode = 400;
    (allowlistErr as any).actionable_guidance = `Select an allowlisted model from GET /api/models (default: ${DEFAULT_GENERATION_MODEL}).`;
    throw allowlistErr;
  }

  const apiKey = resolveServerGeminiApiKey(options?.apiKey);
  if (!apiKey) {
    const missingKeyErr = new Error(
      'GEMINI_API_KEY is not configured in server environment. Cannot perform generation.'
    );
    (missingKeyErr as any).code = 'AUTHENTICATION_REQUIRED';
    (missingKeyErr as any).statusCode = 401;
    (missingKeyErr as any).actionable_guidance =
      'Configure GEMINI_API_KEY in server environment secrets before running live generation.';
    throw missingKeyErr;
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

  // Target generation config: frozen temperature = 0 for Gemini 3.x models.
  // Gemini 4.x models prohibit legacy sampling params (temperature/topP/topK).
  const isGemini4Series = /^gemini-4-/i.test(modelName);
  const config: Record<string, unknown> = isGemini4Series ? {} : { temperature: 0 };

  if (requestLogprobs) {
    config.responseLogprobs = true;
    config.logprobs = 5;
  }

  let response: any;
  try {
    // CRITICAL: Exactly one generation invocation
    response = await ai.models.generateContent({
      model: modelName,
      contents: params.prompt,
      config,
    });
  } catch (err: unknown) {
    const errorMsg = err instanceof Error ? err.message : String(err);
    const errStatus =
      typeof (err as any)?.status === 'number'
        ? (err as any).status
        : typeof (err as any)?.statusCode === 'number'
        ? (err as any).statusCode
        : null;
    const isLogprobRejection =
      requestLogprobs &&
      (/logprob/i.test(errorMsg) ||
        /unsupported parameter/i.test(errorMsg) ||
        /invalid argument/i.test(errorMsg));

    if (isLogprobRejection) {
      if (!options?.client) {
        recordModelCapabilityObservation(modelName, {
          supportsLogprobs: false,
          logprobsStatus: 'unsupported',
          probeNotes: `API rejected responseLogprobs request: ${errorMsg.slice(0, 140)}`,
        });
      }
      const rejectionError = new Error(
        `Target model "${modelName}" does not support or rejected the log-probability configuration: ${errorMsg}`
      );
      (rejectionError as any).code = 'LOGPROBS_REJECTED';
      (rejectionError as any).statusCode = 400;
      (rejectionError as any).actionable_guidance =
        'To generate with this model without token confidence statistics, explicitly set "request_logprobs": false in your request to run the documented no-confidence research configuration.';
      throw rejectionError;
    }

    if (errStatus === 404 || /404|not_found|no longer available/i.test(errorMsg)) {
      if (!options?.client) {
        recordModelCapabilityObservation(modelName, {
          generationStatus: 'unavailable',
          verifiedInEnvironment: false,
          probeNotes: `Model unavailable (404): ${errorMsg.slice(0, 140)}`,
        });
      }
      const notFoundError = new Error(
        `Target model "${modelName}" was not found or is no longer available to this project: ${errorMsg}`
      );
      (notFoundError as any).code = 'MODEL_NOT_FOUND';
      (notFoundError as any).statusCode = 404;
      (notFoundError as any).actionable_guidance =
        `Please select a currently supported model such as ${DEFAULT_GENERATION_MODEL}.`;
      throw notFoundError;
    }

    if (errStatus === 429 || /429|resource_exhausted|quota/i.test(errorMsg)) {
      if (!options?.client) {
        recordModelCapabilityObservation(modelName, {
          generationStatus: 'quota_blocked',
          verifiedInEnvironment: false,
          probeNotes: 'API quota limit reached or requires billing-enabled project (429 RESOURCE_EXHAUSTED).',
        });
      }
      const quotaError = new Error(
        `Target model "${modelName}" quota exceeded or unavailable on current tier: ${errorMsg}`
      );
      (quotaError as any).code = 'QUOTA_EXCEEDED';
      (quotaError as any).statusCode = 429;
      (quotaError as any).actionable_guidance =
        'Check quota/billing tier or select another allowlisted model from GET /api/models.';
      throw quotaError;
    }

    if (errStatus === 503 || /503|high demand|unavailable/i.test(errorMsg)) {
      const demandError = new Error(
        `Target model "${modelName}" is currently experiencing high demand: ${errorMsg}`
      );
      (demandError as any).code = 'MODEL_HIGH_DEMAND';
      (demandError as any).statusCode = 503;
      (demandError as any).actionable_guidance =
        'Spikes in demand are usually temporary. Please retry your generation request shortly.';
      throw demandError;
    }

    if (
      errStatus === 401 ||
      errStatus === 403 ||
      /401|403|unauthenticated|permission|api key|api_key_invalid/i.test(errorMsg)
    ) {
      const authError = new Error(
        `Authentication failure communicating with Gemini API: ${errorMsg}`
      );
      (authError as any).code = 'AUTHENTICATION_REQUIRED';
      (authError as any).statusCode = errStatus === 401 ? 401 : 403;
      (authError as any).actionable_guidance =
        'Verify that your GEMINI_API_KEY is configured correctly in server secrets.';
      throw authError;
    }

    if (
      errStatus === 500 ||
      errStatus === 502 ||
      errStatus === 504 ||
      /timeout|timed out|aborted|fetch failed|econn|enotfound|network|502|500|504|deadline_exceeded|socket/i.test(
        errorMsg
      )
    ) {
      const netError = new Error(
        `Generation service could not be reached: ${errorMsg}`
      );
      (netError as any).code = 'GENERATION_SERVICE_UNAVAILABLE';
      (netError as any).statusCode = 503;
      (netError as any).actionable_guidance =
        'The generation service is temporarily unreachable. Please try again shortly or use Offline demo.';
      throw netError;
    }

    const fallbackErr = new Error(`Generation service unavailable (${modelName}): ${errorMsg}`);
    (fallbackErr as any).code = 'GENERATION_SERVICE_UNAVAILABLE';
    (fallbackErr as any).statusCode = 502;
    (fallbackErr as any).actionable_guidance =
      'The target generation model returned an unexpected error. Try again or inspect Offline demo.';
    throw fallbackErr;
  }

  const durationMs = Date.now() - startTime;
  const responseText = response?.text || '';

  const usage = response?.usageMetadata;
  const promptTokenCount = typeof usage?.promptTokenCount === 'number' ? usage.promptTokenCount : null;
  const candidateTokenCount = typeof usage?.candidatesTokenCount === 'number' ? usage.candidatesTokenCount : null;
  const totalTokenCount = typeof usage?.totalTokenCount === 'number' ? usage.totalTokenCount : null;

  const candidate = response?.candidates?.[0];
  let candidateMetadata: GenerateResult['candidate_metadata'] = null;
  let confidenceAvailable = false;
  let confidenceUnavailableReason: string | null = null;

  if (candidate) {
    const finishReason = candidate.finishReason;
    const avgLogprobs =
      typeof candidate.avgLogprobs === 'number' && Number.isFinite(candidate.avgLogprobs)
        ? candidate.avgLogprobs
        : undefined;
    const logprobsResult = candidate.logprobsResult;

    let chosenList: ChosenTokenMetadata[] | undefined = undefined;
    let topList: Array<{ candidates?: TopCandidateToken[] }> | undefined = undefined;

    if (logprobsResult?.chosenCandidates && Array.isArray(logprobsResult.chosenCandidates)) {
      chosenList = logprobsResult.chosenCandidates.map((c: any) => ({
        token: String(c.token || ''),
        tokenId: typeof c.tokenId === 'number' ? c.tokenId : undefined,
        logProbability: sanitizeLogProbability(c.logProbability),
      }));
    }

    if (logprobsResult?.topCandidates && Array.isArray(logprobsResult.topCandidates)) {
      topList = logprobsResult.topCandidates.map((tc: any) => ({
        candidates: Array.isArray(tc.candidates)
          ? tc.candidates.map((c: any) => ({
              token: String(c.token || ''),
              tokenId: typeof c.tokenId === 'number' ? c.tokenId : undefined,
              logProbability: sanitizeLogProbability(c.logProbability),
            }))
          : [],
      }));
    }

    candidateMetadata = {
      finish_reason: finishReason,
      avg_logprobs: avgLogprobs,
      logprobs_result: chosenList
        ? {
            chosen_candidates: chosenList,
            top_candidates: topList,
            log_probability_sum:
              typeof logprobsResult?.logProbabilitySum === 'number' &&
              Number.isFinite(logprobsResult.logProbabilitySum)
                ? logprobsResult.logProbabilitySum
                : undefined,
          }
        : undefined,
    };

    const validNumericCount = chosenList
      ? chosenList.filter((t) => typeof t.logProbability === 'number' && Number.isFinite(t.logProbability)).length
      : 0;

    if (chosenList && chosenList.length > 0 && validNumericCount > 0) {
      confidenceAvailable = true;
      if (validNumericCount < chosenList.length) {
        warnings.push(
          `${chosenList.length - validNumericCount} of ${chosenList.length} chosen candidate tokens had missing/invalid logProbability values (preserved as null).`
        );
      }
    } else if (chosenList && chosenList.length > 0 && validNumericCount === 0) {
      confidenceAvailable = false;
      confidenceUnavailableReason =
        'Provider returned token entries without valid finite logProbability values.';
    } else {
      confidenceAvailable = false;
      confidenceUnavailableReason = requestLogprobs
        ? 'Log-probabilities were requested, but the model response omitted token log-probability arrays.'
        : 'Log-probabilities were explicitly not requested.';
    }
  } else {
    confidenceAvailable = false;
    confidenceUnavailableReason = 'No candidate object was returned in the model response.';
  }

  if (!options?.client) {
    recordModelCapabilityObservation(modelName, {
      generationStatus: 'supported',
      verifiedInEnvironment: true,
      ...(requestLogprobs
        ? {
            supportsLogprobs: confidenceAvailable,
            logprobsStatus: confidenceAvailable ? 'supported' : 'unsupported',
          }
        : {}),
      probeNotes: confidenceAvailable
        ? 'Verified live single-pass generation with genuine token logprobs.'
        : 'Verified live single-pass generation (confidence logprobs unavailable or not requested).',
    });
  }

  if (durationMs > 25000) {
    warnings.push('Generation duration approached the server-side timeout limit.');
  }

  return {
    origin_type: 'genuine_llm_generation',
    provider_id: 'gemini',
    request_id: requestId,
    prompt_hash: promptHash,
    model_name: modelName,
    generation_timestamp: new Date().toISOString(),
    response_text: responseText,
    temperature_configuration: 0,
    prompt_token_count: promptTokenCount,
    candidate_token_count: candidateTokenCount,
    total_token_count: totalTokenCount,
    candidate_metadata: candidateMetadata,
    response_logprobs_requested: requestLogprobs,
    confidence_available: confidenceAvailable,
    confidence_unavailable_reason: confidenceUnavailableReason,
    generation_request_count: 1, // Strictly 1 single generation
    duration_ms: durationMs,
    warnings,
  };
}

/**
 * Provider-independent wrapper over Gemini single-pass generation.
 * Future providers with native token logprobs (e.g., OpenAI/vLLM/local) can implement
 * the same LLMGenerationProvider contract without altering signal or feature pipelines.
 */
export class GeminiGenerationProvider implements LLMGenerationProvider {
  readonly providerId = 'gemini';

  getModelCapabilities(modelName: string) {
    const snap = getEffectiveModelsSnapshot();
    const found = snap.generation_models.find((m) => m.id === modelName);
    return {
      supports_logprobs: found ? found.supportsLogprobs : null,
      verified_in_environment: found ? found.verifiedInEnvironment : false,
    };
  }

  async generateSinglePass(params: GenerateRequest): Promise<GenerateResult> {
    return executeSinglePassGeneration(params);
  }
}

export const defaultGenerationProvider: LLMGenerationProvider = new GeminiGenerationProvider();

/**
 * Runs minimal low-token capability probes against allowlisted models on explicit request.
 * Probes logprobs=true with maxOutputTokens=8, and if rejected by INVALID_ARGUMENT/logprob error,
 * probes logprobs=false to verify base generation availability.
 */
export async function probeAllowlistedModelCapabilities(options?: {
  modelIds?: string[];
  apiKey?: string;
  forceReprobeLogprobs?: boolean;
}): Promise<ReturnType<typeof getEffectiveModelsSnapshot>> {
  const apiKey = resolveServerGeminiApiKey(options?.apiKey);
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in server environment.');
  }

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: { timeout: 15000, headers: { 'User-Agent': 'aistudio-build' } },
  });

  const targetGenModels =
    options?.modelIds && options.modelIds.length > 0
      ? options.modelIds.filter((id) => ALLOWED_GENERATION_MODEL_IDS.has(id))
      : Array.from(ALLOWED_GENERATION_MODEL_IDS);

  const currentSnapshot = getEffectiveModelsSnapshot();

  for (const modelId of targetGenModels) {
    const existing = currentSnapshot.generation_models.find((m) => m.id === modelId);
    const knownLogprobsUnsupported =
      !options?.forceReprobeLogprobs &&
      existing?.logprobsStatus === 'unsupported' &&
      existing?.supportsLogprobs === false;

    const isGemini4 = /^gemini-4-/i.test(modelId);
    const baseCfg = isGemini4 ? { maxOutputTokens: 8 } : { temperature: 0, maxOutputTokens: 8 };

    let rejectedLogprobs = knownLogprobsUnsupported;

    if (!knownLogprobsUnsupported) {
      try {
        const res = await ai.models.generateContent({
          model: modelId,
          contents: 'Say OK.',
          config: { ...baseCfg, responseLogprobs: true, logprobs: 2 } as any,
        });
        const chosen = res.candidates?.[0]?.logprobsResult?.chosenCandidates;
        const hasFiniteLogprobs =
          Array.isArray(chosen) &&
          chosen.some((c: any) => typeof c.logProbability === 'number' && Number.isFinite(c.logProbability));

        recordModelCapabilityObservation(modelId, {
          generationStatus: 'supported',
          supportsLogprobs: hasFiniteLogprobs,
          logprobsStatus: hasFiniteLogprobs ? 'supported' : 'unsupported',
          verifiedInEnvironment: true,
          probeNotes: hasFiniteLogprobs
            ? `Live probe returned ${chosen!.length} chosen token logprobs.`
            : 'Live probe succeeded for generation, but response omitted chosen token logprobs.',
        });
        continue;
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        if (/logprob|invalid argument|unsupported parameter/i.test(msg)) {
          rejectedLogprobs = true;
        } else if (/429|resource_exhausted|quota/i.test(msg)) {
          recordModelCapabilityObservation(modelId, {
            generationStatus: 'quota_blocked',
            supportsLogprobs: existing?.supportsLogprobs ?? null,
            logprobsStatus: existing?.logprobsStatus ?? 'unverified',
            verifiedInEnvironment: false,
            probeNotes: 'Live probe blocked by quota/tier limit (429 RESOURCE_EXHAUSTED).',
          });
          continue;
        } else if (/404|not_found/i.test(msg)) {
          recordModelCapabilityObservation(modelId, {
            generationStatus: 'unavailable',
            supportsLogprobs: existing?.supportsLogprobs ?? null,
            logprobsStatus: existing?.logprobsStatus ?? 'unavailable',
            verifiedInEnvironment: false,
            probeNotes: 'Live probe returned 404 NOT_FOUND.',
          });
          continue;
        } else if (/503|high demand|unavailable|timeout|aborted/i.test(msg)) {
          recordModelCapabilityObservation(modelId, {
            generationStatus: 'unverified',
            verifiedInEnvironment: false,
            probeNotes: 'Live probe encountered transient 503 high demand or timeout.',
          });
          continue;
        }
      }
    }

    if (rejectedLogprobs) {
      try {
        await ai.models.generateContent({
          model: modelId,
          contents: 'Say OK.',
          config: baseCfg,
        });
        recordModelCapabilityObservation(modelId, {
          generationStatus: 'supported',
          supportsLogprobs: false,
          logprobsStatus: 'unsupported',
          verifiedInEnvironment: true,
          probeNotes: knownLogprobsUnsupported
            ? 'Live base generation verified (skipped known unsupported responseLogprobs probe).'
            : 'Live probe verified text generation; API explicitly rejected responseLogprobs (400 INVALID_ARGUMENT).',
        });
      } catch (err2: unknown) {
        const msg2 = err2 instanceof Error ? err2.message : String(err2);
        recordModelCapabilityObservation(modelId, {
          generationStatus: /429|quota/i.test(msg2)
            ? 'quota_blocked'
            : /404|not_found/i.test(msg2)
            ? 'unavailable'
            : 'unverified',
          supportsLogprobs: false,
          logprobsStatus: 'unsupported',
          verifiedInEnvironment: false,
          probeNotes: `Logprobs unsupported; base generation probe failed: ${msg2.slice(0, 120)}`,
        });
      }
    }
  }

  return getEffectiveModelsSnapshot();
}

export interface DiscoveredGeminiModel {
  id: string;
  display_name: string | null;
  supported_actions: string[];
  supports_generate_content: boolean;
  supports_embed_content: boolean;
  in_allowlist: boolean;
}

/**
 * Discovers models currently available to the configured Gemini API project
 * via the metadata-only models.list() endpoint (0 generation tokens consumed).
 */
export async function discoverAvailableGeminiModels(options?: {
  apiKey?: string;
}): Promise<DiscoveredGeminiModel[]> {
  const apiKey = resolveServerGeminiApiKey(options?.apiKey);
  if (!apiKey) {
    const err = new Error('GEMINI_API_KEY is not configured in server environment.');
    (err as any).code = 'AUTHENTICATION_REQUIRED';
    (err as any).statusCode = 401;
    throw err;
  }

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: { timeout: 15000, headers: { 'User-Agent': 'aistudio-build' } },
  });

  const pager = await ai.models.list({ config: { pageSize: 100 } });
  const results: DiscoveredGeminiModel[] = [];

  for await (const m of pager) {
    const rawName = typeof m.name === 'string' ? m.name : '';
    const id = rawName.replace(/^models\//, '').trim();
    if (!id) continue;
    const actions = Array.isArray(m.supportedActions)
      ? m.supportedActions.filter((a): a is string => typeof a === 'string')
      : [];
    results.push({
      id,
      display_name: typeof m.displayName === 'string' ? m.displayName : null,
      supported_actions: actions,
      supports_generate_content: actions.includes('generateContent'),
      supports_embed_content: actions.includes('embedContent'),
      in_allowlist: ALLOWED_GENERATION_MODEL_IDS.has(id),
    });
  }

  return results;
}

