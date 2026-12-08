/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Asynchronous Resumable Batch Feature Extraction Engine (Phase 6.1)
 * Executes controlled Gemini embedding extraction, deterministic structural & confidence alignment,
 * and cross-signal relational feature calculation across real benchmark datasets.
 *
 * SCIENTIFIC INTEGRITY INVARIANTS:
 * - Zero target LLM generation calls during batch extraction (llm_generation_calls === 0).
 * - Strict SCT vs ST separation: missing confidence NEVER silently falls back from SCT to ST.
 * - Demo/synthetic datasets excluded by default unless allow_demo_dataset: true.
 * - Crash-safe atomic checkpoints with Pause, Resume, Cancel, Retry-Failed, and 429/503 backoff.
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  DEFAULT_RELATIONAL_LAMBDA,
  extractSampleFeatures,
  FeatureConfigurationId,
  FeatureExtractionOutput,
} from '../features.ts';
import { ALLOWED_EMBEDDING_MODEL_IDS, DEFAULT_EMBEDDING_MODEL } from '../models.config.ts';
import { segmentResponse } from '../segmenter.ts';
import { extractConfidenceDynamics } from '../signals/confidence.ts';
import { extractStructuralDynamics } from '../signals/structural.ts';
import { UnitSignals } from '../types.ts';
import { buildSplitAssignmentMap, getDataset } from '../dataset/manager.ts';
import { CanonicalSampleRecord, DatasetManifest, GroupedSplitPlan } from '../dataset/types.ts';
import { hasGenuineConfidenceMetadata, selectDeterministicPilotSubset } from '../dataset/validator.ts';
import {
  computeTextSha256,
  DEFAULT_EMBEDDING_CACHE_DIR,
  extractSemanticDynamicsWithCache,
  readCachedEmbedding,
  sanitizePathSegment,
} from './embeddingCache.ts';
import {
  buildPersistedFeatureRecord,
  computeTrainingReadinessReport,
  DEFAULT_FEATURES_DIR,
  inspectJobFeatureDirectory,
  loadJobFeatureRecords,
  PersistedFeatureRecord,
  savePersistedFeatureRecord,
  TrainingReadinessReport,
} from './featureStore.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DEFAULT_JOBS_DIR = path.resolve(__dirname, '../../../data/research/jobs');

export type BatchJobStatus =
  | 'QUEUED'
  | 'RUNNING'
  | 'PAUSED'
  | 'PAUSED_RATE_LIMIT'
  | 'BLOCKED_API_KEY'
  | 'RECOVERY_REQUIRED'
  | 'COMPLETED'
  | 'COMPLETED_WITH_ERRORS'
  | 'FAILED'
  | 'CANCELLED';

export type SampleProcessingStatus =
  | 'PENDING'
  | 'RUNNING'
  | 'COMPLETED'
  | 'INELIGIBLE'
  | 'FAILED'
  | 'SKIPPED'
  | 'RECOVERY_REQUIRED';

export interface JobSampleState {
  sample_id: string;
  group_id: string;
  split_assignment: 'train' | 'validation' | 'test' | 'unassigned';
  status: SampleProcessingStatus;
  attempts: number;
  last_error?: string | null;
  exclusion_reason?: string | null;
  embedding_api_calls: number;
  cache_hits: number;
  cache_misses: number;
  updated_at: string;
}

export interface BatchJobRecord {
  job_id: string;
  job_signature: string;
  dataset_id: string;
  dataset_name: string;
  split_id: string | null;
  split_fingerprint: string | null;
  feature_config_id: FeatureConfigurationId;
  embedding_model: string;
  relational_lambda: number;
  is_demo_dataset: boolean;
  allow_demo_dataset: boolean;
  pilot_limit: number | null;
  pilot_seed: number;
  concurrency: number;
  request_delay_ms: number;
  max_retries: number;
  max_retry_wait_ms?: number;
  status: BatchJobStatus;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
  error_summary: string | null;
  audit_notes: string[];
  metrics: {
    total_target_samples: number;
    processed_samples: number;
    completed_samples: number;
    eligible_samples: number;
    ineligible_samples: number;
    recovery_required_samples?: number;
    corrupt_artifact_samples?: number;
    artifact_validated_samples?: number;
    recovered_from_cache_samples?: number;
    failed_samples: number;
    skipped_samples: number;
    pending_samples: number;
    progress_percent?: number;
    retry_attempts_total?: number;
    reconciled_outcome_sum?: number;
    rate_limit_pauses?: number;
    last_retry_after_ms?: number | null;
    estimated_embedding_calls: number;
    estimated_units: number;
    embedding_api_calls: number;
    cache_hits: number;
    cache_misses: number;
    units_embedded: number;
    retries_executed: number;
    llm_generation_calls: 0;
  };
}

export interface CreateBatchJobParams {
  dataset_id: string;
  feature_config_id?: FeatureConfigurationId;
  embedding_model?: string;
  lambda?: number;
  pilot_limit?: number | null;
  pilot_seed?: number;
  include_unlabeled?: boolean;
  allow_demo_dataset?: boolean;
  force_reprocess?: boolean;
  concurrency?: number;
  request_delay_ms?: number;
  max_retries?: number;
  max_retry_wait_ms?: number;
  // Injectable dependencies for isolated offline tests
  jobsDir?: string;
  featuresDir?: string;
  cacheDir?: string;
  embedTextsFn?: (texts: string[], model: string) => Promise<number[][]>;
  mockRecordsOverride?: {
    manifest: DatasetManifest;
    records: CanonicalSampleRecord[];
    splitPlan?: GroupedSplitPlan | null;
  };
}

interface ActiveJobRuntime {
  pauseRequested: boolean;
  cancelRequested: boolean;
  promise: Promise<void>;
}

const inMemoryJobs = new Map<string, BatchJobRecord>();
const inMemorySampleStates = new Map<string, JobSampleState[]>();
const activeJobRuntimes = new Map<string, ActiveJobRuntime>();

function writeFileAtomic(targetPath: string, content: string): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmpPath, content, 'utf8');
  fs.renameSync(tmpPath, targetPath);
}

function resolveJobDir(jobId: string, jobsDir: string = DEFAULT_JOBS_DIR): string {
  const base = path.resolve(jobsDir);
  const target = path.resolve(base, sanitizePathSegment(jobId));
  if (!target.startsWith(base + path.sep)) {
    throw new Error('Path traversal rejected in job directory resolution.');
  }
  return target;
}

function persistJobState(
  job: BatchJobRecord,
  sampleStates: JobSampleState[],
  jobsDir: string = DEFAULT_JOBS_DIR
): void {
  const jobDir = resolveJobDir(job.job_id, jobsDir);
  writeFileAtomic(path.join(jobDir, 'job.json'), JSON.stringify(job, null, 2));
  writeFileAtomic(path.join(jobDir, 'sample_states.json'), JSON.stringify(sampleStates, null, 2));
}

export function parseRetryAfterMs(err: any): number | null {
  if (!err) return null;
  if (typeof err.retryAfterMs === 'number' && Number.isFinite(err.retryAfterMs) && err.retryAfterMs >= 0) {
    return Math.ceil(err.retryAfterMs);
  }

  const headerRetryAfter =
    typeof err?.response?.headers?.get === 'function'
      ? err.response.headers.get('retry-after')
      : err?.headers?.['retry-after'] ?? err?.response?.headers?.['retry-after'];
  if (headerRetryAfter !== undefined && headerRetryAfter !== null) {
    const num = Number(headerRetryAfter);
    if (Number.isFinite(num) && num >= 0) {
      return Math.ceil(num * 1000);
    }
  }

  const rawText = String(err?.message || '') + ' ' + (() => {
    try {
      return JSON.stringify(err?.details || err?.errorDetails || '');
    } catch {
      return '';
    }
  })();

  const retryDelayMsMatch = rawText.match(/retryDelay["']?\s*:\s*["'](\d+(?:\.\d+)?)ms["']/i);
  if (retryDelayMsMatch) {
    return Math.ceil(Number(retryDelayMsMatch[1]));
  }

  const retryDelaySecMatch = rawText.match(/retryDelay["']?\s*:\s*["'](\d+(?:\.\d+)?)s["']/i);
  if (retryDelaySecMatch) {
    return Math.ceil(Number(retryDelaySecMatch[1]) * 1000);
  }

  const pleaseRetryMatch = rawText.match(/(?:please\s+)?retry\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds?)\b/i);
  if (pleaseRetryMatch) {
    const val = Number(pleaseRetryMatch[1]);
    const unit = pleaseRetryMatch[2].toLowerCase();
    if (Number.isFinite(val) && val >= 0) {
      return unit === 'ms' ? Math.ceil(val) : Math.ceil(val * 1000);
    }
  }

  return null;
}

export interface ClassifiedExtractionError {
  kind: 'api_key_blocked' | 'rate_limit' | 'transient' | 'fatal';
  retryAfterMs: number | null;
  permanent: boolean;
}

export function classifyExtractionError(err: any): ClassifiedExtractionError {
  const status = err?.status || err?.statusCode;
  const code = String(err?.code || '').toUpperCase();
  const msg = String(err?.message || '');
  const lower = msg.toLowerCase();

  if (
    code === 'MISSING_API_KEY' ||
    status === 401 ||
    status === 403 ||
    lower.includes('missing_api_key') ||
    lower.includes('api_key_invalid') ||
    lower.includes('api key not valid') ||
    lower.includes('invalid api key') ||
    lower.includes('permission_denied') ||
    lower.includes('unauthenticated') ||
    lower.includes('gemini_api_key is missing')
  ) {
    return { kind: 'api_key_blocked', retryAfterMs: null, permanent: true };
  }

  const retryAfterMs = parseRetryAfterMs(err);
  if (
    status === 429 ||
    code === 'RESOURCE_EXHAUSTED' ||
    lower.includes('429') ||
    lower.includes('resource_exhausted') ||
    lower.includes('rate limit') ||
    lower.includes('too many requests') ||
    lower.includes('exceeded your current quota') ||
    lower.includes('quota') ||
    lower.includes('retrydelay')
  ) {
    const isPerMinute =
      /per\s*minute/i.test(msg) ||
      /requestsperminute/i.test(msg) ||
      /embed_content_free_tier_requests/i.test(msg);
    const permanent =
      /limit:\s*0\b/i.test(msg) ||
      /quotavalue["']?\s*:\s*["']0["']/i.test(msg) ||
      (!isPerMinute &&
        (/daily\s+.*limit/i.test(msg) ||
          /requestsperday/i.test(msg) ||
          (/check your plan and billing/i.test(msg) && retryAfterMs === null)));
    return { kind: 'rate_limit', retryAfterMs, permanent };
  }

  if (
    status === 503 ||
    status === 502 ||
    status === 504 ||
    lower.includes('503') ||
    lower.includes('unavailable') ||
    lower.includes('timeout') ||
    lower.includes('econnreset') ||
    lower.includes('etimedout') ||
    lower.includes('transient')
  ) {
    return { kind: 'transient', retryAfterMs, permanent: false };
  }

  return { kind: 'fatal', retryAfterMs: null, permanent: false };
}

function isRetryableError(err: any): boolean {
  const c = classifyExtractionError(err);
  return c.kind === 'rate_limit' || c.kind === 'transient';
}

const STATUS_RANK: Record<SampleProcessingStatus, number> = {
  PENDING: 0,
  RUNNING: 1,
  RECOVERY_REQUIRED: 2,
  FAILED: 3,
  SKIPPED: 4,
  INELIGIBLE: 5,
  COMPLETED: 6,
};

function deduplicateSampleStates(states: JobSampleState[]): JobSampleState[] {
  const byId = new Map<string, JobSampleState>();
  for (const st of states) {
    if (!st?.sample_id) continue;
    const prev = byId.get(st.sample_id);
    if (!prev) {
      byId.set(st.sample_id, st);
      continue;
    }
    const prevRank = STATUS_RANK[prev.status] ?? 0;
    const currRank = STATUS_RANK[st.status] ?? 0;
    const winner = currRank >= prevRank ? st : prev;
    const merged: JobSampleState = {
      ...winner,
      attempts: Math.max(prev.attempts || 0, st.attempts || 0),
      embedding_api_calls: Math.max(prev.embedding_api_calls || 0, st.embedding_api_calls || 0),
      cache_hits: Math.max(prev.cache_hits || 0, st.cache_hits || 0),
      cache_misses: Math.max(prev.cache_misses || 0, st.cache_misses || 0),
    };
    byId.set(st.sample_id, merged);
  }
  return Array.from(byId.values());
}

export function recomputeJobMetrics(
  job: BatchJobRecord,
  states: JobSampleState[],
  recordsBySampleId: Map<string, PersistedFeatureRecord>,
  options?: {
    corruptSampleIds?: Set<string>;
    corruptCount?: number;
  }
): void {
  const deduped = deduplicateSampleStates(states);
  if (deduped.length !== states.length) {
    states.splice(0, states.length, ...deduped);
  }

  let completed = 0;
  let ineligible = 0;
  let recoveryRequired = 0;
  let failed = 0;
  let skipped = 0;
  let pending = 0;
  let eligible = 0;
  let retryAttemptsFromStates = 0;

  for (const st of states) {
    if (typeof st.attempts === 'number' && st.attempts > 1) {
      retryAttemptsFromStates += st.attempts - 1;
    }

    if (st.status === 'COMPLETED' || st.status === 'INELIGIBLE' || st.status === 'RECOVERY_REQUIRED') {
      const feat = recordsBySampleId.get(st.sample_id);
      if (!feat) {
        st.status = 'RECOVERY_REQUIRED';
        const isCorrupt = options?.corruptSampleIds?.has(st.sample_id);
        st.exclusion_reason = isCorrupt
          ? 'FEATURE_ARTIFACT_CORRUPT'
          : 'FEATURE_ARTIFACT_MISSING';
        recoveryRequired++;
      } else if (!feat.eligibility.active_config_eligible) {
        // Keep COMPLETED and INELIGIBLE strictly mutually exclusive so processed_samples never double-counts
        st.status = 'INELIGIBLE';
        st.exclusion_reason = feat.eligibility.exclusion_reason || st.exclusion_reason;
        ineligible++;
      } else {
        st.status = 'COMPLETED';
        st.exclusion_reason = null;
        completed++;
        eligible++;
      }
    } else if (st.status === 'FAILED') {
      failed++;
    } else if (st.status === 'SKIPPED') {
      skipped++;
    } else {
      pending++;
    }
  }

  const totalUnique = states.length;
  const processed = completed + ineligible + failed + skipped;
  const clampedProcessed = Math.min(totalUnique, Math.max(0, processed));
  const rawPct = totalUnique > 0 ? (clampedProcessed / totalUnique) * 100 : 0;

  job.metrics.total_target_samples = totalUnique;
  job.metrics.completed_samples = completed;
  job.metrics.eligible_samples = eligible;
  job.metrics.ineligible_samples = ineligible;
  job.metrics.recovery_required_samples = recoveryRequired;
  job.metrics.corrupt_artifact_samples =
    options?.corruptCount ?? (job.metrics.corrupt_artifact_samples ?? 0);
  job.metrics.artifact_validated_samples = eligible + ineligible;
  job.metrics.recovered_from_cache_samples = job.metrics.recovered_from_cache_samples ?? 0;
  job.metrics.failed_samples = failed;
  job.metrics.skipped_samples = skipped;
  job.metrics.pending_samples = pending;
  job.metrics.processed_samples = clampedProcessed;
  job.metrics.progress_percent = Math.min(100, Math.max(0, Math.round(rawPct * 10) / 10));
  job.metrics.retry_attempts_total = Math.max(job.metrics.retries_executed || 0, retryAttemptsFromStates);
  job.metrics.reconciled_outcome_sum =
    eligible + ineligible + recoveryRequired + failed + skipped + pending;
}

export function deriveTerminalJobStatus(
  job: BatchJobRecord,
  options?: {
    cancelRequested?: boolean;
    pauseRequested?: boolean;
    rateLimitPauseReason?: string | null;
    blockedApiKeyReason?: string | null;
  }
): BatchJobStatus {
  if (options?.cancelRequested) return 'CANCELLED';
  if (options?.blockedApiKeyReason) return 'BLOCKED_API_KEY';
  if (options?.rateLimitPauseReason) return 'PAUSED_RATE_LIMIT';
  if (options?.pauseRequested) return 'PAUSED';
  if ((job.metrics.recovery_required_samples ?? 0) > 0) return 'RECOVERY_REQUIRED';
  if (job.metrics.pending_samples > 0) return 'PAUSED';
  if (
    job.metrics.failed_samples > 0 &&
    job.metrics.completed_samples === 0 &&
    job.metrics.ineligible_samples === 0
  ) {
    return 'FAILED';
  }
  if (job.metrics.failed_samples > 0) {
    return 'COMPLETED_WITH_ERRORS';
  }
  return 'COMPLETED';
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Processes one canonical sample strictly preserving SCT vs ST separation
 * and caching embeddings atomically on disk.
 */
async function processSingleSample(params: {
  job: BatchJobRecord;
  record: CanonicalSampleRecord;
  manifest: DatasetManifest;
  splitAssignment: 'train' | 'validation' | 'test' | 'unassigned';
  cacheDir: string;
  featuresDir: string;
  embedTextsFn?: (texts: string[], model: string) => Promise<number[][]>;
}): Promise<{
  persisted: PersistedFeatureRecord;
  apiCalls: number;
  cacheHits: number;
  cacheMisses: number;
  unitsEmbedded: number;
}> {
  const { job, record, manifest, splitAssignment, cacheDir, featuresDir, embedTextsFn } = params;
  const sentenceUnits = segmentResponse(record.response_text);

  // Strict SCT integrity check: NEVER silently fall back from SCT to ST
  if (job.feature_config_id === 'sct' && !hasGenuineConfidenceMetadata(record)) {
    const reason =
      'Sample lacks genuine token log-probability metadata required for SCT configuration (never silently converted to ST).';
    const emptyUnits: UnitSignals[] = sentenceUnits.map((su) => ({
      unit_index: su.unit_index,
      text: su.text,
      char_start: su.char_start,
      char_end: su.char_end,
      semantic: null,
      confidence: {
        confidence_score: null,
        mean_logprob: null,
        min_logprob: null,
        low_confidence_token_ratio: null,
        aligned_token_count: 0,
        unaligned_token_count: 0,
        alignment_coverage: 0,
        alignment_method: 'none',
        confidence_available: false,
        unavailable_reason: reason,
      },
      structural: null,
    }));

    const featuresOut: FeatureExtractionOutput = {
      sample_id: record.sample_id,
      schema_version: '1.3.0',
      config_id: 'sct',
      config_description: 'Full Three-Signal Configuration (SCT Requested — Missing Token Confidence)',
      relational_lambda: job.relational_lambda,
      unit_count: sentenceUnits.length,
      confidence_available: false,
      confidence_unavailable_reason: reason,
      normalization_status: {
        semantic: {
          signal_name: 'semantic',
          status: 'MISSING_SOURCE',
          status_reason: 'Skipped embedding API calls because SCT requires genuine token confidence.',
          valid_source_count: 0,
          median: null,
          mad: null,
        },
        confidence: {
          signal_name: 'confidence',
          status: 'MISSING_SOURCE',
          status_reason: reason,
          valid_source_count: 0,
          median: null,
          mad: null,
        },
        structural: {
          signal_name: 'structural',
          status: 'MISSING_SOURCE',
          status_reason: 'Skipped structural normalization because SCT requires genuine token confidence.',
          valid_source_count: 0,
          median: null,
          mad: null,
        },
      },
      B: {
        B_semantic_mean: null, B_semantic_std: null, B_semantic_q90: null, B_semantic_min: null, B_semantic_max: null,
        valid_semantic_transitions: 0,
        B_confidence_mean: null, B_confidence_std: null, B_confidence_q90: null, B_confidence_min: null, B_confidence_max: null,
        B_confidence_low_unit_rate: null,
        valid_confidence_units: 0,
        B_structural_mean: null, B_structural_std: null, B_structural_q90: null, B_structural_min: null, B_structural_max: null,
        valid_structural_units: 0,
      },
      R: {
        R_mismatch_mean: null, R_mismatch_median: null, R_mismatch_q90: null, R_mismatch_max: null,
        valid_mismatch_units: 0,
        total_evaluable_units: sentenceUnits.length,
        mismatch_status: 'CONFIG_UNAVAILABLE',
        mismatch_status_reason: reason,
        R_directional_conflict_mean: null, R_directional_conflict_q90: null, R_directional_conflict_rate: null,
        valid_conflict_transitions: 0,
        total_evaluable_transitions: Math.max(0, sentenceUnits.length - 1),
        conflict_status: 'CONFIG_UNAVAILABLE',
        conflict_status_reason: reason,
        lambda: job.relational_lambda,
        R_composite_mean: null, R_composite_median: null, R_composite_q90: null, R_composite_max: null,
        valid_composite_units: 0,
        composite_status: 'INSUFFICIENT_VALID_COMPOSITES',
        composite_status_reason: reason,
        R_high_conflict_rate: null,
        valid_high_conflict_units: 0,
        high_conflict_status: 'CONFIDENCE_UNAVAILABLE',
        high_conflict_status_reason: reason,
        relational_available: false,
        relational_status_reason: reason,
      },
      unit_dynamics: [],
      warnings: [reason],
    };

    const persisted = buildPersistedFeatureRecord({
      job_id: job.job_id,
      record,
      manifest,
      split_assignment: splitAssignment,
      config_id: 'sct',
      embedding_model: job.embedding_model,
      units: emptyUnits,
      features: featuresOut,
    });
    savePersistedFeatureRecord(persisted, featuresDir);
    return { persisted, apiCalls: 0, cacheHits: 0, cacheMisses: 0, unitsEmbedded: 0 };
  }

  // Structural & Confidence signals are local CPU deterministic computations
  const structuralValues = extractStructuralDynamics(sentenceUnits);
  const confRes =
    job.feature_config_id === 'sct'
      ? extractConfidenceDynamics(sentenceUnits, record.token_logprobs_metadata, {
          responseText: record.response_text,
        })
      : {
          values: sentenceUnits.map(() => ({
            confidence_score: null,
            mean_logprob: null,
            min_logprob: null,
            low_confidence_token_ratio: null,
            aligned_token_count: 0,
            unaligned_token_count: 0,
            alignment_coverage: 0,
            alignment_method: 'none' as const,
            confidence_available: false,
            unavailable_reason: 'Confidence-free ST experiment configuration requested.',
          })),
        };

  // Avoid embedding API calls if <= 1 unit (no semantic transition S_1 exists anyway)
  let semanticValues: (UnitSignals['semantic'])[] = [];
  let apiCalls = 0;
  let cacheHits = 0;
  let cacheMisses = 0;
  let unitsEmbedded = 0;

  if (sentenceUnits.length < 2) {
    semanticValues = sentenceUnits.map(() => null);
  } else {
    const semOut = await extractSemanticDynamicsWithCache(sentenceUnits, {
      model: job.embedding_model,
      cacheDir,
      embedTextsFn,
    });
    semanticValues = semOut.values;
    apiCalls = semOut.embedding_api_calls;
    cacheHits = semOut.cache_hits;
    cacheMisses = semOut.cache_misses;
    unitsEmbedded = semOut.units_embedded;
  }

  const combinedUnits: UnitSignals[] = sentenceUnits.map((su, idx) => ({
    unit_index: su.unit_index,
    text: su.text,
    char_start: su.char_start,
    char_end: su.char_end,
    semantic: semanticValues[idx] || null,
    confidence: confRes.values[idx] || null,
    structural: structuralValues[idx] || null,
  }));

  const featuresOut = extractSampleFeatures(record.sample_id, combinedUnits, {
    preferred_config: job.feature_config_id,
    lambda: job.relational_lambda,
  });

  const persisted = buildPersistedFeatureRecord({
    job_id: job.job_id,
    record,
    manifest,
    split_assignment: splitAssignment,
    config_id: job.feature_config_id,
    embedding_model: job.embedding_model,
    units: combinedUnits,
    features: featuresOut,
  });
  savePersistedFeatureRecord(persisted, featuresDir);

  return { persisted, apiCalls, cacheHits, cacheMisses, unitsEmbedded };
}

/**
 * Executes pending/target sample states inside a background job loop with bounded concurrency,
 * retries with exponential backoff, and atomic disk checkpoints.
 */
function runJobLoop(params: {
  job: BatchJobRecord;
  states: JobSampleState[];
  recordsById: Map<string, CanonicalSampleRecord>;
  manifest: DatasetManifest;
  jobsDir: string;
  featuresDir: string;
  cacheDir: string;
  embedTextsFn?: (texts: string[], model: string) => Promise<number[][]>;
}): void {
  const { job, states, recordsById, manifest, jobsDir, featuresDir, cacheDir, embedTextsFn } = params;
  const runtime: ActiveJobRuntime = {
    pauseRequested: false,
    cancelRequested: false,
    promise: Promise.resolve(),
  };

  const persistedById = new Map<string, PersistedFeatureRecord>();
  for (const existing of loadJobFeatureRecords(job.job_id, featuresDir)) {
    persistedById.set(existing.sample_id, existing);
  }

  const effectiveMaxRetryWaitMs =
    typeof job.max_retry_wait_ms === 'number' && Number.isFinite(job.max_retry_wait_ms) && job.max_retry_wait_ms >= 0
      ? job.max_retry_wait_ms
      : 70_000;

  let rateLimitPauseReason: string | null = null;
  let blockedApiKeyReason: string | null = null;
  let consecutiveRateLimits = 0;

  const sleepAbortable = async (ms: number): Promise<void> => {
    const deadline = Date.now() + ms;
    while (Date.now() < deadline) {
      if (runtime.cancelRequested || runtime.pauseRequested || rateLimitPauseReason || blockedApiKeyReason) {
        return;
      }
      await sleep(Math.min(100, Math.max(1, deadline - Date.now())));
    }
  };

  const execute = async () => {
    job.status = 'RUNNING';
    job.error_summary = null;
    if (!job.started_at) job.started_at = new Date().toISOString();
    job.updated_at = new Date().toISOString();
    recomputeJobMetrics(job, states, persistedById);
    persistJobState(job, states, jobsDir);

    const pendingQueue = states.filter((s) => s.status === 'PENDING');
    let cursor = 0;

    const worker = async () => {
      while (true) {
        if (runtime.cancelRequested || runtime.pauseRequested || rateLimitPauseReason || blockedApiKeyReason) return;
        const idx = cursor++;
        if (idx >= pendingQueue.length) return;

        const st = pendingQueue[idx];
        const rec = recordsById.get(st.sample_id);
        if (!rec) {
          st.status = 'FAILED';
          st.last_error = `Canonical sample "${st.sample_id}" not found in dataset.`;
          st.updated_at = new Date().toISOString();
          recomputeJobMetrics(job, states, persistedById);
          persistJobState(job, states, jobsDir);
          continue;
        }

        if (rec.hallucinated === null && !job.audit_notes.includes('INCLUDE_UNLABELED')) {
          st.status = 'INELIGIBLE';
          st.exclusion_reason = 'MISSING_OR_AMBIGUOUS_LABEL';
          st.updated_at = new Date().toISOString();
          recomputeJobMetrics(job, states, persistedById);
          persistJobState(job, states, jobsDir);
          continue;
        }

        st.status = 'RUNNING';
        st.updated_at = new Date().toISOString();
        persistJobState(job, states, jobsDir);

        let success = false;
        let preserveAsPending = false;
        let lastErrMsg = '';
        let attempt = 0;

        while (attempt <= job.max_retries && !runtime.cancelRequested && !runtime.pauseRequested) {
          attempt++;
          st.attempts++;
          try {
            const out = await processSingleSample({
              job,
              record: rec,
              manifest,
              splitAssignment: st.split_assignment,
              cacheDir,
              featuresDir,
              embedTextsFn,
            });

            persistedById.set(rec.sample_id, out.persisted);
            st.embedding_api_calls += out.apiCalls;
            st.cache_hits += out.cacheHits;
            st.cache_misses += out.cacheMisses;
            st.exclusion_reason = out.persisted.eligibility.exclusion_reason;
            st.last_error = null;
            st.status = out.persisted.eligibility.active_config_eligible ? 'COMPLETED' : 'INELIGIBLE';
            st.updated_at = new Date().toISOString();

            job.metrics.embedding_api_calls += out.apiCalls;
            job.metrics.cache_hits += out.cacheHits;
            job.metrics.cache_misses += out.cacheMisses;
            job.metrics.units_embedded += out.unitsEmbedded;
            consecutiveRateLimits = 0;
            success = true;
            break;
          } catch (err: any) {
            lastErrMsg = err?.message || 'Sample extraction error.';
            const classified = classifyExtractionError(err);

            if (classified.kind === 'api_key_blocked') {
              blockedApiKeyReason = lastErrMsg;
              preserveAsPending = true;
              break;
            }

            if (classified.kind === 'rate_limit') {
              consecutiveRateLimits++;
              if (classified.retryAfterMs !== null) {
                job.metrics.last_retry_after_ms = classified.retryAfterMs;
              }
              const retryExceedsWait =
                classified.retryAfterMs !== null && classified.retryAfterMs > effectiveMaxRetryWaitMs;

              if (
                classified.permanent ||
                retryExceedsWait ||
                attempt > job.max_retries ||
                consecutiveRateLimits >= 3
              ) {
                job.metrics.rate_limit_pauses = (job.metrics.rate_limit_pauses ?? 0) + 1;
                const retryNote =
                  classified.retryAfterMs !== null
                    ? ` (retry-after ${Math.ceil(classified.retryAfterMs / 1000)}s)`
                    : '';
                rateLimitPauseReason = classified.permanent
                  ? `Quota exhausted (permanent/daily limit)${retryNote}: ${lastErrMsg}`
                  : `Gemini embedding rate limit paused safely${retryNote}; resume with concurrency=1 and higher delay.`;
                preserveAsPending = true;
                break;
              }

              job.metrics.retries_executed++;
              const expBackoffMs =
                Math.min(8000, 250 * Math.pow(2, attempt - 1)) + Math.floor(Math.random() * 120);
              const boundedWaitMs = Math.min(
                effectiveMaxRetryWaitMs,
                Math.max(classified.retryAfterMs ?? 0, expBackoffMs)
              );
              await sleepAbortable(boundedWaitMs);
              continue;
            }

            if (attempt <= job.max_retries && classified.kind === 'transient' && !runtime.cancelRequested) {
              job.metrics.retries_executed++;
              const backoffMs =
                Math.min(8000, 250 * Math.pow(2, attempt - 1)) + Math.floor(Math.random() * 120);
              await sleepAbortable(backoffMs);
            } else {
              break;
            }
          }
        }

        if (!success) {
          if (preserveAsPending || runtime.pauseRequested) {
            st.status = 'PENDING';
          } else {
            st.status = runtime.cancelRequested ? 'SKIPPED' : 'FAILED';
          }
          st.last_error = lastErrMsg || 'Extraction halted before completion.';
          st.updated_at = new Date().toISOString();
        }

        recomputeJobMetrics(job, states, persistedById);
        job.updated_at = new Date().toISOString();
        persistJobState(job, states, jobsDir);

        if (rateLimitPauseReason || blockedApiKeyReason) {
          return;
        }

        if (job.request_delay_ms > 0 && !runtime.cancelRequested && !runtime.pauseRequested) {
          await sleepAbortable(job.request_delay_ms);
        }
      }
    };

    try {
      const workers = Array.from({ length: Math.min(job.concurrency, Math.max(pendingQueue.length, 1)) }, () =>
        worker()
      );
      await Promise.all(workers);

      recomputeJobMetrics(job, states, persistedById);
      job.updated_at = new Date().toISOString();

      const derived = deriveTerminalJobStatus(job, {
        cancelRequested: runtime.cancelRequested,
        pauseRequested: runtime.pauseRequested,
        rateLimitPauseReason,
        blockedApiKeyReason,
      });
      job.status = derived;

      if (derived === 'BLOCKED_API_KEY') {
        job.finished_at = null;
        job.error_summary = blockedApiKeyReason || 'Missing or rejected Gemini API key.';
        job.audit_notes.push(`Blocked on API key at ${new Date().toISOString()}: ${job.error_summary}`);
      } else if (derived === 'PAUSED_RATE_LIMIT') {
        job.finished_at = null;
        job.error_summary = rateLimitPauseReason || 'Paused due to Gemini embedding 429 rate limit.';
        job.audit_notes.push(`Paused on rate limit at ${new Date().toISOString()}: ${job.error_summary}`);
      } else if (derived === 'CANCELLED' || derived === 'COMPLETED') {
        job.finished_at = new Date().toISOString();
        if (derived === 'COMPLETED') job.error_summary = null;
      } else if (derived === 'FAILED') {
        job.error_summary = `All ${job.metrics.failed_samples} target sample(s) failed during extraction.`;
        job.finished_at = new Date().toISOString();
      } else if (derived === 'COMPLETED_WITH_ERRORS') {
        job.error_summary = `${job.metrics.failed_samples} sample(s) failed; retry failed samples to recover.`;
        job.finished_at = new Date().toISOString();
      }

      persistJobState(job, states, jobsDir);
    } catch (fatalErr: any) {
      job.status = 'FAILED';
      job.error_summary = fatalErr?.message || 'Fatal job runner error.';
      job.finished_at = new Date().toISOString();
      job.updated_at = new Date().toISOString();
      persistJobState(job, states, jobsDir);
    } finally {
      activeJobRuntimes.delete(job.job_id);
    }
  };

  runtime.promise = execute();
  activeJobRuntimes.set(job.job_id, runtime);
}

/**
 * Starts a new asynchronous feature extraction job (or returns duplicate job if active/completed).
 */
export async function startBatchExtractionJob(params: CreateBatchJobParams): Promise<{
  job: BatchJobRecord;
  reused_existing_job: boolean;
}> {
  const jobsDir = params.jobsDir || DEFAULT_JOBS_DIR;
  const featuresDir = params.featuresDir || DEFAULT_FEATURES_DIR;
  const cacheDir = params.cacheDir || DEFAULT_EMBEDDING_CACHE_DIR;

  const dsEntry = params.mockRecordsOverride || getDataset(params.dataset_id);
  if (!dsEntry) {
    const err = new Error(`Dataset "${params.dataset_id}" not found.`);
    (err as any).statusCode = 404;
    (err as any).code = 'DATASET_NOT_FOUND';
    throw err;
  }

  const { manifest, records, splitPlan } = dsEntry;
  const isDemo = Boolean(manifest.is_demo_synthetic || manifest.origin_type === 'demo_seed_dataset');
  if (isDemo && !params.allow_demo_dataset) {
    const err = new Error(
      `Dataset "${manifest.name}" is marked DEMO / SYNTHETIC (${manifest.origin_type}). Scientific batch extraction excludes demo seed datasets by default unless "allow_demo_dataset: true" is explicitly confirmed.`
    );
    (err as any).statusCode = 400;
    (err as any).code = 'DEMO_DATASET_EXCLUDED_BY_DEFAULT';
    throw err;
  }

  const configId: FeatureConfigurationId = params.feature_config_id === 'sct' ? 'sct' : 'st';
  const embeddingModel = (params.embedding_model || DEFAULT_EMBEDDING_MODEL).trim();
  if (!params.embedTextsFn && !ALLOWED_EMBEDDING_MODEL_IDS.has(embeddingModel)) {
    const err = new Error(
      `Embedding model "${embeddingModel}" is not in the server-side allowlist (${Array.from(ALLOWED_EMBEDDING_MODEL_IDS).join(', ')}).`
    );
    (err as any).statusCode = 400;
    (err as any).code = 'UNSUPPORTED_EMBEDDING_MODEL';
    throw err;
  }

  const lambda =
    typeof params.lambda === 'number' && Number.isFinite(params.lambda) && params.lambda >= 0
      ? params.lambda
      : DEFAULT_RELATIONAL_LAMBDA;

  const pilotSeed = typeof params.pilot_seed === 'number' ? params.pilot_seed : 42;
  const pilotLimit =
    typeof params.pilot_limit === 'number' && Number.isFinite(params.pilot_limit) && params.pilot_limit > 0
      ? Math.floor(params.pilot_limit)
      : null;

  const targetRecords = pilotLimit
    ? selectDeterministicPilotSubset(records, {
        dataset_id: manifest.dataset_id,
        limit: pilotLimit,
        seed: pilotSeed,
        include_unlabeled: Boolean(params.include_unlabeled),
      }).selectedRecords
    : params.include_unlabeled
    ? records
    : records.filter((r) => r.hallucinated === 0 || r.hallucinated === 1);

  if (targetRecords.length === 0) {
    const err = new Error('No eligible records matched the selection filter (check labels or pilot limit).');
    (err as any).statusCode = 400;
    (err as any).code = 'NO_TARGET_RECORDS';
    throw err;
  }

  // Strict SCT integrity enforcement: block starting an SCT job if zero samples carry genuine logprobs
  if (configId === 'sct') {
    const withConf = targetRecords.filter((r) => hasGenuineConfidenceMetadata(r));
    if (withConf.length === 0) {
      const err = new Error(
        `SCT (Semantic + Confidence + Structural) extraction requires genuine token log-probabilities, which are missing on all ${targetRecords.length} selected sample(s). Use ST (Confidence-Free) mode or ingest records with captured logprobs metadata.`
      );
      (err as any).statusCode = 400;
      (err as any).code = 'SCT_CONFIDENCE_METADATA_REQUIRED';
      throw err;
    }
  }

  const splitMap = buildSplitAssignmentMap(splitPlan || undefined);

  const jobSignature = crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        dataset_id: manifest.dataset_id,
        split_fingerprint: splitPlan?.split_fingerprint || null,
        feature_config_id: configId,
        embedding_model: embeddingModel,
        lambda,
        pilot_limit: pilotLimit,
        pilot_seed: pilotSeed,
        sample_ids: targetRecords.map((r) => r.sample_id),
      })
    )
    .digest('hex');

  if (!params.force_reprocess) {
    for (const existing of inMemoryJobs.values()) {
      if (
        existing.job_signature === jobSignature &&
        (existing.status === 'RUNNING' || existing.status === 'QUEUED' || existing.status === 'COMPLETED')
      ) {
        return { job: existing, reused_existing_job: true };
      }
    }
  }

  const concurrency = Math.min(Math.max(Math.floor(params.concurrency || 2), 1), 3);
  const requestDelayMs = Math.min(Math.max(Math.floor(params.request_delay_ms ?? 80), 0), 5000);
  const maxRetries = Math.min(Math.max(Math.floor(params.max_retries ?? 3), 0), 6);
  const maxRetryWaitMs =
    typeof params.max_retry_wait_ms === 'number' && Number.isFinite(params.max_retry_wait_ms)
      ? Math.min(Math.max(Math.floor(params.max_retry_wait_ms), 0), 300_000)
      : 70_000;

  let estimatedCalls = 0;
  let estimatedUnits = 0;
  for (const r of targetRecords) {
    const segs = segmentResponse(r.response_text);
    estimatedUnits += segs.length;
    if (segs.length >= 2 && (configId === 'st' || hasGenuineConfidenceMetadata(r))) {
      estimatedCalls += 1;
    }
  }

  const jobId = `job_${manifest.dataset_id.slice(0, 18)}_${jobSignature.slice(0, 8)}_${Date.now().toString(36)}`;
  const nowIso = new Date().toISOString();

  // Deduplicate targetRecords by sample_id to guarantee unique-sample tracking invariant
  const seenTargets = new Set<string>();
  const uniqueTargetRecords: CanonicalSampleRecord[] = [];
  for (const r of targetRecords) {
    if (!seenTargets.has(r.sample_id)) {
      seenTargets.add(r.sample_id);
      uniqueTargetRecords.push(r);
    }
  }

  const states: JobSampleState[] = uniqueTargetRecords.map((r) => ({
    sample_id: r.sample_id,
    group_id: r.group_id,
    split_assignment: splitMap.get(r.sample_id) || 'unassigned',
    status: 'PENDING',
    attempts: 0,
    last_error: null,
    exclusion_reason: null,
    embedding_api_calls: 0,
    cache_hits: 0,
    cache_misses: 0,
    updated_at: nowIso,
  }));

  const auditNotes: string[] = [
    `Initialized batch extraction (${configId.toUpperCase()}, model=${embeddingModel}, lambda=${lambda}) with ZERO target LLM calls.`,
  ];
  if (params.include_unlabeled) auditNotes.push('INCLUDE_UNLABELED');
  if (isDemo) auditNotes.push('EXPLICIT_DEMO_DATASET_OVERRIDE');

  const job: BatchJobRecord = {
    job_id: jobId,
    job_signature: jobSignature,
    dataset_id: manifest.dataset_id,
    dataset_name: manifest.name,
    split_id: splitPlan?.split_id || null,
    split_fingerprint: splitPlan?.split_fingerprint || null,
    feature_config_id: configId,
    embedding_model: embeddingModel,
    relational_lambda: lambda,
    is_demo_dataset: isDemo,
    allow_demo_dataset: Boolean(params.allow_demo_dataset),
    pilot_limit: pilotLimit,
    pilot_seed: pilotSeed,
    concurrency,
    request_delay_ms: requestDelayMs,
    max_retries: maxRetries,
    max_retry_wait_ms: maxRetryWaitMs,
    status: 'QUEUED',
    created_at: nowIso,
    started_at: null,
    finished_at: null,
    updated_at: nowIso,
    error_summary: null,
    audit_notes: auditNotes,
    metrics: {
      total_target_samples: uniqueTargetRecords.length,
      processed_samples: 0,
      completed_samples: 0,
      eligible_samples: 0,
      ineligible_samples: 0,
      recovery_required_samples: 0,
      corrupt_artifact_samples: 0,
      artifact_validated_samples: 0,
      recovered_from_cache_samples: 0,
      failed_samples: 0,
      skipped_samples: 0,
      pending_samples: uniqueTargetRecords.length,
      progress_percent: 0,
      retry_attempts_total: 0,
      reconciled_outcome_sum: uniqueTargetRecords.length,
      rate_limit_pauses: 0,
      last_retry_after_ms: null,
      estimated_embedding_calls: estimatedCalls,
      estimated_units: estimatedUnits,
      embedding_api_calls: 0,
      cache_hits: 0,
      cache_misses: 0,
      units_embedded: 0,
      retries_executed: 0,
      llm_generation_calls: 0,
    },
  };

  inMemoryJobs.set(jobId, job);
  inMemorySampleStates.set(jobId, states);
  persistJobState(job, states, jobsDir);

  const recordsById = new Map<string, CanonicalSampleRecord>();
  targetRecords.forEach((r) => recordsById.set(r.sample_id, r));

  // Persist immutable dataset/split/config job manifest snapshot
  const jobDir = resolveJobDir(jobId, jobsDir);
  writeFileAtomic(
    path.join(jobDir, 'manifest.json'),
    JSON.stringify(
      {
        job_id: jobId,
        dataset_manifest: manifest,
        split_plan_summary: splitPlan
          ? {
              split_id: splitPlan.split_id,
              split_fingerprint: splitPlan.split_fingerprint || null,
              algorithm: splitPlan.algorithm,
            }
          : null,
        extraction_config: {
          feature_config_id: configId,
          embedding_model: embeddingModel,
          relational_lambda: lambda,
          pilot_limit: pilotLimit,
          pilot_seed: pilotSeed,
          llm_generation_calls_invariant: 0,
        },
        created_at: nowIso,
      },
      null,
      2
    )
  );

  // Schedule execution asynchronously on event loop so POST /api/research/jobs returns immediately
  runJobLoop({
    job,
    states,
    recordsById,
    manifest,
    jobsDir,
    featuresDir,
    cacheDir,
    embedTextsFn: params.embedTextsFn,
  });

  return { job, reused_existing_job: false };
}

export function listBatchJobs(): BatchJobRecord[] {
  return Array.from(inMemoryJobs.values()).sort((a, b) =>
    b.created_at.localeCompare(a.created_at)
  );
}

export function getBatchJob(jobId: string): {
  job: BatchJobRecord;
  sample_states: JobSampleState[];
} | null {
  const job = inMemoryJobs.get(jobId);
  if (!job) return null;
  return {
    job,
    sample_states: inMemorySampleStates.get(jobId) || [],
  };
}

export async function waitForJobCompletion(jobId: string, timeoutMs: number = 15000): Promise<BatchJobRecord> {
  const runtime = activeJobRuntimes.get(jobId);
  if (runtime) {
    await Promise.race([runtime.promise, sleep(timeoutMs)]);
  }
  const entry = inMemoryJobs.get(jobId);
  if (!entry) throw new Error(`Job "${jobId}" not found.`);
  return entry;
}

export function pauseBatchJob(jobId: string): BatchJobRecord {
  const job = inMemoryJobs.get(jobId);
  if (!job) throw new Error(`Job "${jobId}" not found.`);
  const runtime = activeJobRuntimes.get(jobId);
  if (runtime) {
    runtime.pauseRequested = true;
    job.audit_notes.push(`Pause requested at ${new Date().toISOString()}.`);
  } else if (job.status === 'QUEUED') {
    job.status = 'PAUSED';
  }
  return job;
}

export function cancelBatchJob(jobId: string): BatchJobRecord {
  const job = inMemoryJobs.get(jobId);
  if (!job) throw new Error(`Job "${jobId}" not found.`);
  const runtime = activeJobRuntimes.get(jobId);
  if (runtime) {
    runtime.cancelRequested = true;
    job.audit_notes.push(`Cancellation requested at ${new Date().toISOString()}.`);
  } else if (job.status !== 'COMPLETED' && job.status !== 'FAILED') {
    job.status = 'CANCELLED';
    job.finished_at = new Date().toISOString();
  }
  return job;
}

export async function resumeBatchJob(
  jobId: string,
  options?: {
    retry_failed_only?: boolean;
    include_recovery_required?: boolean;
    concurrency?: number;
    request_delay_ms?: number;
    max_retries?: number;
    max_retry_wait_ms?: number;
    jobsDir?: string;
    featuresDir?: string;
    cacheDir?: string;
    embedTextsFn?: (texts: string[], model: string) => Promise<number[][]>;
    mockRecordsOverride?: CreateBatchJobParams['mockRecordsOverride'];
  }
): Promise<BatchJobRecord> {
  const job = inMemoryJobs.get(jobId);
  const states = inMemorySampleStates.get(jobId);
  if (!job || !states) throw new Error(`Job "${jobId}" not found.`);
  if (activeJobRuntimes.has(jobId)) return job;

  const dsEntry = options?.mockRecordsOverride || getDataset(job.dataset_id);
  if (!dsEntry) {
    throw new Error(`Backing dataset "${job.dataset_id}" is no longer available to resume job.`);
  }

  if (typeof options?.concurrency === 'number' && Number.isFinite(options.concurrency)) {
    job.concurrency = Math.min(Math.max(Math.floor(options.concurrency), 1), 3);
  }
  if (typeof options?.request_delay_ms === 'number' && Number.isFinite(options.request_delay_ms)) {
    job.request_delay_ms = Math.min(Math.max(Math.floor(options.request_delay_ms), 0), 5000);
  }
  if (typeof options?.max_retries === 'number' && Number.isFinite(options.max_retries)) {
    job.max_retries = Math.min(Math.max(Math.floor(options.max_retries), 0), 6);
  }
  if (typeof options?.max_retry_wait_ms === 'number' && Number.isFinite(options.max_retry_wait_ms)) {
    job.max_retry_wait_ms = Math.min(Math.max(Math.floor(options.max_retry_wait_ms), 0), 300_000);
  }

  const includeRecovery = options?.include_recovery_required !== false;
  let resetCount = 0;
  for (const st of states) {
    if (options?.retry_failed_only) {
      if (st.status === 'FAILED' || (options.include_recovery_required && st.status === 'RECOVERY_REQUIRED')) {
        st.status = 'PENDING';
        st.last_error = null;
        resetCount++;
      }
    } else if (
      st.status === 'PENDING' ||
      st.status === 'RUNNING' ||
      st.status === 'FAILED' ||
      (includeRecovery && st.status === 'RECOVERY_REQUIRED')
    ) {
      st.status = 'PENDING';
      st.last_error = null;
      resetCount++;
    }
  }

  if (resetCount === 0) {
    return job;
  }

  job.error_summary = null;
  job.finished_at = null;
  job.audit_notes.push(
    `${options?.retry_failed_only ? 'Retrying failed samples' : 'Resuming job'} (${resetCount} sample(s) queued; concurrency=${job.concurrency}, delay=${job.request_delay_ms}ms, retries=${job.max_retries}) at ${new Date().toISOString()}.`
  );

  const recordsById = new Map<string, CanonicalSampleRecord>();
  dsEntry.records.forEach((r) => recordsById.set(r.sample_id, r));

  runJobLoop({
    job,
    states,
    recordsById,
    manifest: dsEntry.manifest,
    jobsDir: options?.jobsDir || DEFAULT_JOBS_DIR,
    featuresDir: options?.featuresDir || DEFAULT_FEATURES_DIR,
    cacheDir: options?.cacheDir || DEFAULT_EMBEDDING_CACHE_DIR,
    embedTextsFn: options?.embedTextsFn,
  });

  return job;
}

export function getJobReadinessReport(
  jobId: string,
  featuresDir: string = DEFAULT_FEATURES_DIR
): TrainingReadinessReport {
  const job = inMemoryJobs.get(jobId);
  if (!job) throw new Error(`Job "${jobId}" not found.`);
  const records = loadJobFeatureRecords(jobId, featuresDir);
  return computeTrainingReadinessReport(records, job.feature_config_id);
}

export interface JobArtifactRecoveryReport {
  job_id: string;
  recovered_count: number;
  recovered_from_embedding_cache: string[];
  recovered_from_sibling_job: string[];
  remaining_recovery_required: number;
  corrupt_files_detected: number;
  validated_on_disk: number;
  llm_generation_calls: 0;
  embedding_api_calls: 0;
}

function findSiblingRecordsByResponseSha(
  targetJobId: string,
  featuresDir: string
): Map<string, PersistedFeatureRecord[]> {
  const bySha = new Map<string, PersistedFeatureRecord[]>();
  const resolvedBase = path.resolve(featuresDir);
  if (!fs.existsSync(resolvedBase)) return bySha;

  for (const entry of fs.readdirSync(resolvedBase, { withFileTypes: true })) {
    if (!entry.isDirectory() || entry.name === sanitizePathSegment(targetJobId)) continue;
    const inspected = inspectJobFeatureDirectory(entry.name, featuresDir);
    for (const rec of inspected.validRecords) {
      const list = bySha.get(rec.response_sha256) || [];
      list.push(rec);
      bySha.set(rec.response_sha256, list);
    }
  }
  return bySha;
}

/**
 * Reconstructs missing/corrupt persisted feature artifacts strictly OFFLINE (0 LLM & 0 API calls)
 * from cached unit embeddings on disk or verified identical response_sha256 sibling artifacts.
 */
function recoverMissingArtifactsIntoMap(params: {
  job: BatchJobRecord;
  states: JobSampleState[];
  featMap: Map<string, PersistedFeatureRecord>;
  featuresDir: string;
  cacheDir: string;
  datasetOverride?: { manifest: DatasetManifest; records: CanonicalSampleRecord[] } | null;
}): {
  recovered_from_embedding_cache: string[];
  recovered_from_sibling_job: string[];
} {
  const { job, states, featMap, featuresDir, cacheDir, datasetOverride } = params;
  const recoveredCache: string[] = [];
  const recoveredSibling: string[] = [];

  const candidates = states.filter(
    (st) =>
      !featMap.has(st.sample_id) &&
      (st.status === 'COMPLETED' || st.status === 'INELIGIBLE' || st.status === 'RECOVERY_REQUIRED')
  );
  if (candidates.length === 0) {
    return { recovered_from_embedding_cache: recoveredCache, recovered_from_sibling_job: recoveredSibling };
  }

  const dsEntry = datasetOverride || getDataset(job.dataset_id);
  if (!dsEntry) {
    return { recovered_from_embedding_cache: recoveredCache, recovered_from_sibling_job: recoveredSibling };
  }

  const recordsById = new Map<string, CanonicalSampleRecord>();
  dsEntry.records.forEach((r) => recordsById.set(r.sample_id, r));

  let siblingMap: Map<string, PersistedFeatureRecord[]> | null = null;

  for (const st of candidates) {
    const rec = recordsById.get(st.sample_id);
    if (!rec) continue;
    if (job.feature_config_id === 'sct' && !hasGenuineConfidenceMetadata(rec)) continue;

    const sentenceUnits = segmentResponse(rec.response_text);
    const structuralValues = extractStructuralDynamics(sentenceUnits);
    const confRes =
      job.feature_config_id === 'sct'
        ? extractConfidenceDynamics(sentenceUnits, rec.token_logprobs_metadata, {
            responseText: rec.response_text,
          })
        : {
            values: sentenceUnits.map(() => ({
              confidence_score: null,
              mean_logprob: null,
              min_logprob: null,
              low_confidence_token_ratio: null,
              aligned_token_count: 0,
              unaligned_token_count: 0,
              alignment_coverage: 0,
              alignment_method: 'none' as const,
              confidence_available: false,
              unavailable_reason: 'Confidence-free ST experiment configuration requested.',
            })),
          };

    // Strategy 1: Offline disk embedding cache lookup (all unit vectors must be cached on disk)
    let resolvedSemantic: UnitSignals['semantic'][] | null = null;
    let sourceTag: 'cache' | 'sibling' | null = null;

    if (sentenceUnits.length < 2) {
      resolvedSemantic = sentenceUnits.map(() => null);
      sourceTag = 'cache';
    } else {
      const cachedEntries = sentenceUnits.map((su) =>
        readCachedEmbedding(job.embedding_model, computeTextSha256(su.text), cacheDir)
      );
      if (cachedEntries.every((ce) => ce !== null)) {
        const vectors = cachedEntries.map((ce) => ce!.vector);
        const dim0 = vectors[0]?.length || 0;
        if (dim0 > 0 && vectors.every((v) => v.length === dim0)) {
          // Compute exact adjacent-unit cosine displacement without touching API
          const semVals: UnitSignals['semantic'][] = [null];
          for (let i = 1; i < vectors.length; i++) {
            const a = vectors[i - 1];
            const b = vectors[i];
            let dot = 0;
            let normA = 0;
            let normB = 0;
            for (let k = 0; k < dim0; k++) {
              dot += a[k] * b[k];
              normA += a[k] * a[k];
              normB += b[k] * b[k];
            }
            const denom = Math.sqrt(normA) * Math.sqrt(normB);
            const cosineSim = denom > 0 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
            const displacement = parseFloat((1 - cosineSim).toFixed(4));
            semVals.push({
              displacement,
              embedding_dimension: dim0,
              source: 'gemini_embedding',
              model: job.embedding_model,
            });
          }
          resolvedSemantic = semVals;
          sourceTag = 'cache';
        }
      }
    }

    // Strategy 2: Sibling job verified response_sha256 feature record fallback
    if (!resolvedSemantic) {
      if (!siblingMap) {
        siblingMap = findSiblingRecordsByResponseSha(job.job_id, featuresDir);
      }
      const respSha = computeTextSha256(rec.response_text);
      const matches = siblingMap.get(respSha) || [];
      const compat = matches.find(
        (m) =>
          m.embedding_model === job.embedding_model &&
          m.units.length === sentenceUnits.length &&
          (sentenceUnits.length < 2 ||
            m.units
              .slice(1)
              .every(
                (u) =>
                  u.semantic &&
                  typeof u.semantic.displacement === 'number' &&
                  Number.isFinite(u.semantic.displacement)
              ))
      );
      if (compat) {
        resolvedSemantic = compat.units.map((u) => (u.semantic ? { ...u.semantic } : null));
        sourceTag = 'sibling';
      }
    }

    if (!resolvedSemantic || !sourceTag) continue;

    const combinedUnits: UnitSignals[] = sentenceUnits.map((su, idx) => ({
      unit_index: su.unit_index,
      text: su.text,
      char_start: su.char_start,
      char_end: su.char_end,
      semantic: resolvedSemantic![idx] || null,
      confidence: confRes.values[idx] || null,
      structural: structuralValues[idx] || null,
    }));

    const featuresOut = extractSampleFeatures(rec.sample_id, combinedUnits, {
      preferred_config: job.feature_config_id,
      lambda: job.relational_lambda,
    });

    const rebuilt = buildPersistedFeatureRecord({
      job_id: job.job_id,
      record: rec,
      manifest: dsEntry.manifest,
      split_assignment: st.split_assignment,
      config_id: job.feature_config_id,
      embedding_model: job.embedding_model,
      units: combinedUnits,
      features: featuresOut,
    });

    savePersistedFeatureRecord(rebuilt, featuresDir);
    featMap.set(rec.sample_id, rebuilt);

    st.status = rebuilt.eligibility.active_config_eligible ? 'COMPLETED' : 'INELIGIBLE';
    st.exclusion_reason = rebuilt.eligibility.exclusion_reason;
    st.last_error = null;
    st.updated_at = new Date().toISOString();

    if (sourceTag === 'cache') recoveredCache.push(rec.sample_id);
    else recoveredSibling.push(rec.sample_id);
  }

  return {
    recovered_from_embedding_cache: recoveredCache,
    recovered_from_sibling_job: recoveredSibling,
  };
}

export function recoverJobArtifactsFromCache(
  jobId: string,
  options?: {
    jobsDir?: string;
    featuresDir?: string;
    cacheDir?: string;
    mockRecordsOverride?: { manifest: DatasetManifest; records: CanonicalSampleRecord[] };
  }
): JobArtifactRecoveryReport {
  const jobsDir = options?.jobsDir || DEFAULT_JOBS_DIR;
  const featuresDir = options?.featuresDir || DEFAULT_FEATURES_DIR;
  const cacheDir = options?.cacheDir || DEFAULT_EMBEDDING_CACHE_DIR;

  const job = inMemoryJobs.get(jobId);
  const states = inMemorySampleStates.get(jobId);
  if (!job || !states) {
    throw Object.assign(new Error(`Research job "${jobId}" not found.`), {
      statusCode: 404,
      code: 'JOB_NOT_FOUND',
    });
  }

  const inspection = inspectJobFeatureDirectory(job.job_id, featuresDir);
  const featMap = inspection.validBySampleId;
  const corruptIds = new Set(inspection.corruptFiles.map((c) => c.sample_id_guess));

  const recOut = recoverMissingArtifactsIntoMap({
    job,
    states,
    featMap,
    featuresDir,
    cacheDir,
    datasetOverride: options?.mockRecordsOverride || null,
  });

  const recoveredTotal =
    recOut.recovered_from_embedding_cache.length + recOut.recovered_from_sibling_job.length;
  if (recoveredTotal > 0) {
    job.metrics.recovered_from_cache_samples =
      (job.metrics.recovered_from_cache_samples ?? 0) + recoveredTotal;
    job.audit_notes.push(
      `Recovered ${recoveredTotal} missing feature artifact(s) strictly offline (0 API calls) at ${new Date().toISOString()}: [${[
        ...recOut.recovered_from_embedding_cache,
        ...recOut.recovered_from_sibling_job,
      ].join(', ')}].`
    );
  }

  recomputeJobMetrics(job, states, featMap, {
    corruptSampleIds: corruptIds,
    corruptCount: inspection.corruptFiles.length,
  });

  if (job.status !== 'CANCELLED' && job.status !== 'RUNNING') {
    job.status = deriveTerminalJobStatus(job);
  }
  job.updated_at = new Date().toISOString();
  persistJobState(job, states, jobsDir);

  return {
    job_id: job.job_id,
    recovered_count: recoveredTotal,
    recovered_from_embedding_cache: recOut.recovered_from_embedding_cache,
    recovered_from_sibling_job: recOut.recovered_from_sibling_job,
    remaining_recovery_required: job.metrics.recovery_required_samples ?? 0,
    corrupt_files_detected: inspection.corruptFiles.length,
    validated_on_disk: job.metrics.artifact_validated_samples ?? 0,
    llm_generation_calls: 0,
    embedding_api_calls: 0,
  };
}

/**
 * Recovers missing RECOVERY_REQUIRED records strictly within non-test development splits
 * (train/validation) by pre-warming uncached sentence embeddings in large batches (up to 80 texts/call)
 * and re-running deterministic cache reconstruction. Strictly never touches locked test records.
 */
export async function recoverJobDevCohortWithBatchedEmbeddings(
  jobId: string,
  options?: {
    batchSize?: number;
    jobsDir?: string;
    featuresDir?: string;
    cacheDir?: string;
  }
): Promise<{
  job_id: string;
  target_dev_recovery_samples: number;
  unique_sentences_embedded: number;
  embedding_api_calls: number;
  llm_generation_calls: 0;
  recovered_count: number;
  remaining_recovery_required: number;
  validated_on_disk: number;
}> {
  const jobsDir = options?.jobsDir || DEFAULT_JOBS_DIR;
  const featuresDir = options?.featuresDir || DEFAULT_FEATURES_DIR;
  const cacheDir = options?.cacheDir || DEFAULT_EMBEDDING_CACHE_DIR;
  const batchSize = Math.max(10, Math.min(100, options?.batchSize ?? 80));

  const job = inMemoryJobs.get(jobId);
  const states = inMemorySampleStates.get(jobId);
  if (!job || !states) {
    throw new Error(`Batch job "${jobId}" not found.`);
  }

  // First try pure offline cache/sibling recovery (0 API calls)
  const initialOffline = recoverJobArtifactsFromCache(jobId, { jobsDir, featuresDir, cacheDir });

  const devRecoveryStates = states.filter(
    (s) =>
      s.status === 'RECOVERY_REQUIRED' &&
      (s.split_assignment === 'train' || s.split_assignment === 'validation')
  );

  if (devRecoveryStates.length === 0) {
    return {
      job_id: jobId,
      target_dev_recovery_samples: 0,
      unique_sentences_embedded: 0,
      embedding_api_calls: 0,
      llm_generation_calls: 0,
      recovered_count: initialOffline.recovered_count,
      remaining_recovery_required: initialOffline.remaining_recovery_required,
      validated_on_disk: initialOffline.validated_on_disk,
    };
  }

  const ds = getDataset(job.dataset_id);
  if (!ds) {
    throw new Error(`Dataset "${job.dataset_id}" not found for dev cohort recovery.`);
  }
  const recordById = new Map(ds.records.map((r) => [r.sample_id, r]));

  // Deduplicate all uncached sentence texts across target dev records
  const missTextByHash = new Map<string, string>();
  for (const st of devRecoveryStates) {
    const rec = recordById.get(st.sample_id);
    if (!rec) continue;
    const units = segmentResponse(rec.response_text);
    for (const u of units) {
      const h = computeTextSha256(u.text);
      if (!missTextByHash.has(h) && !readCachedEmbedding(job.embedding_model, h, cacheDir)) {
        missTextByHash.set(h, u.text);
      }
    }
  }

  const missEntries = Array.from(missTextByHash.entries());
  let embeddingApiCalls = 0;

  if (missEntries.length > 0) {
    const { resolveServerGeminiApiKey } = await import('../credentials.ts');
    const { GoogleGenAI } = await import('@google/genai');
    const { isValidEmbeddingVector, writeCachedEmbeddingsBatch } = await import('./embeddingCache.ts');

    const apiKey = resolveServerGeminiApiKey();
    if (!apiKey) {
      const err = new Error('GEMINI_API_KEY is not configured in server environment.');
      (err as any).code = 'AUTHENTICATION_REQUIRED';
      (err as any).statusCode = 401;
      throw err;
    }

    const ai = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });

    const newlyCached: Array<{
      cache_schema_version: '1.0.0';
      model: string;
      text_sha256: string;
      dimension: number;
      vector: number[];
      cached_at: string;
    }> = [];

    for (let i = 0; i < missEntries.length; i += batchSize) {
      const chunk = missEntries.slice(i, i + batchSize);
      const contents = chunk.map(([, txt]) => ({ parts: [{ text: txt }] }));
      const response = await ai.models.embedContent({
        model: job.embedding_model,
        contents,
      });
      embeddingApiCalls++;

      const embs = response.embeddings;
      if (!embs || !Array.isArray(embs) || embs.length !== chunk.length) {
        throw new Error(
          `Batch embedContent returned ${embs?.length ?? 0} embeddings for ${chunk.length} texts.`
        );
      }
      const nowIso = new Date().toISOString();
      for (let j = 0; j < chunk.length; j++) {
        const vec = embs[j]?.values;
        if (!isValidEmbeddingVector(vec)) {
          throw new Error(`Invalid embedding vector returned at chunk index ${j}.`);
        }
        newlyCached.push({
          cache_schema_version: '1.0.0',
          model: job.embedding_model,
          text_sha256: chunk[j][0],
          dimension: vec.length,
          vector: vec,
          cached_at: nowIso,
        });
      }
    }

    writeCachedEmbeddingsBatch(newlyCached, cacheDir);
  }

  const finalRecovery = recoverJobArtifactsFromCache(jobId, { jobsDir, featuresDir, cacheDir });
  return {
    job_id: jobId,
    target_dev_recovery_samples: devRecoveryStates.length,
    unique_sentences_embedded: missEntries.length,
    embedding_api_calls: embeddingApiCalls,
    llm_generation_calls: 0,
    recovered_count: initialOffline.recovered_count + finalRecovery.recovered_count,
    remaining_recovery_required: finalRecovery.remaining_recovery_required,
    validated_on_disk: finalRecovery.validated_on_disk,
  };
}

/**
 * Restores persisted jobs from disk on startup, performs non-destructive offline cache recovery,
 * validates persisted artifacts, and marks any missing-artifact states truthfully as RECOVERY_REQUIRED.
 */
export function recoverPersistedJobsFromDisk(
  jobsDir: string = DEFAULT_JOBS_DIR,
  featuresDir: string = DEFAULT_FEATURES_DIR,
  cacheDir: string = DEFAULT_EMBEDDING_CACHE_DIR
): number {
  const base = path.resolve(jobsDir);
  if (!fs.existsSync(base)) return 0;

  let loaded = 0;
  const entries = fs.readdirSync(base, { withFileTypes: true });
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const jDir = path.resolve(base, entry.name);
    if (!jDir.startsWith(base + path.sep)) continue;

    const jobFile = path.join(jDir, 'job.json');
    const stateFile = path.join(jDir, 'sample_states.json');
    if (!fs.existsSync(jobFile) || !fs.existsSync(stateFile)) continue;

    try {
      const job = JSON.parse(fs.readFileSync(jobFile, 'utf8')) as BatchJobRecord;
      const rawStates = JSON.parse(fs.readFileSync(stateFile, 'utf8')) as JobSampleState[];
      if (!job?.job_id || !Array.isArray(rawStates)) continue;

      const states = deduplicateSampleStates(rawStates);
      let mutated = states.length !== rawStates.length;

      if (job.status === 'RUNNING' || job.status === 'QUEUED') {
        job.status = 'PAUSED';
        job.audit_notes.push(
          `Recovered interrupted job on server boot at ${new Date().toISOString()}; marked PAUSED for clean resume.`
        );
        for (const st of states) {
          if (st.status === 'RUNNING') st.status = 'PENDING';
        }
        mutated = true;
      }

      const inspection = inspectJobFeatureDirectory(job.job_id, featuresDir);
      const featMap = inspection.validBySampleId;
      const corruptIds = new Set(inspection.corruptFiles.map((c) => c.sample_id_guess));

      // Attempt deterministic offline recovery from disk cache / sibling jobs before flagging RECOVERY_REQUIRED
      const recOut = recoverMissingArtifactsIntoMap({
        job,
        states,
        featMap,
        featuresDir,
        cacheDir,
      });
      const recTotal =
        recOut.recovered_from_embedding_cache.length + recOut.recovered_from_sibling_job.length;
      if (recTotal > 0) {
        job.metrics.recovered_from_cache_samples =
          (job.metrics.recovered_from_cache_samples ?? 0) + recTotal;
        job.audit_notes.push(
          `Startup offline cache recovery restored ${recTotal} sample(s) (0 API calls): [${[
            ...recOut.recovered_from_embedding_cache,
            ...recOut.recovered_from_sibling_job,
          ].join(', ')}].`
        );
        mutated = true;
      }

      const prevMetricsJson = JSON.stringify(job.metrics);
      const prevStatuses = states.map((s) => s.status).join(',');
      recomputeJobMetrics(job, states, featMap, {
        corruptSampleIds: corruptIds,
        corruptCount: inspection.corruptFiles.length,
      });
      if (states.map((s) => s.status).join(',') !== prevStatuses) {
        mutated = true;
      }

      if ((job.metrics.recovery_required_samples ?? 0) > 0 && job.status !== 'CANCELLED') {
        if (job.status !== 'RECOVERY_REQUIRED') {
          job.status = 'RECOVERY_REQUIRED';
          job.audit_notes.push(
            `Artifact reconciliation flagged ${job.metrics.recovery_required_samples} sample(s) as RECOVERY_REQUIRED (${featMap.size} valid artifacts on disk).`
          );
          mutated = true;
        }
      } else if (
        (job.status === 'PAUSED_RATE_LIMIT' || job.status === 'BLOCKED_API_KEY') &&
        job.metrics.pending_samples > 0
      ) {
        // Preserve explicit quota/API-key pause statuses when pending samples remain
      } else if (job.status !== 'PAUSED' && job.status !== 'CANCELLED') {
        const expectedStatus = deriveTerminalJobStatus(job);
        if (job.status !== expectedStatus) {
          job.status = expectedStatus;
          mutated = true;
        }
      }

      if (mutated || prevMetricsJson !== JSON.stringify(job.metrics)) {
        persistJobState(job, states, jobsDir);
      }

      inMemoryJobs.set(job.job_id, job);
      inMemorySampleStates.set(job.job_id, states);
      loaded++;
    } catch {
      // Skip corrupted job directory
    }
  }
  return loaded;
}

export function resetInMemoryJobsForTests(): void {
  inMemoryJobs.clear();
  inMemorySampleStates.clear();
  activeJobRuntimes.clear();
}

// Recover persisted jobs on module load
recoverPersistedJobsFromDisk();
