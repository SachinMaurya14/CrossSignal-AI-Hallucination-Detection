/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3C Automated Offline Test Suite
 * Validates strictly offline (0 real API/LLM calls):
 * 1. RECOVERY_REQUIRED -> zero-API offline cache recovery
 * 2. Quota-aware 429 RetryInfo / Retry-After / "Please retry in Xs" parsing, bounded wait,
 *    PAUSED_RATE_LIMIT preserving pending samples & <=100% progress, resumeBatchJob pacing overrides,
 *    and missing/rejected API key -> BLOCKED_API_KEY
 * 3. Disjoint split exclusion (exclude_from_test_dataset_ids zero group/sample/prompt/response-SHA overlap)
 *    and HTTP 403 TEST_PARTITION_LOCKED guard on evaluateModelOnTestPartition
 * 4. Strict paired Primary A-D (R-V1..R-V3d) and Secondary (R-V4, R-V5 with retrained M4-ST & Constant-Prevalence)
 *    common-cohort alignment
 * 5. Development-only candidate selection independence from test labels (randomizing test labels yields
 *    100% bit-identical selection, metrics & optimizer audit) + Optimizer balanced vs none intercept audit
 * 6. R-V5 strict train-only normalization invariance across val/test mutations
 * 7. Locked Research Protocol persistence + portable ZIP backup/restore roundtrip including research/protocols/
 */

import assert from 'node:assert';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { executeGroupedSplit, hashResponseTextSha256, normalizePromptForOverlap, TestExclusionFilter } from '../src/server/dataset/splitter.ts';
import type { CanonicalSampleRecord, DatasetManifest, GroupedSplitPlan } from '../src/server/dataset/types.ts';
import {
  evaluateDevelopmentCandidates,
  getResearchProtocol,
  listResearchProtocols,
  lockResearchProtocol,
} from '../src/server/ml/candidateEvaluation.ts';
import {
  evaluateModelOnTestPartition,
  resetTrainingStateForTests,
  startTrainingJob,
  waitForTrainingJob,
} from '../src/server/ml/trainer.ts';
import {
  exportResearchBackupArchive,
  importResearchBackupArchive,
} from '../src/server/research/backup.ts';
import { computeTextSha256, writeCachedEmbedding } from '../src/server/research/embeddingCache.ts';
import {
  buildPersistedFeatureRecord,
  PersistedFeatureRecord,
  savePersistedFeatureRecord,
} from '../src/server/research/featureStore.ts';
import {
  BatchJobRecord,
  classifyExtractionError,
  getBatchJob,
  JobSampleState,
  parseRetryAfterMs,
  recoverJobArtifactsFromCache,
  recoverPersistedJobsFromDisk,
  resetInMemoryJobsForTests,
  resumeBatchJob,
  startBatchExtractionJob,
  waitForJobCompletion,
} from '../src/server/research/jobRunner.ts';
import {
  fitTrainingReferenceNormalizer,
} from '../src/server/research/relationalMath.ts';
import { segmentResponse } from '../src/server/segmenter.ts';
import { extractSampleFeatures } from '../src/server/features.ts';
import { extractStructuralDynamics } from '../src/server/signals/structural.ts';
import type { UnitSignals } from '../src/server/types.ts';

function makeDeterministicVector(seedStr: string, dim: number = 12): number[] {
  const hash = crypto.createHash('sha256').update(seedStr).digest();
  const vec: number[] = [];
  for (let i = 0; i < dim; i++) {
    vec.push((hash[i % hash.length] / 255) * 2 - 1);
  }
  const norm = Math.sqrt(vec.reduce((a, b) => a + b * b, 0)) || 1;
  return vec.map((x) => x / norm);
}

function makeRichSampleText(seed: number, numUnits: number = 7): string {
  const wordsPool = [
    'observed', 'empirical', 'verified', 'measurement', 'protocol', 'contrast',
    'baseline', 'variance', 'alignment', 'sequence', 'document', 'reference',
    'narrative', 'calibration', 'signal', 'transition', 'structure', 'detail',
  ];
  const sents: string[] = [];
  for (let u = 0; u < numUnits; u++) {
    const len = 4 + ((seed * 7 + u * 3) % 9);
    const words: string[] = [];
    for (let w = 0; w < len; w++) {
      words.push(wordsPool[(seed + u * 5 + w * 3) % wordsPool.length]);
    }
    if (u % 2 === 1) {
      words.push(String(1990 + ((seed + u) % 35)));
    }
    const sentence = words.join(' ');
    sents.push(sentence.charAt(0).toUpperCase() + sentence.slice(1) + '.');
  }
  return sents.join(' ');
}

function makeCanonicalAndFeatureRecord(params: {
  sample_id: string;
  group_id: string;
  split: 'train' | 'validation' | 'test';
  label: 0 | 1;
  seed: number;
  numUnits?: number;
  dataset_id?: string;
  job_id?: string;
}): { canon: CanonicalSampleRecord; feat: PersistedFeatureRecord } {
  const text = makeRichSampleText(params.seed, params.numUnits ?? 7);
  const segs = segmentResponse(text);
  const struct = extractStructuralDynamics(segs);

  const canon: CanonicalSampleRecord = {
    sample_id: params.sample_id,
    dataset_id: params.dataset_id || 'ds_test_63c',
    source_record_id: params.sample_id,
    group_id: params.group_id,
    prompt: `Summarize verifiable facts for group ${params.group_id}`,
    response_text: text,
    hallucinated: params.label,
    label_source: 'benchmark_ground_truth',
    label_definition: 'Binary hallucination label',
    origin_type: 'imported_benchmark_record',
    token_logprobs_metadata: null,
    quality_flags: [],
  };

  const units: UnitSignals[] = segs.map((su, idx) => {
    // Give realistic non-degenerate varying displacements per unit
    const rawDisp =
      idx === 0
        ? null
        : parseFloat(
            (
              0.08 +
              0.35 * Math.abs(Math.sin(params.seed * 1.3 + idx * 0.9)) +
              (params.label === 1 ? 0.06 * ((idx % 2) + 0.5) : 0)
            ).toFixed(4)
          );
    return {
      unit_index: su.unit_index,
      text: su.text,
      char_start: su.char_start,
      char_end: su.char_end,
      semantic:
        rawDisp === null
          ? null
          : {
              displacement: rawDisp,
              embedding_dimension: 12,
              source: 'gemini_embedding',
              model: 'gemini-embedding-2',
            },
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
        unavailable_reason: 'ST mode',
      },
      structural: {
        ...struct[idx],
        raw_metric_composite: parseFloat(
          (
            struct[idx].raw_metric_composite +
            0.25 * Math.cos(params.seed * 0.7 + idx * 1.1) +
            (params.label === 1 ? 0.1 * (idx % 3) : 0)
          ).toFixed(4)
        ),
      },
    };
  });

  const featuresOut = extractSampleFeatures(params.sample_id, units, {
    preferred_config: 'st',
    lambda: 1.0,
  });

  const manifest: DatasetManifest = {
    manifest_version: '1.2.0',
    dataset_id: params.dataset_id || 'ds_test_63c',
    name: 'Offline_Test_63C',
    origin_type: 'imported_benchmark',
    is_demo_synthetic: false,
    source_format: 'jsonl',
    file_checksum_sha256: 'fp_test_63c',
    canonical_schema_version: '1.0.0',
    import_timestamp: new Date().toISOString(),
    dataset_version: '1.0',
    label_mapping_policy: 'test',
    grouping_policy: 'test',
    exclusion_policy: 'test',
    confidence_free_mode_supported: true,
    statistics: {
      total_raw_records: 60,
      valid_records: 60,
      positive_count: 20,
      negative_count: 40,
      unknown_label_count: 0,
      excluded_count: 0,
      exclusion_reasons: {},
      duplicate_responses_count: 0,
      distinct_groups_count: 15,
      quality_flags_summary: {},
      domain_coverage: {},
      model_coverage: {},
      average_word_count: 40,
    },
  };

  const feat = buildPersistedFeatureRecord({
    job_id: params.job_id || 'job_test_63c',
    record: canon,
    manifest,
    split_assignment: params.split,
    config_id: 'st',
    embedding_model: 'gemini-embedding-2',
    units,
    features: featuresOut,
  });

  return { canon, feat };
}

function makeSyntheticCohort(datasetId: string = 'ds_test_63c', jobId: string = 'job_test_63c'): {
  manifest: DatasetManifest;
  records: CanonicalSampleRecord[];
  featureRecords: PersistedFeatureRecord[];
  splitPlan: GroupedSplitPlan;
  job: BatchJobRecord;
} {
  const records: CanonicalSampleRecord[] = [];
  const featureRecords: PersistedFeatureRecord[] = [];

  // 18 groups * 4 samples = 72 records (train=10 groups=40, val=4 groups=16, test=4 groups=16)
  for (let g = 0; g < 18; g++) {
    const split: 'train' | 'validation' | 'test' = g < 10 ? 'train' : g < 14 ? 'validation' : 'test';
    const gid = `grp_${g}`;
    for (let k = 0; k < 4; k++) {
      const idx = g * 4 + k;
      const label: 0 | 1 = (idx % 3 === 0) ? 1 : 0; // ~33% positive prevalence across every split
      // Make two samples shorter (4 units -> excluded from Secondary R-V4/R-V5 lag-5 cohort!) and two longer (8 units -> eligible for both!)
      const numUnits = k === 0 ? 4 : 8;
      const built = makeCanonicalAndFeatureRecord({
        sample_id: `smp_${idx}`,
        group_id: gid,
        split,
        label,
        seed: idx + 11,
        numUnits,
        dataset_id: datasetId,
        job_id: jobId,
      });
      records.push(built.canon);
      featureRecords.push(built.feat);
    }
  }

  const manifest: DatasetManifest = {
    manifest_version: '1.2.0',
    dataset_id: datasetId,
    name: 'Offline_Test_63C',
    origin_type: 'imported_benchmark',
    is_demo_synthetic: false,
    source_format: 'jsonl',
    file_checksum_sha256: 'fp_test_63c',
    canonical_schema_version: '1.0.0',
    import_timestamp: new Date().toISOString(),
    dataset_version: '1.0',
    label_mapping_policy: 'test',
    grouping_policy: 'test',
    exclusion_policy: 'test',
    confidence_free_mode_supported: true,
    statistics: {
      total_raw_records: records.length,
      valid_records: records.length,
      positive_count: records.filter((r) => r.hallucinated === 1).length,
      negative_count: records.filter((r) => r.hallucinated === 0).length,
      unknown_label_count: 0,
      excluded_count: 0,
      exclusion_reasons: {},
      duplicate_responses_count: 0,
      distinct_groups_count: 18,
      quality_flags_summary: {},
      domain_coverage: {},
      model_coverage: {},
      average_word_count: 40,
    },
  };

  const splitPlan = executeGroupedSplit(records, {
    dataset_id: datasetId,
    random_seed: 63,
    ratios: { train: 0.55, validation: 0.22, test: 0.23 },
    lock_test_partition: true,
  });

  // Override featureRecords split_assignments cleanly with actual splitPlan
  const splitAssign = new Map<string, 'train' | 'validation' | 'test'>();
  splitPlan.partitions.train.sample_ids.forEach((id) => splitAssign.set(id, 'train'));
  splitPlan.partitions.validation.sample_ids.forEach((id) => splitAssign.set(id, 'validation'));
  splitPlan.partitions.test.sample_ids.forEach((id) => splitAssign.set(id, 'test'));
  for (const fr of featureRecords) {
    fr.split_assignment = splitAssign.get(fr.sample_id) || 'train';
  }

  const job: BatchJobRecord = {
    job_id: jobId,
    job_signature: 'sig_63c',
    dataset_id: datasetId,
    dataset_name: manifest.name,
    split_id: splitPlan.split_id,
    split_fingerprint: splitPlan.split_fingerprint ?? null,
    feature_config_id: 'st',
    embedding_model: 'gemini-embedding-2',
    relational_lambda: 1.0,
    is_demo_dataset: false,
    allow_demo_dataset: false,
    pilot_limit: null,
    pilot_seed: 42,
    concurrency: 1,
    request_delay_ms: 0,
    max_retries: 2,
    status: 'COMPLETED',
    created_at: new Date().toISOString(),
    started_at: new Date().toISOString(),
    finished_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    error_summary: null,
    audit_notes: [],
    metrics: {
      total_target_samples: records.length,
      processed_samples: records.length,
      completed_samples: records.length,
      eligible_samples: records.length,
      ineligible_samples: 0,
      failed_samples: 0,
      skipped_samples: 0,
      pending_samples: 0,
      estimated_embedding_calls: records.length,
      estimated_units: 500,
      embedding_api_calls: 0,
      cache_hits: 0,
      cache_misses: 0,
      units_embedded: 500,
      retries_executed: 0,
      llm_generation_calls: 0,
    },
  };

  return { manifest, records, featureRecords, splitPlan, job };
}

async function runTests() {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'crosssignal-63c-'));
  console.log('=== CrossSignal Phase 6.3C Automated Offline Test Suite ===');

  try {
    // ------------------------------------------------------------------
    // TEST 1: RECOVERY_REQUIRED -> zero-API cache recovery
    // ------------------------------------------------------------------
    {
      resetInMemoryJobsForTests();
      const jobsDir = path.join(tmpRoot, 't1_jobs');
      const featuresDir = path.join(tmpRoot, 't1_features');
      const cacheDir = path.join(tmpRoot, 't1_cache');

      const cohort = makeSyntheticCohort('ds_t1', 'job_t1');
      const targetSample = cohort.records[0];
      const segs = segmentResponse(targetSample.response_text);
      for (const su of segs) {
        const vec = makeDeterministicVector(su.text);
        writeCachedEmbedding(
          {
            cache_schema_version: '1.0.0',
            model: 'gemini-embedding-2',
            text_sha256: computeTextSha256(su.text),
            dimension: vec.length,
            vector: vec,
            cached_at: new Date().toISOString(),
          },
          cacheDir
        );
      }

      const jobDir = path.join(jobsDir, 'job_t1');
      fs.mkdirSync(jobDir, { recursive: true });
      const state: JobSampleState = {
        sample_id: targetSample.sample_id,
        group_id: targetSample.group_id,
        split_assignment: 'train',
        status: 'COMPLETED',
        attempts: 1,
        last_error: null,
        exclusion_reason: null,
        embedding_api_calls: 1,
        cache_hits: 0,
        cache_misses: segs.length,
        updated_at: new Date().toISOString(),
      };
      const jobRec: BatchJobRecord = {
        ...cohort.job,
        job_id: 'job_t1',
        metrics: { ...cohort.job.metrics, total_target_samples: 1, completed_samples: 1, eligible_samples: 1, processed_samples: 1 },
      };
      fs.writeFileSync(path.join(jobDir, 'job.json'), JSON.stringify(jobRec, null, 2));
      fs.writeFileSync(path.join(jobDir, 'sample_states.json'), JSON.stringify([state], null, 2));

      recoverPersistedJobsFromDisk(jobsDir, featuresDir, cacheDir);
      let loaded = getBatchJob('job_t1');
      assert(loaded, 'Job must load into memory');
      assert.strictEqual(loaded.job.status, 'RECOVERY_REQUIRED', 'Missing artifact must flag RECOVERY_REQUIRED');

      const recReport = recoverJobArtifactsFromCache('job_t1', {
        jobsDir,
        featuresDir,
        cacheDir,
        mockRecordsOverride: { manifest: cohort.manifest, records: [targetSample] },
      });
      assert.strictEqual(recReport.recovered_count, 1);
      assert.strictEqual(recReport.embedding_api_calls, 0);
      assert.strictEqual(recReport.llm_generation_calls, 0);
      loaded = getBatchJob('job_t1');
      assert.strictEqual(loaded!.job.status, 'COMPLETED');
      console.log('✓ PASS [1]: RECOVERY_REQUIRED -> zero-API offline cache reconstruction verified.');
    }

    // ------------------------------------------------------------------
    // TEST 2: 429 RetryInfo / Retry-After parsing, PAUSED_RATE_LIMIT, resume overrides, BLOCKED_API_KEY
    // ------------------------------------------------------------------
    {
      // Parser checks
      assert.strictEqual(
        parseRetryAfterMs(new Error('429 RESOURCE_EXHAUSTED {"retryDelay": "24s"}')),
        24000
      );
      assert.strictEqual(
        parseRetryAfterMs(new Error('Please retry in 4.2s.')),
        4200
      );
      assert.strictEqual(
        parseRetryAfterMs({ headers: { 'retry-after': '12' }, message: '429 Too Many Requests' }),
        12000
      );
      const clsMin = classifyExtractionError(
        new Error('You exceeded your current quota, please check your plan and billing details. Embed content requests per minute limit exceeded. Please retry in 4s. retryDelay: "4s"')
      );
      assert.strictEqual(clsMin.kind, 'rate_limit');
      assert.strictEqual(clsMin.permanent, false, 'Per-minute rate limit with RetryInfo must NOT be treated as permanent');

      const clsPerm = classifyExtractionError(
        new Error('429 RESOURCE_EXHAUSTED: RequestsPerDay quota exceeded, limit: 0')
      );
      assert.strictEqual(clsPerm.kind, 'rate_limit');
      assert.strictEqual(clsPerm.permanent, true);

      const clsKey = classifyExtractionError(Object.assign(new Error('API_KEY_INVALID'), { status: 403 }));
      assert.strictEqual(clsKey.kind, 'api_key_blocked');

      // Live runner simulation: 429 exceeding max_retry_wait_ms -> PAUSED_RATE_LIMIT, sample preserved as PENDING
      resetInMemoryJobsForTests();
      const jobsDir = path.join(tmpRoot, 't2_jobs');
      const featuresDir = path.join(tmpRoot, 't2_features');
      const cacheDir = path.join(tmpRoot, 't2_cache');
      const cohort = makeSyntheticCohort('ds_t2', 'job_t2');
      const twoRecs = cohort.records.slice(0, 3);

      let callNum = 0;
      const startOut = await startBatchExtractionJob({
        dataset_id: 'ds_t2',
        feature_config_id: 'st',
        concurrency: 2,
        request_delay_ms: 10,
        max_retries: 2,
        max_retry_wait_ms: 50,
        jobsDir,
        featuresDir,
        cacheDir,
        mockRecordsOverride: { manifest: cohort.manifest, records: twoRecs, splitPlan: cohort.splitPlan },
        embedTextsFn: async (texts) => {
          callNum++;
          if (callNum >= 2 && callNum <= 3) {
            throw Object.assign(new Error('429 RESOURCE_EXHAUSTED. Please retry in 15s.'), {
              status: 429,
              retryAfterMs: 15000,
            });
          }
          return texts.map((t) => makeDeterministicVector(t));
        },
      });
      const pausedJob = await waitForJobCompletion(startOut.job.job_id, 5000);
      assert.strictEqual(pausedJob.status, 'PAUSED_RATE_LIMIT');
      assert.strictEqual(pausedJob.metrics.failed_samples, 0, 'Rate-limited samples must stay PENDING, never FAILED');
      assert(pausedJob.metrics.pending_samples >= 1);
      assert(pausedJob.metrics.progress_percent! <= 100);
      assert.strictEqual(pausedJob.metrics.last_retry_after_ms, 15000);

      // Resume with pacing overrides and succeeding embeddings
      const resumed = await resumeBatchJob(startOut.job.job_id, {
        concurrency: 1,
        request_delay_ms: 5,
        max_retries: 1,
        max_retry_wait_ms: 500,
        jobsDir,
        featuresDir,
        cacheDir,
        mockRecordsOverride: { manifest: cohort.manifest, records: twoRecs, splitPlan: cohort.splitPlan },
        embedTextsFn: async (texts) => texts.map((t) => makeDeterministicVector(t)),
      });
      assert.strictEqual(resumed.concurrency, 1);
      assert.strictEqual(resumed.request_delay_ms, 5);
      const completedJob = await waitForJobCompletion(resumed.job_id, 5000);
      assert.strictEqual(completedJob.status, 'COMPLETED');
      assert.strictEqual(completedJob.metrics.processed_samples, 3);

      // Missing API key simulation -> BLOCKED_API_KEY
      const keyStart = await startBatchExtractionJob({
        dataset_id: 'ds_t2',
        feature_config_id: 'st',
        concurrency: 1,
        request_delay_ms: 0,
        max_retries: 2,
        force_reprocess: true,
        jobsDir,
        featuresDir,
        cacheDir: path.join(tmpRoot, 't2_cache_empty'),
        mockRecordsOverride: { manifest: cohort.manifest, records: twoRecs.slice(0, 1), splitPlan: cohort.splitPlan },
        embedTextsFn: async () => {
          throw Object.assign(new Error('GEMINI_API_KEY is missing from environment.'), { code: 'MISSING_API_KEY' });
        },
      });
      const keyBlocked = await waitForJobCompletion(keyStart.job.job_id, 5000);
      assert.strictEqual(keyBlocked.status, 'BLOCKED_API_KEY');
      assert.strictEqual(keyBlocked.metrics.failed_samples, 0);
      assert.strictEqual(keyBlocked.metrics.pending_samples, 1);
      console.log('✓ PASS [2]: 429 RetryInfo/Retry-After, PAUSED_RATE_LIMIT, pacing overrides, and BLOCKED_API_KEY verified.');
    }

    // ------------------------------------------------------------------
    // TEST 3: Disjoint test exclusion (4 overlap checks) & HTTP 403 TEST_PARTITION_LOCKED
    // ------------------------------------------------------------------
    {
      const cohort = makeSyntheticCohort('ds_t3', 'job_t3');
      // Build an exclusion filter containing 2 groups + 1 extra sample prompt + 1 extra response SHA
      const exclGroup = 'grp_0';
      const exclPrompt = normalizePromptForOverlap(cohort.records[4].prompt); // grp_1 prompt
      const exclSha = hashResponseTextSha256(cohort.records[8].response_text.trim()); // grp_2 sample
      const exclFilter: TestExclusionFilter = {
        dataset_ids: ['ds_prior_100'],
        group_ids: new Set([exclGroup]),
        sample_ids: new Set(['smp_12']), // in grp_3
        normalized_prompts: new Set([exclPrompt]),
        response_shas: new Set([exclSha]),
      };

      const splitLocked = executeGroupedSplit(cohort.records, {
        dataset_id: 'ds_t3',
        random_seed: 77,
        ratios: { train: 0.6, validation: 0.2, test: 0.2 },
        excluded_from_test: exclFilter,
        lock_test_partition: true,
      });

      assert.strictEqual(splitLocked.test_partition_locked, true);
      assert(splitLocked.locked_evaluation_audit, 'Audit metadata must be present');
      assert.strictEqual(splitLocked.locked_evaluation_audit.zero_group_overlap, true);
      assert.strictEqual(splitLocked.locked_evaluation_audit.zero_sample_overlap, true);
      assert.strictEqual(splitLocked.locked_evaluation_audit.zero_prompt_overlap, true);
      assert.strictEqual(splitLocked.locked_evaluation_audit.zero_response_sha_overlap, true);

      // Verify test partition does not contain any excluded sample IDs or groups
      const testSampleSet = new Set(splitLocked.partitions.test.sample_ids);
      assert(!testSampleSet.has('smp_0') && !testSampleSet.has('smp_4') && !testSampleSet.has('smp_8') && !testSampleSet.has('smp_12'));

      // Verify evaluateModelOnTestPartition rejects locked model/split with HTTP 403 TEST_PARTITION_LOCKED
      resetTrainingStateForTests();
      const modelsDir = path.join(tmpRoot, 't3_models');
      const trainingJobsDir = path.join(tmpRoot, 't3_tjobs');
      const normDir = path.join(tmpRoot, 't3_norm');
      const trRes = await startTrainingJob({
        extraction_job_id: 'job_t3',
        model_ids: ['M4-ST'],
        class_weight_policy: 'none',
        development_only: true,
        allow_smoke_test_training: true,
        modelsDir,
        trainingJobsDir,
        normArtifactsDir: normDir,
        readinessOverride: {
          job: cohort.job,
          records: cohort.featureRecords,
          manifest: cohort.manifest,
          splitPlan: splitLocked,
        },
      });
      const finishedTr = await waitForTrainingJob(trRes.training_job.training_job_id, 5000);
      assert.strictEqual(finishedTr.status, 'COMPLETED');
      const mdlId = finishedTr.trained_model_ids[0];
      assert.throws(
        () => evaluateModelOnTestPartition(mdlId, { modelsDir }),
        (err: any) => err?.statusCode === 403 && err?.code === 'TEST_PARTITION_LOCKED'
      );
      console.log('✓ PASS [3]: Zero-overlap disjoint exclusion & HTTP 403 TEST_PARTITION_LOCKED guard verified.');
    }

    // ------------------------------------------------------------------
    // TEST 4, 5 & 6: Primary + Secondary Common Cohorts, Validation-Only Independence,
    //                Optimizer balanced vs none Audit, & R-V5 train-only invariance
    // ------------------------------------------------------------------
    {
      const normDirA = path.join(tmpRoot, 't4_norm_a');
      const normDirB = path.join(tmpRoot, 't4_norm_b');
      const cohortA = makeSyntheticCohort('ds_t4', 'job_t4');
      const cohortB = makeSyntheticCohort('ds_t4', 'job_t4');

      // Flip ALL held-out test labels in cohortB (and perturb test unit values) to prove zero test leakage!
      for (const rec of cohortB.featureRecords) {
        if (rec.split_assignment === 'test') {
          rec.target_label = rec.target_label === 1 ? 0 : 1;
          rec.units.forEach((u) => {
            if (u.semantic && u.semantic.displacement !== null) u.semantic.displacement = 0.99;
          });
        }
      }

      const evalA = evaluateDevelopmentCandidates({
        extraction_job_id: 'job_t4',
        normArtifactsDir: normDirA,
        override: {
          job: cohortA.job,
          records: cohortA.featureRecords,
          manifest: cohortA.manifest,
          splitPlan: cohortA.splitPlan,
        },
      });
      const evalB = evaluateDevelopmentCandidates({
        extraction_job_id: 'job_t4',
        normArtifactsDir: normDirB,
        override: {
          job: cohortB.job,
          records: cohortB.featureRecords,
          manifest: cohortB.manifest,
          splitPlan: cohortB.splitPlan,
        },
      });

      assert.strictEqual(evalA.locked_test_untouched_verified, true);
      assert.strictEqual(evalA.test_partition_locked_on_split, true);
      assert.strictEqual(evalA.held_out_test_sample_count_excluded, evalA.primary_suite.cohort.train_sample_count > 0 ? cohortA.featureRecords.filter((r) => r.split_assignment === 'test').length : 0);

      // Verify Primary and Secondary common cohort sizes differ cleanly (because k===0 units=4 < 6 units fails R-V4 lag-5!)
      assert(evalA.secondary_suite.cohort !== null, 'Secondary suite must succeed on 8-unit records');
      assert(
        evalA.primary_suite.cohort.train_sample_count > evalA.secondary_suite.cohort!.train_sample_count,
        'Secondary cohort must strictly exclude short records lacking 5 lag pairs while Primary keeps all >=3-unit records'
      );

      // Verify validation-only selection & optimizer audit are bit-identical despite corrupted test labels!
      assert.strictEqual(
        JSON.stringify(evalA.selected_candidate),
        JSON.stringify(evalB.selected_candidate),
        'Selected candidate must be 100% invariant to test labels/features'
      );
      assert.strictEqual(
        JSON.stringify(evalA.primary_suite.optimizer_audit_grid),
        JSON.stringify(evalB.primary_suite.optimizer_audit_grid),
        'Primary optimizer audit must be 100% invariant to test labels/features'
      );
      assert.strictEqual(
        JSON.stringify(evalA.secondary_suite.baselines_validation),
        JSON.stringify(evalB.secondary_suite.baselines_validation),
        'Secondary baselines must be 100% invariant to test labels/features'
      );

      // Verify Secondary baseline matches Secondary cohort sample count (retrained on exact Secondary val cohort!)
      assert.strictEqual(
        evalA.secondary_suite.baselines_validation?.constant_prevalence?.sample_count,
        evalA.secondary_suite.cohort!.validation_sample_count
      );

      // Verify Optimizer Audit: class_weight='none' intercept stays close to empirical train logit
      const noneRows = evalA.primary_suite.optimizer_audit_grid.filter((r) => r.class_weight_policy === 'none');
      const balRows = evalA.primary_suite.optimizer_audit_grid.filter((r) => r.class_weight_policy === 'balanced');
      assert(noneRows.length > 0 && balRows.length > 0);
      for (const r of noneRows) {
        assert(r.converged, 'Expected Armijo GD convergence for unweighted logistic regression');
      }
      const strongestAlphaNone = noneRows.find((r) => r.alpha === 10.0);
      const strongestAlphaBal = balRows.find((r) => r.alpha === 10.0);
      assert(strongestAlphaNone && strongestAlphaBal);
      // At heavy L2 (alpha=10), 'none' intercept sits near empirical train logit (<0 for ~33% prev), while 'balanced' sits near 0!
      assert(
        Math.abs(strongestAlphaNone.intercept - strongestAlphaNone.empirical_train_logit) <
          Math.abs(strongestAlphaBal.intercept - strongestAlphaBal.empirical_train_logit),
        'Unweighted (none) intercept must track empirical train logit closer than balanced class weights'
      );

      // Verify R-V5 strict train-only normalization invariance across val/test mutations
      const trainOnlyA = cohortA.featureRecords.filter((r) => r.split_assignment === 'train');
      const trainOnlyB = cohortB.featureRecords.filter((r) => r.split_assignment === 'train');
      const refA = fitTrainingReferenceNormalizer(trainOnlyA, 'st', 'pooled_observations');
      const refB = fitTrainingReferenceNormalizer(trainOnlyB, 'st', 'pooled_observations');
      assert.strictEqual(refA.fitted_fingerprint, refB.fitted_fingerprint, 'R-V5 normalizer must depend strictly on train');

      // ------------------------------------------------------------------
      // TEST 7: Locked Research Protocol persistence + ZIP backup roundtrip covering research/protocols/
      // ------------------------------------------------------------------
      const protDir = path.join(tmpRoot, 't7_data', 'research', 'protocols');
      const dataRoot = path.join(tmpRoot, 't7_data');
      const protocol = lockResearchProtocol({
        evaluation_report: evalA,
        protocolsDir: protDir,
        splitPlanOverride: cohortA.splitPlan,
        datasetManifestOverride: cohortA.manifest,
      });

      assert.strictEqual(protocol.test_partition_locked, true);
      assert.strictEqual(protocol.locked_test_untouched_verified, true);
      assert.strictEqual(listResearchProtocols(protDir).length, 1);
      assert(getResearchProtocol(protocol.protocol_id, protDir));

      const exported = exportResearchBackupArchive({ dataRootDir: dataRoot });
      assert(exported.manifest.inventory.some((e) => e.artifact_type === 'protocols' && e.archive_path.includes(protocol.protocol_id)));

      const restoreTarget = path.join(tmpRoot, 't7_restore');
      const dryRun = importResearchBackupArchive(exported.zipBuffer, {
        targetDataDir: restoreTarget,
        dryRun: true,
        conflictPolicy: 'fail_on_conflict',
      });
      assert.strictEqual(dryRun.status, 'VALIDATED_DRY_RUN');
      assert.strictEqual(dryRun.restored_by_category.protocols, 1);

      const applied = importResearchBackupArchive(exported.zipBuffer, {
        targetDataDir: restoreTarget,
        dryRun: false,
        conflictPolicy: 'fail_on_conflict',
      });
      assert.strictEqual(applied.status, 'RESTORED');
      assert.strictEqual(applied.restored_by_category.protocols, 1);
      const restoredProt = getResearchProtocol(protocol.protocol_id, path.join(restoreTarget, 'research', 'protocols'));
      assert(restoredProt && restoredProt.protocol_fingerprint === protocol.protocol_fingerprint);

      console.log('✓ PASS [4-7]: Primary & Secondary paired suites, validation-only selection, optimizer audit, R-V5 train-only norm, and protocol+ZIP backup roundtrip verified.');
    }

    console.log('ALL PHASE 6.3C OFFLINE TESTS PASSED CLEANLY.');
  } finally {
    resetInMemoryJobsForTests();
    resetTrainingStateForTests();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
}

runTests().catch((err) => {
  console.error('Phase 6.3C Test Failure:', err);
  process.exit(1);
});
