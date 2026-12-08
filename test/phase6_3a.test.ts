/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3A Automated Offline Test Suite
 * Validates:
 * 1. Strict paired M4-ST vs M6-ST cohort alignment (identical train/val/test IDs, group counts, common_cohort_fingerprint)
 * 2. Paired comparison blocking guard when trained independently / mismatched cohorts / legacy missing fingerprint / mismatched policies
 * 3. Legacy Phase 6.2 artifact backward compatibility (artifacts without paired_cohort remain SHA-verified & valid)
 * 4. Unique-sample batch accounting (<= 100%, retries tracked separately, duplicate state deduplication, legacy COMPLETED+!eligible disk recovery)
 * 5. Terminal job status derivation (COMPLETED, COMPLETED_WITH_ERRORS, FAILED, PAUSED, CANCELLED)
 * 6. Mathematical Feature Diagnostics: descriptive stats, strict null preservation, near-constant detection, correlations
 * 7. Mathematical Feature Diagnostics: opposite-sign R_mismatch -> 1 & R_composite -> 2 saturation + 3-unit U_S ∈ {-1, +1} collapse
 * 8. Demo seed provenance correction (synthetic demo labels isolated from official benchmark annotation provenance)
 */

import assert from 'node:assert';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  transformHaluEvalRecordExpanded,
  transformRAGTruthRecord,
} from '../src/server/dataset/adapters.ts';
import type { CanonicalSampleRecord, DatasetManifest } from '../src/server/dataset/types.ts';
import { extractSampleFeatures } from '../src/server/features.ts';
import {
  computePairedM4M6Cohort,
  verifyPairedModelComparison,
} from '../src/server/ml/pairedComparison.ts';
import {
  loadTrainedModelArtifact,
  resetTrainingStateForTests,
  startTrainingJob,
  verifyModelArtifactIntegrity,
  waitForTrainingJob,
} from '../src/server/ml/trainer.ts';
import { computeFeatureDiagnostics } from '../src/server/research/diagnostics.ts';
import {
  buildPersistedFeatureRecord,
  PersistedFeatureRecord,
} from '../src/server/research/featureStore.ts';
import {
  BatchJobRecord,
  deriveTerminalJobStatus,
  getBatchJob,
  JobSampleState,
  recomputeJobMetrics,
  recoverPersistedJobsFromDisk,
  resetInMemoryJobsForTests,
  startBatchExtractionJob,
  waitForJobCompletion,
} from '../src/server/research/jobRunner.ts';
import { segmentResponse } from '../src/server/segmenter.ts';
import { extractStructuralDynamics } from '../src/server/signals/structural.ts';
import type { UnitSignals } from '../src/server/types.ts';

let totalTests = 0;
let passedTests = 0;
const testQueue: Array<{ name: string; fn: () => void | Promise<void> }> = [];

function test(name: string, fn: () => void | Promise<void>) {
  totalTests++;
  testQueue.push({ name, fn });
}

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeManifest(overrides?: Partial<DatasetManifest>): DatasetManifest {
  return {
    manifest_version: '1.2.0',
    dataset_id: 'ds_phase63a_test',
    name: 'Phase63A_Test_Cohort',
    origin_type: 'imported_benchmark',
    is_demo_synthetic: false,
    source_format: 'jsonl',
    file_checksum_sha256: 'deadbeef63a0',
    canonical_schema_version: '1.0.0',
    import_timestamp: '2026-12-05T00:00:00.000Z',
    statistics: {
      total_raw_records: 0,
      valid_records: 0,
      positive_count: 0,
      negative_count: 0,
      unknown_label_count: 0,
      excluded_count: 0,
      exclusion_reasons: {},
      duplicate_responses_count: 0,
      distinct_groups_count: 0,
      quality_flags_summary: {},
      domain_coverage: {},
      model_coverage: {},
      average_word_count: 0,
    },
    label_mapping_policy: 'test',
    grouping_policy: 'test',
    exclusion_policy: 'test',
    confidence_free_mode_supported: true,
    ...overrides,
  };
}

function buildPersistedFromText(params: {
  jobId: string;
  sampleId: string;
  groupId: string;
  split: 'train' | 'validation' | 'test';
  hallucinated: 0 | 1;
  responseText: string;
  forceAllNullRelational?: boolean;
}): PersistedFeatureRecord {
  const { jobId, sampleId, groupId, split, hallucinated, responseText, forceAllNullRelational } = params;
  const sentenceUnits = segmentResponse(responseText);
  const structuralValues = extractStructuralDynamics(sentenceUnits);

  const units: UnitSignals[] = sentenceUnits.map((su, idx) => {
    const semCosDist =
      idx === 0
        ? null
        : parseFloat((0.15 + ((idx * (hallucinated ? 0.37 : 0.19) + sampleId.length * 0.03) % 0.7)).toFixed(4));
    return {
      unit_index: su.unit_index,
      text: su.text,
      char_start: su.char_start,
      char_end: su.char_end,
      semantic:
        semCosDist === null
          ? null
          : {
              displacement: semCosDist,
              embedding_dimension: 768,
              source: 'gemini_embedding',
              model: 'gemini-embedding-001',
            },
      confidence: null,
      structural: structuralValues[idx] || null,
    };
  });

  const features = extractSampleFeatures(sampleId, units, {
    preferred_config: 'st',
    lambda: 1.0,
  });

  const record: CanonicalSampleRecord = {
    sample_id: sampleId,
    source_record_id: sampleId,
    group_id: groupId,
    prompt: `Prompt for ${groupId}`,
    response_text: responseText,
    hallucinated,
    dataset_id: 'ds_phase63a_test',
    origin_type: 'imported_benchmark_record',
    label_source: 'RAGTruth test fixture',
    label_definition: 'Binary label',
    label_category: 'benchmark_hallucination',
    quality_flags: [],
  };

  const manifest = makeManifest();
  const persisted = buildPersistedFeatureRecord({
    job_id: jobId,
    record,
    manifest,
    split_assignment: split,
    config_id: 'st',
    embedding_model: 'gemini-embedding-001',
    units,
    features,
  });

  if (forceAllNullRelational) {
    // Simulate a record valid for marginal M4-ST (B populated) but with missing relational transitions (R null)
    const rObj = persisted.features.R as unknown as Record<string, unknown>;
    for (const k of [
      'R_mismatch_mean',
      'R_mismatch_median',
      'R_mismatch_q90',
      'R_mismatch_max',
      'R_directional_conflict_mean',
      'R_directional_conflict_q90',
      'R_directional_conflict_rate',
      'R_composite_mean',
      'R_composite_median',
      'R_composite_q90',
      'R_composite_max',
    ]) {
      rObj[k] = null;
      if (k in persisted.predictors_R) {
        persisted.predictors_R[k] = null;
        persisted.missing_value_mask[k] = true;
      }
    }
    persisted.features.R.relational_available = false;
    persisted.eligibility.active_config_eligible = true;
    persisted.eligibility.st_eligible = true;
    persisted.eligibility.exclusion_reason = null;
  }

  return persisted;
}

function makeDummyBatchJob(records: PersistedFeatureRecord[], splitFp: string): BatchJobRecord {
  const manifest = makeManifest();
  return {
    job_id: records[0]?.job_id || 'job_phase63a_dummy',
    job_signature: 'sig_63a_dummy',
    dataset_id: manifest.dataset_id,
    dataset_name: manifest.name,
    split_id: 'split_63a_dummy',
    split_fingerprint: splitFp,
    feature_config_id: 'st',
    embedding_model: 'gemini-embedding-001',
    relational_lambda: 1.0,
    is_demo_dataset: false,
    allow_demo_dataset: false,
    pilot_limit: records.length,
    pilot_seed: 42,
    concurrency: 1,
    request_delay_ms: 0,
    max_retries: 1,
    status: 'COMPLETED',
    created_at: '2026-12-05T00:00:00.000Z',
    started_at: '2026-12-05T00:00:01.000Z',
    finished_at: '2026-12-05T00:00:05.000Z',
    updated_at: '2026-12-05T00:00:05.000Z',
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
      progress_percent: 100,
      retry_attempts_total: 0,
      reconciled_outcome_sum: records.length,
      estimated_embedding_calls: 0,
      estimated_units: 0,
      embedding_api_calls: 0,
      cache_hits: 0,
      cache_misses: 0,
      units_embedded: 0,
      retries_executed: 0,
      llm_generation_calls: 0,
    },
  };
}

function buildPairedMismatchCohort(): {
  job: BatchJobRecord;
  manifest: DatasetManifest;
  records: PersistedFeatureRecord[];
} {
  const records: PersistedFeatureRecord[] = [];
  const manifest = makeManifest();
  const jobId = 'job_phase63a_paired';
  // 26 train, 6 val, 6 test across distinct groups; first 2 train samples qualify for M4 only (B complete, R null)
  const specs: Array<{ count: number; split: 'train' | 'validation' | 'test'; grpPrefix: string }> = [
    { count: 26, split: 'train', grpPrefix: 'grp_tr' },
    { count: 6, split: 'validation', grpPrefix: 'grp_va' },
    { count: 6, split: 'test', grpPrefix: 'grp_te' },
  ];

  for (const sp of specs) {
    for (let i = 0; i < sp.count; i++) {
      const h: 0 | 1 = i % 2 === 0 ? 1 : 0;
      const isM4Only = sp.split === 'train' && i < 2;
      const txt = h
        ? `Claim alpha states plain facts cleanly. However Paris 2024 adds 12 metrics inside claim case ${i} here. Concluding Geneva Summit 2025 Berlin 1998 notes notes repeated numbers 42 and 99 today.`
        : `Grounded opening statement stands plainly here. Second sentence cites Paris 2015 and ${i + 1} concisely today. Third sentence adds Geneva 2024 Tokyo 2020 facts facts with 88 numbers 77 today.`;
      records.push(
        buildPersistedFromText({
          jobId,
          sampleId: `${sp.split}_smp_${i}`,
          groupId: `${sp.grpPrefix}_${Math.floor(i / 2)}`,
          split: sp.split,
          hallucinated: h,
          responseText: txt,
          forceAllNullRelational: isM4Only,
        })
      );
    }
  }

  return {
    job: makeDummyBatchJob(records, 'fp_phase63a_split_001'),
    manifest,
    records,
  };
}

// ---------------------------------------------------------------------------
// 1. Strict Paired M4-ST vs M6-ST Training & Cohort Fingerprint Alignment
// ---------------------------------------------------------------------------
test('Paired M4-ST vs M6-ST aligns exact common cohort and verifies comparison', async () => {
  const tmpRoot = makeTempDir('p63a_paired_');
  const modelsDir = path.join(tmpRoot, 'models');
  const trainingJobsDir = path.join(tmpRoot, 'training_jobs');
  const featuresDir = path.join(tmpRoot, 'features');
  resetTrainingStateForTests();

  try {
    const { job, manifest, records } = buildPairedMismatchCohort();

    const cohortPlan = computePairedM4M6Cohort({
      records,
      configId: 'st',
      missingPolicy: 'strict_complete_case',
      splitFingerprint: job.split_fingerprint,
    });
    assert.strictEqual(cohortPlan.eligible_m4_count, 38);
    assert.strictEqual(cohortPlan.eligible_m6_count, 36);
    assert.strictEqual(cohortPlan.common_count, 36);
    assert.strictEqual(cohortPlan.m4_only_excluded_sample_ids.length, 2);
    assert.strictEqual(cohortPlan.naturally_identical, false);
    assert.match(cohortPlan.common_cohort_fingerprint, /^[a-f0-9]{64}$/);

    const { training_job } = await startTrainingJob({
      extraction_job_id: job.job_id,
      model_ids: ['M4-ST', 'M6-ST'],
      class_weight_policy: 'balanced',
      paired_comparison_mode: 'strict_common_cohort',
      allow_smoke_test_training: true,
      force_retrain: true,
      modelsDir,
      trainingJobsDir,
      featuresDir,
      readinessOverride: { job, records, manifest },
    });

    const finished = await waitForTrainingJob(training_job.training_job_id);
    assert.strictEqual(finished.status, 'COMPLETED');
    assert.ok(finished.paired_m4_m6_verification);
    assert.strictEqual(finished.paired_m4_m6_verification!.verified, true);
    assert.strictEqual(finished.paired_m4_m6_verification!.comparative_conclusions_allowed, true);
    assert.strictEqual(
      finished.paired_m4_m6_verification!.common_cohort_fingerprint,
      cohortPlan.common_cohort_fingerprint
    );

    const m4Id = finished.paired_m4_m6_verification!.m4_model_id!;
    const m6Id = finished.paired_m4_m6_verification!.m6_model_id!;
    const m4Art = loadTrainedModelArtifact(m4Id, modelsDir)!;
    const m6Art = loadTrainedModelArtifact(m6Id, modelsDir)!;

    assert.strictEqual(verifyModelArtifactIntegrity(m4Art), true);
    assert.strictEqual(verifyModelArtifactIntegrity(m6Art), true);
    assert.deepStrictEqual(m4Art.training_sample_ids, m6Art.training_sample_ids);
    assert.strictEqual(m4Art.training_sample_ids.length, 24);
    assert.strictEqual(m6Art.training_sample_ids.length, 24);
    assert.deepStrictEqual(m4Art.validation_sample_ids, m6Art.validation_sample_ids);
    assert.deepStrictEqual(m4Art.test_sample_ids, m6Art.test_sample_ids);

    const cmp = verifyPairedModelComparison(m4Art, m6Art);
    assert.strictEqual(cmp.status, 'COMPARISON_VERIFIED');
    assert.ok(cmp.delta_validation !== null);
  } finally {
    resetTrainingStateForTests();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 2. Paired Comparison Blocking Guard & Policy/Exploratory Mismatches
// ---------------------------------------------------------------------------
test('Independent / mismatched M4 & M6 comparisons are explicitly blocked with null deltas', async () => {
  const tmpRoot = makeTempDir('p63a_blocked_');
  const modelsDir = path.join(tmpRoot, 'models');
  const trainingJobsDir = path.join(tmpRoot, 'training_jobs');
  const featuresDir = path.join(tmpRoot, 'features');
  resetTrainingStateForTests();

  try {
    const { job, manifest, records } = buildPairedMismatchCohort();

    // Independent mode retains M4-only rows on M4 (26 train) vs M6 (24 train)
    const { training_job } = await startTrainingJob({
      extraction_job_id: job.job_id,
      model_ids: ['M4-ST', 'M6-ST'],
      class_weight_policy: 'balanced',
      paired_comparison_mode: 'independent',
      allow_smoke_test_training: true,
      force_retrain: true,
      modelsDir,
      trainingJobsDir,
      featuresDir,
      readinessOverride: { job, records, manifest },
    });

    const finished = await waitForTrainingJob(training_job.training_job_id);
    assert.strictEqual(finished.status, 'COMPLETED');
    assert.ok(finished.paired_m4_m6_verification);
    assert.strictEqual(finished.paired_m4_m6_verification!.verified, false);
    assert.strictEqual(finished.paired_m4_m6_verification!.comparative_conclusions_allowed, false);
    assert.strictEqual(finished.paired_m4_m6_verification!.identical_train_ids, false);

    const m4Art = loadTrainedModelArtifact(finished.paired_m4_m6_verification!.m4_model_id!, modelsDir)!;
    const m6Art = loadTrainedModelArtifact(finished.paired_m4_m6_verification!.m6_model_id!, modelsDir)!;
    const cmp = verifyPairedModelComparison(m4Art, m6Art);
    assert.strictEqual(cmp.status, 'COMPARISON_BLOCKED');
    assert.strictEqual(cmp.delta_validation, null);
    assert.strictEqual(cmp.delta_test, null);
    assert.strictEqual(cmp.checks.identical_train_ids, false);
    assert.strictEqual(cmp.sample_counts.m4_train, 26);
    assert.strictEqual(cmp.sample_counts.m6_train, 24);
  } finally {
    resetTrainingStateForTests();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 3. Backward Compatibility for Legacy Phase 6.2 Artifacts (No paired_cohort)
// ---------------------------------------------------------------------------
test('Legacy Phase 6.2 artifacts without paired_cohort preserve SHA integrity while failing strict comparison check', async () => {
  const tmpRoot = makeTempDir('p63a_legacy_');
  const modelsDir = path.join(tmpRoot, 'models');
  const trainingJobsDir = path.join(tmpRoot, 'training_jobs');
  const featuresDir = path.join(tmpRoot, 'features');
  resetTrainingStateForTests();

  try {
    const { job, manifest, records } = buildPairedMismatchCohort();
    const { training_job } = await startTrainingJob({
      extraction_job_id: job.job_id,
      model_ids: ['M4-ST', 'M6-ST'],
      paired_comparison_mode: 'independent',
      allow_smoke_test_training: true,
      force_retrain: true,
      modelsDir,
      trainingJobsDir,
      featuresDir,
      readinessOverride: { job, records, manifest },
    });
    const finished = await waitForTrainingJob(training_job.training_job_id);
    const m4 = loadTrainedModelArtifact(finished.paired_m4_m6_verification!.m4_model_id!, modelsDir)!;
    const m6 = loadTrainedModelArtifact(finished.paired_m4_m6_verification!.m6_model_id!, modelsDir)!;

    // Independent mode intentionally omits paired_cohort just like Phase 6.2 exploratory artifacts
    assert.strictEqual(m4.paired_cohort, undefined);
    assert.strictEqual(m6.paired_cohort, undefined);
    assert.strictEqual(verifyModelArtifactIntegrity(m4), true);
    assert.strictEqual(verifyModelArtifactIntegrity(m6), true);

    const cmp = verifyPairedModelComparison(m4, m6);
    assert.strictEqual(cmp.status, 'COMPARISON_BLOCKED');
    assert.strictEqual(cmp.checks.common_cohort_fingerprint_matched, false);
  } finally {
    resetTrainingStateForTests();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 4. Unique-Sample Batch Accounting, Retry Separation & Legacy Recovery
// ---------------------------------------------------------------------------
test('Batch extraction tracks unique sample IDs (<=100%), separates retries, and reconciles legacy COMPLETED+ineligible states', async () => {
  const tmpRoot = makeTempDir('p63a_batch_');
  const jobsDir = path.join(tmpRoot, 'jobs');
  const featuresDir = path.join(tmpRoot, 'features');
  const cacheDir = path.join(tmpRoot, 'cache');
  resetInMemoryJobsForTests();

  try {
    const manifest = makeManifest({ dataset_id: 'ds_batch_63a' });
    const records: CanonicalSampleRecord[] = [
      {
        sample_id: 's1',
        source_record_id: 's1',
        group_id: 'g1',
        response_text: 'Sentence one explains core facts clearly today. Sentence two cites Paris Accord 2015 and 42 metrics. Sentence three wraps up with clear summary summary points.',
        hallucinated: 0,
        dataset_id: 'ds_batch_63a',
        origin_type: 'imported_benchmark_record',
        label_source: 'test',
        label_definition: 'test',
        label_category: 'benchmark_hallucination',
        quality_flags: [],
      },
      {
        sample_id: 's2_short',
        source_record_id: 's2_short',
        group_id: 'g2',
        response_text: 'Only two sentences exist right here. That is strictly below three units.',
        hallucinated: 1,
        dataset_id: 'ds_batch_63a',
        origin_type: 'imported_benchmark_record',
        label_source: 'test',
        label_definition: 'test',
        label_category: 'benchmark_hallucination',
        quality_flags: [],
      },
      {
        sample_id: 's3_fail',
        source_record_id: 's3_fail',
        group_id: 'g3',
        response_text: 'Alpha fails embeddings persistently right now. Beta triggers Paris 2024 retries cleanly. Gamma ends the error test today.',
        hallucinated: 1,
        dataset_id: 'ds_batch_63a',
        origin_type: 'imported_benchmark_record',
        label_source: 'test',
        label_definition: 'test',
        label_category: 'benchmark_hallucination',
        quality_flags: [],
      },
      // Duplicate sample_id should be deduplicated to 3 total unique target samples
      {
        sample_id: 's1',
        source_record_id: 's1',
        group_id: 'g1',
        response_text: 'Sentence one explains core facts clearly today. Sentence two cites Paris Accord 2015 and 42 metrics. Sentence three wraps up with clear summary summary points.',
        hallucinated: 0,
        dataset_id: 'ds_batch_63a',
        origin_type: 'imported_benchmark_record',
        label_source: 'test',
        label_definition: 'test',
        label_category: 'benchmark_hallucination',
        quality_flags: [],
      },
    ];

    let s1Calls = 0;
    const { job } = await startBatchExtractionJob({
      dataset_id: 'ds_batch_63a',
      feature_config_id: 'st',
      pilot_limit: 10,
      concurrency: 1,
      request_delay_ms: 0,
      max_retries: 1,
      jobsDir,
      featuresDir,
      cacheDir,
      mockRecordsOverride: { manifest, records },
      embedTextsFn: async (texts) => {
        if (texts[0].includes('Alpha fails embeddings')) {
          throw new Error('503 UNAVAILABLE simulated persistent transient error');
        }
        if (texts[0].includes('Sentence one') && s1Calls++ === 0) {
          throw new Error('503 UNAVAILABLE simulated first attempt failure');
        }
        return texts.map((t, i) => [Math.cos(i + t.length), Math.sin(i + 1), 0.5]);
      },
    });

    const done = await waitForJobCompletion(job.job_id);
    assert.strictEqual(done.status, 'COMPLETED_WITH_ERRORS');
    assert.strictEqual(done.metrics.total_target_samples, 3);
    assert.strictEqual(done.metrics.eligible_samples, 1);
    assert.strictEqual(done.metrics.ineligible_samples, 1);
    assert.strictEqual(done.metrics.failed_samples, 1);
    assert.strictEqual(done.metrics.pending_samples, 0);
    assert.strictEqual(done.metrics.processed_samples, 3);
    assert.strictEqual(done.metrics.progress_percent, 100);
    assert.ok((done.metrics.retry_attempts_total ?? 0) >= 2);
    assert.strictEqual(
      done.metrics.eligible_samples +
        done.metrics.ineligible_samples +
        done.metrics.failed_samples +
        done.metrics.skipped_samples +
        done.metrics.pending_samples,
      done.metrics.total_target_samples
    );

    // Simulate corrupt legacy 104/100 disk state: mark s2_short as COMPLETED even though persisted record is ineligible, + duplicate state row
    const statesPath = path.join(jobsDir, done.job_id, 'sample_states.json');
    const rawStates = JSON.parse(fs.readFileSync(statesPath, 'utf8')) as JobSampleState[];
    const shortSt = rawStates.find((s) => s.sample_id === 's2_short')!;
    shortSt.status = 'COMPLETED';
    rawStates.push({ ...shortSt });
    fs.writeFileSync(statesPath, JSON.stringify(rawStates, null, 2), 'utf8');

    resetInMemoryJobsForTests();
    const loaded = recoverPersistedJobsFromDisk(jobsDir, featuresDir);
    assert.strictEqual(loaded, 1);

    const recovered = getBatchJob(done.job_id)!;
    assert.strictEqual(recovered.sample_states.length, 3);
    assert.strictEqual(recovered.job.metrics.processed_samples, 3);
    assert.strictEqual(recovered.job.metrics.completed_samples, 1);
    assert.strictEqual(recovered.job.metrics.eligible_samples, 1);
    assert.strictEqual(recovered.job.metrics.ineligible_samples, 1);
    assert.strictEqual(recovered.job.metrics.failed_samples, 1);
    assert.strictEqual(recovered.job.metrics.progress_percent, 100);
  } finally {
    resetInMemoryJobsForTests();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 5. Terminal Job Status Derivation Invariants
// ---------------------------------------------------------------------------
test('deriveTerminalJobStatus resolves COMPLETED, COMPLETED_WITH_ERRORS, FAILED, PAUSED, and CANCELLED cleanly', () => {
  const base = makeDummyBatchJob([], 'fp_status');
  base.metrics.total_target_samples = 10;

  base.metrics.completed_samples = 8;
  base.metrics.ineligible_samples = 2;
  base.metrics.failed_samples = 0;
  base.metrics.pending_samples = 0;
  assert.strictEqual(deriveTerminalJobStatus(base), 'COMPLETED');

  base.metrics.failed_samples = 1;
  assert.strictEqual(deriveTerminalJobStatus(base), 'COMPLETED_WITH_ERRORS');

  base.metrics.completed_samples = 0;
  base.metrics.ineligible_samples = 0;
  base.metrics.failed_samples = 10;
  assert.strictEqual(deriveTerminalJobStatus(base), 'FAILED');

  base.metrics.pending_samples = 2;
  assert.strictEqual(deriveTerminalJobStatus(base), 'PAUSED');
  assert.strictEqual(deriveTerminalJobStatus(base, { cancelRequested: true }), 'CANCELLED');

  // Direct recomputeJobMetrics clamp check
  const rec = buildPersistedFromText({
    jobId: 'j_clamp',
    sampleId: 'smp_c',
    groupId: 'grp_c',
    split: 'train',
    hallucinated: 0,
    responseText: 'First. Second. Third.',
  });
  const states: JobSampleState[] = [
    {
      sample_id: 'smp_c',
      group_id: 'grp_c',
      split_assignment: 'train',
      status: 'COMPLETED',
      attempts: 4,
      last_error: null,
      exclusion_reason: null,
      embedding_api_calls: 1,
      cache_hits: 0,
      cache_misses: 3,
      updated_at: new Date().toISOString(),
    },
  ];
  recomputeJobMetrics(base, states, new Map([[rec.sample_id, rec]]));
  assert.strictEqual(base.metrics.progress_percent, 100);
  assert.strictEqual(base.metrics.processed_samples, 1);
  assert.strictEqual(base.metrics.retry_attempts_total, 3);
});

// ---------------------------------------------------------------------------
// 6. Feature Diagnostics: Distributions, Null Preservation & Correlations
// ---------------------------------------------------------------------------
test('computeFeatureDiagnostics preserves nulls, computes quantiles/variance/correlations, and flags near-constant predictors', () => {
  const recs: PersistedFeatureRecord[] = [];
  for (let i = 0; i < 8; i++) {
    const h: 0 | 1 = i % 2 === 0 ? 1 : 0;
    const text =
      i === 0
        ? 'Short alpha sentence here. Only two units exist here.' // 2 units -> R missing (null), must NOT coerce to 0
        : h === 1
        ? `Longer hallucinated narrative step opens cleanly here. Geneva Report 2024 shifts abruptly with ${10 + i} numbers numbers. Tokyo Summit 1998 switches topic completely again. Final fourth claim concludes cleanly today.`
        : `Compact grounded statement opens cleanly here. Second balanced clause cites London 2012 metrics concisely. Closing third sentence summarizes facts facts neatly. Fourth sentence aligns smoothly today.`;

    const r = buildPersistedFromText({
      jobId: 'job_diag_stats',
      sampleId: `diag_${i}`,
      groupId: `grp_${i}`,
      split: i < 4 ? 'train' : i < 6 ? 'validation' : 'test',
      hallucinated: h,
      responseText: text,
    });
    // Force one constant feature across all non-missing records to test near-constant detection
    if (r.eligibility.active_config_eligible && r.features.B.B_semantic_min !== null) {
      r.features.R.R_directional_conflict_rate = 1.0;
    }
    recs.push(r);
  }

  const report = computeFeatureDiagnostics({
    job: makeDummyBatchJob(recs, 'fp_diag'),
    records: recs,
    eligibleOnly: false,
  });

  assert.strictEqual(report.cohort_summary.total_persisted_records, 8);
  assert.strictEqual(report.cohort_summary.eligible_records, 7);
  assert.strictEqual(report.cohort_summary.ineligible_records, 1);

  const rMismatchMed = report.features.find((f) => f.feature_name === 'R_mismatch_median')!;
  // Must reflect 1 missing record out of 8 (12.5%) rather than coercing null to 0
  assert.strictEqual(rMismatchMed.overall.missing_count, 1);
  assert.strictEqual(rMismatchMed.overall.count, 7);
  assert.strictEqual(rMismatchMed.overall.missing_pct, 12.5);
  assert.ok(rMismatchMed.overall.variance !== null && rMismatchMed.overall.std !== null);
  assert.ok(rMismatchMed.overall.q10 !== null && rMismatchMed.overall.q90 !== null);
  assert.ok(rMismatchMed.corr_with_word_count === null || Math.abs(rMismatchMed.corr_with_word_count) <= 1.0);

  const dirRateEntry = report.features.find((f) => f.feature_name === 'R_directional_conflict_rate')!;
  assert.strictEqual(dirRateEntry.overall.near_constant, true);
  assert.ok(report.near_constant_features.some((n) => n.feature_name === 'R_directional_conflict_rate'));
  assert.strictEqual(report.correlation_matrix.feature_names.length, 21);
});

// ---------------------------------------------------------------------------
// 7. Feature Diagnostics: Opposite-Sign Saturation & 3-Sentence Collapse
// ---------------------------------------------------------------------------
test('computeFeatureDiagnostics detects opposite-sign R_mismatch -> 1 saturation and 3-sentence U_S ∈ {-1, +1} collapse', () => {
  const recs: PersistedFeatureRecord[] = [];
  for (let i = 0; i < 6; i++) {
    // 3 sentences => 2 transitions with 3 strictly distinct structural scores (high -> medium -> low)
    // paired with semantic displacements (low -> high) to induce opposite-sign U_S vs U_T
    const text = `Geneva Report 2024 Berlin 2025 Paris Summit 2026 with 12 and 34 and 56 repeated repeated technical values case ${i} opens here. Middle clause cites Rome 2021 once concisely. Short plain concluding sentence ends cleanly today.`;
    const unitsBase = segmentResponse(text);
    const structVals = extractStructuralDynamics(unitsBase);

    const units: UnitSignals[] = unitsBase.map((su, idx) => ({
      unit_index: su.unit_index,
      text: su.text,
      char_start: su.char_start,
      char_end: su.char_end,
      semantic:
        idx === 0
          ? null
          : {
              displacement: idx === 1 ? 0.15 : 0.75, // S_1 < S_2 => U_S = [-1, +1] while U_T decreases (+ -> -)
              embedding_dimension: 768,
              source: 'gemini_embedding',
              model: 'gemini-embedding-001',
            },
      confidence: null,
      structural: structVals[idx] || null,
    }));

    const features = extractSampleFeatures(`sat_${i}`, units, { preferred_config: 'st', lambda: 1.0 });
    const record: CanonicalSampleRecord = {
      sample_id: `sat_${i}`,
      source_record_id: `sat_${i}`,
      group_id: `grp_sat_${i}`,
      response_text: text,
      hallucinated: i % 2 === 0 ? 1 : 0,
      dataset_id: 'ds_sat',
      origin_type: 'imported_benchmark_record',
      label_source: 'test',
      label_definition: 'test',
      label_category: 'benchmark_hallucination',
      quality_flags: [],
    };
    recs.push(
      buildPersistedFeatureRecord({
        job_id: 'job_sat',
        record,
        manifest: makeManifest({ dataset_id: 'ds_sat' }),
        split_assignment: 'train',
        config_id: 'st',
        embedding_model: 'gemini-embedding-001',
        units,
        features,
      })
    );
  }

  const report = computeFeatureDiagnostics({
    job: makeDummyBatchJob(recs, 'fp_sat'),
    records: recs,
    eligibleOnly: true,
  });

  assert.strictEqual(report.short_response_analysis.three_unit_two_transition_degenerate_count, 6);
  assert.strictEqual(report.short_response_analysis.three_unit_exact_pm_one_u_s_count, 6);
  assert.ok(report.saturation_analysis.unit_level_transitions.opposite_sign_u_s_u_t_count > 0);
  assert.ok(
    (report.saturation_analysis.unit_level_transitions.opposite_sign_with_r_value_ge_0_99_pct ?? 0) === 100
  );
  const satMax = report.saturation_analysis.summary_level_mismatch.find(
    (m) => m.feature_name === 'R_mismatch_max'
  )!;
  assert.ok((satMax.threshold_high_pct ?? 0) > 0);
});

// ---------------------------------------------------------------------------
// 8. Demo Provenance Correction (Synthetic Demo Isolation)
// ---------------------------------------------------------------------------
test('Demo seed adapters never claim official benchmark annotation provenance while real imports preserve it', () => {
  const haluPairedRaw = {
    ID: 'demo_halu_1',
    question: 'What is the capital of Mars?',
    right_answer: 'Mars is a planet without a sovereign country capital.',
    hallucinated_answer: 'The capital city of Mars is Olympus Prime established in 1998.',
  };

  const demoHalu = transformHaluEvalRecordExpanded(haluPairedRaw, 0, {
    origin_type: 'demo_seed_dataset',
  });
  assert.strictEqual(demoHalu.records.length, 2);
  for (const r of demoHalu.records) {
    assert.strictEqual(r.origin_type, 'demo_seed_dataset');
    assert.strictEqual(r.label_category, 'synthetic_demo_label');
    assert.ok(!r.label_source.toLowerCase().includes('official benchmark annotation'));
    assert.ok(r.label_source.toLowerCase().includes('synthetic demo'));
  }

  const realHalu = transformHaluEvalRecordExpanded(haluPairedRaw, 0, {
    origin_type: 'imported_benchmark_record',
  });
  assert.ok(realHalu.records[0].label_source.includes('HaluEval paired qa benchmark (RUCAIBox/HaluEval)'));

  const ragRaw = {
    id: 'demo_rag_1',
    response: 'Sentence one. Sentence two. Sentence three.',
    labels: [{ label_type: 'Evident Conflict', start: 0, end: 12, text: 'Sentence one' }],
  };
  const demoRag = transformRAGTruthRecord(ragRaw, 0, {
    origin_type: 'demo_seed_dataset',
  });
  assert.ok(demoRag.record);
  assert.strictEqual(demoRag.record!.label_category, 'synthetic_demo_label');
  assert.ok(!demoRag.record!.label_source.includes('ParticleMedia/RAGTruth'));
  assert.ok(demoRag.record!.label_source.toLowerCase().includes('synthetic demo'));
});

async function runAll() {
  console.log('\n--- Running CrossSignal Phase 6.3A Test Suite ---');
  for (const t of testQueue) {
    try {
      await t.fn();
      passedTests++;
      console.log(`  ✓ ${t.name}`);
    } catch (err) {
      console.error(`  ✗ ${t.name}`);
      console.error(err);
      process.exitCode = 1;
    }
  }
  console.log(`Phase 6.3A Summary: ${passedTests}/${totalTests} tests passed`);
  if (passedTests !== totalTests) {
    process.exit(1);
  }
}

runAll();
