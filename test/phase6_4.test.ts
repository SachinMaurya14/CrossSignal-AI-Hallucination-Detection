/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.4 Automated Offline Test Suite
 * Validates strictly offline (0 real LLM/API calls):
 * 1. Grouped paired bootstrap determinism, finite 95% CIs, and insufficient-group guard
 * 2. Alignment permutation control LOCKED_TEST_VIOLATION guard against test-split leakage
 * 3. Paired bootstrap + within-response T_t alignment permutation execution on dev records
 * 4. Dynamic research results summary invariants (coverage reconciliation, locked test intact, zero NaN)
 * 5. Offline benchmark demo samples (strictly non-test, balanced labels, 0-API detector inference)
 */

import assert from 'node:assert';
import type { CanonicalSampleRecord, DatasetManifest } from '../src/server/dataset/types.ts';
import { extractSampleFeatures } from '../src/server/features.ts';
import {
  computeGroupedPairedBootstrap,
  computePairedDevUncertaintyAndPermutationControls,
} from '../src/server/ml/pairedStatistics.ts';
import { predictWithModelId } from '../src/server/ml/predictor.ts';
import { listTrainedModels } from '../src/server/ml/trainer.ts';
import {
  buildPersistedFeatureRecord,
  PersistedFeatureRecord,
} from '../src/server/research/featureStore.ts';
import {
  buildResearchResultsSummary,
  getOfflineDemoSamples,
} from '../src/server/research/resultsSummary.ts';
import { extractSignalsFromResponse } from '../src/server/signals/index.ts';
import type { UnitSignals } from '../src/server/types.ts';

let passed = 0;

function makeSyntheticUnits(sampleIdx: number, positive: boolean): UnitSignals[] {
  const count = 4;
  const units: UnitSignals[] = [];
  for (let t = 0; t < count; t++) {
    const sem =
      t === 0
        ? null
        : positive
        ? 0.22 + 0.13 * t + 0.03 * ((t + sampleIdx) % 3)
        : 0.08 + 0.07 * t + 0.015 * ((t + sampleIdx) % 3);
    const words = positive
      ? 8 + t * 5 + (sampleIdx % 3)
      : 10 + t * 3 + ((sampleIdx + t) % 2);
    units.push({
      unit_index: t,
      text: `Sentence ${t + 1} for sample ${sampleIdx}.`,
      semantic: {
        displacement: sem,
        embedding_dimension: 768,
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
        alignment_coverage: null,
        alignment_method: 'none',
        confidence_available: false,
        unavailable_reason: 'no_logprobs',
      },
      structural: {
        char_count: words * 6,
        word_count: words,
        numeric_token_density: positive ? 0.05 * t : 0.01 * t,
        entity_like_density: 0.1,
        vocabulary_repetition: 0.1,
        punctuation_density: 0.05,
        raw_metric_composite: parseFloat((words / 20 + (positive ? t * 0.15 : t * 0.04)).toFixed(4)),
      },
    });
  }
  return units;
}

const TEST_MANIFEST: DatasetManifest = {
  manifest_version: '1.0.0',
  dataset_id: 'ds_p64_test',
  name: 'Phase 6.4 Synthetic Cohort',
  origin_type: 'imported_benchmark',
  is_demo_synthetic: false,
  source_format: 'jsonl',
  file_checksum_sha256: '0'.repeat(64),
  canonical_schema_version: '1.0.0',
  import_timestamp: new Date().toISOString(),
  statistics: {
    total_raw_records: 16,
    valid_records: 16,
    positive_count: 8,
    negative_count: 8,
    unknown_label_count: 0,
    excluded_count: 0,
    exclusion_reasons: {},
    duplicate_responses_count: 0,
    distinct_groups_count: 7,
    quality_flags_summary: {},
    domain_coverage: {},
    model_coverage: {},
    average_word_count: 14,
  },
  label_mapping_policy: 'H=1/0',
  grouping_policy: 'group_id',
  exclusion_policy: 'none',
  confidence_free_mode_supported: true,
};

function makeDevFeatureRecord(
  idx: number,
  groupIdx: number,
  split: 'train' | 'validation' | 'test',
  positive: boolean
): PersistedFeatureRecord {
  const sampleId = `p64_rec_${idx}`;
  const units = makeSyntheticUnits(idx, positive);
  const responseText = units.map((u) => u.text).join(' ');
  const features = extractSampleFeatures(sampleId, units, {
    preferred_config: 'st',
    lambda: 1.0,
  });
  const record: CanonicalSampleRecord = {
    sample_id: sampleId,
    group_id: `grp_p64_${groupIdx}`,
    dataset_id: TEST_MANIFEST.dataset_id,
    origin_type: 'imported_benchmark_record',
    prompt: `Question ${groupIdx}`,
    response_text: responseText,
    hallucinated: positive ? 1 : 0,
    label_source: 'test_fixture',
    label_definition: 'binary',
    quality_flags: [],
  };
  return buildPersistedFeatureRecord({
    job_id: 'job_p64_test',
    record,
    manifest: TEST_MANIFEST,
    split_assignment: split,
    config_id: 'st',
    embedding_model: 'gemini-embedding-2',
    units,
    features,
  });
}

function testGroupedBootstrap() {
  const preds = [
    { group_id: 'g1', y_true: 1 as const, p_m4: 0.6, p_m6: 0.72 },
    { group_id: 'g1', y_true: 0 as const, p_m4: 0.4, p_m6: 0.3 },
    { group_id: 'g2', y_true: 1 as const, p_m4: 0.55, p_m6: 0.68 },
    { group_id: 'g2', y_true: 0 as const, p_m4: 0.45, p_m6: 0.28 },
    { group_id: 'g3', y_true: 1 as const, p_m4: 0.52, p_m6: 0.65 },
    { group_id: 'g3', y_true: 0 as const, p_m4: 0.48, p_m6: 0.32 },
  ];

  const r1 = computeGroupedPairedBootstrap({ predictions: preds, numBootstrap: 120, seed: 42 });
  const r2 = computeGroupedPairedBootstrap({ predictions: preds, numBootstrap: 120, seed: 42 });

  assert.strictEqual(r1.available, true);
  assert.strictEqual(r1.group_count, 3);
  assert.strictEqual(r1.sample_count, 6);
  assert.ok(r1.valid_draws > 50);
  assert.ok(r1.delta_ll_ci95 !== null && r1.delta_ll_ci95[0] <= r1.delta_ll_ci95[1]);
  assert.deepStrictEqual(r1, r2, 'Grouped bootstrap must be deterministic for a given seed');

  const tooFew = computeGroupedPairedBootstrap({
    predictions: preds.slice(0, 2),
    numBootstrap: 50,
  });
  assert.strictEqual(tooFew.available, false);
  passed++;
}

function testLockedTestLeakageGuard() {
  const devWithTestLeak: PersistedFeatureRecord[] = [
    makeDevFeatureRecord(1, 1, 'train', true),
    makeDevFeatureRecord(2, 1, 'train', false),
    makeDevFeatureRecord(3, 2, 'test', true),
  ];

  assert.throws(
    () =>
      computePairedDevUncertaintyAndPermutationControls({
        devRecords: devWithTestLeak,
        numBootstrap: 50,
        numPermutations: 10,
      }),
    /LOCKED_TEST_VIOLATION/
  );
  passed++;
}

function testPairedUncertaintyAndAlignmentPermutation() {
  const devRecords: PersistedFeatureRecord[] = [];
  for (let i = 0; i < 16; i++) {
    const split: 'train' | 'validation' = i < 10 ? 'train' : 'validation';
    const grp = split === 'train' ? i % 4 : 10 + (i % 3);
    devRecords.push(makeDevFeatureRecord(i, grp, split, i % 2 === 0));
  }

  const res = computePairedDevUncertaintyAndPermutationControls({
    devRecords,
    alpha: 1.0,
    lambda: 1.0,
    numBootstrap: 100,
    numPermutations: 20,
    seed: 123,
  });

  assert.strictEqual(res.paired_bootstrap.available, true);
  assert.strictEqual(res.paired_bootstrap.group_count, 3);
  assert.strictEqual(res.paired_bootstrap.sample_count, 6);
  assert.strictEqual(res.alignment_permutation.available, true);
  assert.strictEqual(res.alignment_permutation.permutation_count, 20);
  assert.ok(res.alignment_permutation.m6_observed_val_log_loss !== null);
  assert.ok(res.alignment_permutation.m6_permuted_val_log_loss_mean !== null);
  passed++;
}

function testResearchSummaryInvariants() {
  const summary = buildResearchResultsSummary();
  assert.ok(summary.overview_counts.total_benchmark_responses > 0);
  assert.ok(
    summary.overview_counts.extracted_benchmark_responses <=
      summary.overview_counts.total_benchmark_responses,
    'Extracted count cannot exceed total benchmark responses'
  );
  assert.strictEqual(summary.overview_counts.sct_logprobs_supported, false);
  assert.deepStrictEqual(summary.overview_counts.supported_configs, ['ST']);

  assert.ok(summary.historical_exploratory_models.length >= 1);
  assert.ok(summary.paired_development_models.length >= 2);
  assert.ok(summary.locked_protocol !== null, 'Locked research protocol should be present');
  assert.strictEqual(summary.locked_protocol!.held_out_test_status.test_partition_locked, true);
  assert.strictEqual(
    summary.locked_protocol!.held_out_test_status.locked_test_untouched_verified,
    true
  );

  const json = JSON.stringify(summary);
  assert.ok(!json.includes('NaN'));
  passed++;
}

function testOfflineDemoSamplesAndZeroApiInference() {
  const samples = getOfflineDemoSamples(10);
  assert.ok(samples.length >= 2, 'Expected persisted non-test offline demo samples');
  assert.ok(samples.every((s) => s.split_assignment !== 'test'), 'Locked test samples must never appear');
  assert.ok(samples.some((s) => s.target_label === 1), 'Expected hallucinated sample');
  assert.ok(samples.some((s) => s.target_label === 0), 'Expected faithful sample');
  assert.ok(samples.every((s) => (s.extraction_result.embedding_usage?.call_count ?? 0) === 0));

  const summary = buildResearchResultsSummary();
  const targetModel =
    summary.historical_exploratory_models.find((m) => m.experimental_model_id === 'M7-ST') ||
    summary.paired_development_models.find((m) => m.experimental_model_id === 'M6-ST');
  assert.ok(targetModel, 'Expected at least one trained ST detector');

  const pred = predictWithModelId({
    modelId: targetModel!.model_id,
    featuresOutput: samples[0].features,
    sampleContext: {
      dataset_id: samples[0].dataset_id,
      origin_type: samples[0].origin_type,
      embedding_model: samples[0].extraction_result.embedding_usage?.model || 'gemini-embedding-2',
    },
  });
  assert.strictEqual(pred.status, 'PREDICTED');
  assert.ok(pred.active_probability !== null && pred.active_probability >= 0 && pred.active_probability <= 1);
  passed++;
}

async function testOnlineErrorPropagationAndShortResponseFallback() {
  // 1. Verify throwOnSemanticError surfaces AUTHENTICATION_REQUIRED when API key is missing
  const prevKey = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  try {
    await extractSignalsFromResponse(
      {
        sample_id: 'p64_auth_err_test',
        response_text: 'Sentence one. Sentence two. Sentence three.',
        options: { include_semantic: true, include_confidence: false, include_structural: true },
      },
      { throwOnSemanticError: true }
    );
    assert.fail('Expected AUTHENTICATION_REQUIRED when GEMINI_API_KEY is absent');
  } catch (err: any) {
    assert.strictEqual(err.code, 'AUTHENTICATION_REQUIRED');
    assert.strictEqual(err.statusCode, 401);
  } finally {
    if (prevKey) process.env.GEMINI_API_KEY = prevKey;
  }

  // 2. Verify 2-sentence response blocks M7-ST (INSUFFICIENT_SIGNAL) yet supports explicit M4-ST marginal prediction
  const twoUnits = makeSyntheticUnits(7, true).slice(0, 2);
  const shortFeatures = extractSampleFeatures('p64_short_2sent', twoUnits, {
    preferred_config: 'st',
    lambda: 1.0,
  });
  assert.strictEqual(shortFeatures.R.relational_available, false);
  assert.strictEqual(shortFeatures.normalization_status.semantic.status, 'INSUFFICIENT_OBSERVATIONS');

  const allModels = listTrainedModels();
  const combinedModel = allModels.find((m) => m.experimental_model_id === 'M7-ST' || m.experimental_model_id === 'M6-ST');
  const marginalModel = allModels.find((m) => m.experimental_model_id === 'M4-ST');
  assert.ok(combinedModel && marginalModel);

  const blockedPred = predictWithModelId({
    modelId: combinedModel!.model_id,
    featuresOutput: shortFeatures,
    sampleContext: { origin_type: 'custom_upload', embedding_model: 'gemini-embedding-2' },
  });
  assert.strictEqual(blockedPred.status, 'INSUFFICIENT_SIGNAL');

  const marginalPred = predictWithModelId({
    modelId: marginalModel!.model_id,
    featuresOutput: shortFeatures,
    sampleContext: { origin_type: 'custom_upload', embedding_model: 'gemini-embedding-2' },
  });
  assert.strictEqual(marginalPred.status, 'PREDICTED');
  assert.ok(marginalPred.interpretability && marginalPred.interpretability.feature_contributions.length > 0);
  passed++;
}

async function run() {
  testGroupedBootstrap();
  testLockedTestLeakageGuard();
  testPairedUncertaintyAndAlignmentPermutation();
  testResearchSummaryInvariants();
  testOfflineDemoSamplesAndZeroApiInference();
  await testOnlineErrorPropagationAndShortResponseFallback();
  console.log(`Phase 6.4 tests passed: ${passed}/6`);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
