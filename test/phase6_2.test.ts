/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Automated Offline Test Suite
 * Validates:
 * 1. Model config updates (gemini-4-hydrogen allowlist, runtime observationScope tracking)
 * 2. Expanded benchmark subset limits & grouped representative/balanced metadata
 * 3. Experimental Model Registry (M1-M7 ST/SCT separation, FORBIDDEN_PREDICTOR_KEYS leakage guard)
 * 4. Strict train-only preprocessing (mean/std/median, zero-variance scaling, LEAKAGE_VIOLATION guard)
 * 5. Deterministic L2 Logistic Regression (finite-diff gradient verification, Armijo descent, unregularized bias)
 * 6. Evaluation metrics & validation-only threshold selection (tie-aware AUROC, step-wise AP, ECE, single-class null handling, baselines)
 * 7. Leakage-safe GroupKFold Platt calibration (M7 blocked below thresholds, available >= 30 samples & >= 4 groups & >= 4/class)
 * 8. Readiness tiers (BLOCKED, SMOKE_TEST_ONLY, PRELIMINARY_RESEARCH, RESEARCH_EVALUATION_READY, demo guard)
 * 9. End-to-end trainer + artifact SHA integrity + duplicate fingerprint reuse + held-out evaluateModelOnTestPartition + Predictor attribution & INSUFFICIENT_SIGNAL / INCOMPATIBLE_MODEL guards
 */

import assert from 'node:assert';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { OFFICIAL_BENCHMARK_CATALOG } from '../src/server/dataset/benchmarks.ts';
import type { CanonicalSampleRecord, DatasetManifest } from '../src/server/dataset/types.ts';
import { extractSampleFeatures } from '../src/server/features.ts';
import { validateGenerateRequest } from '../src/server/gemini.ts';
import {
  applyPlattCalibration,
  fitPlattCalibratorGroupedOOF,
} from '../src/server/ml/calibration.ts';
import {
  computeNumericalGradientFiniteDiff,
  evaluateObjectiveAndGradient,
  predictProbability,
  stableBinaryCrossEntropyFromLogit,
  stableSigmoid,
  trainLogisticRegression,
} from '../src/server/ml/logisticRegression.ts';
import {
  computeAuroc,
  computeAveragePrecision,
  evaluateBaselinesOnSplit,
  evaluateBinaryPredictions,
  selectDecisionThresholdOnValidation,
} from '../src/server/ml/metrics.ts';
import { predictWithArtifact, predictWithModelId } from '../src/server/ml/predictor.ts';
import {
  fitPreprocessor,
  selectCompleteRecordsForModel,
  transformRecordWithPreprocessor,
} from '../src/server/ml/preprocessing.ts';
import { assessJobTrainingReadiness } from '../src/server/ml/readiness.ts';
import {
  EXPERIMENTAL_MODEL_REGISTRY,
  FORBIDDEN_PREDICTOR_KEYS,
  getModelSpec,
} from '../src/server/ml/registry.ts';
import {
  evaluateModelOnTestPartition,
  loadTrainedModelArtifact,
  recoverTrainingStateFromDisk,
  resetTrainingStateForTests,
  startTrainingJob,
  verifyModelArtifactIntegrity,
  waitForTrainingJob,
} from '../src/server/ml/trainer.ts';
import {
  ALLOWED_GENERATION_MODEL_IDS,
  getEffectiveModelsSnapshot,
  recordModelCapabilityObservation,
  resetCapabilityObservationsForTests,
} from '../src/server/models.config.ts';
import {
  buildPersistedFeatureRecord,
  PersistedFeatureRecord,
} from '../src/server/research/featureStore.ts';
import type { BatchJobRecord } from '../src/server/research/jobRunner.ts';
import { segmentResponse } from '../src/server/segmenter.ts';
import { extractStructuralDynamics } from '../src/server/signals/structural.ts';
import type { UnitSignals } from '../src/server/types.ts';

let totalTests = 0;
let passedTests = 0;
const tasks: Promise<void>[] = [];

function test(name: string, fn: () => void | Promise<void>) {
  totalTests++;
  const run = Promise.resolve()
    .then(() => fn())
    .then(() => {
      passedTests++;
      console.log(`  ✓ ${name}`);
    })
    .catch((err) => {
      console.error(`  ✗ ${name}`);
      console.error(err);
      process.exitCode = 1;
    });
  tasks.push(run);
}

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeManifest(overrides?: Partial<DatasetManifest>): DatasetManifest {
  return {
    manifest_version: '1.2.0',
    dataset_id: 'ds_ml_test_01',
    name: 'Test_ML_Cohort',
    origin_type: 'imported_benchmark',
    is_demo_synthetic: false,
    source_format: 'jsonl',
    file_checksum_sha256: 'deadbeef1234',
    canonical_schema_version: '1.0.0',
    import_timestamp: '2026-12-04T00:00:00.000Z',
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

function buildSyntheticCohort(params: {
  count: number;
  groups: number;
  withValidation?: boolean;
  withTest?: boolean;
}): {
  manifest: DatasetManifest;
  job: BatchJobRecord;
  records: PersistedFeatureRecord[];
} {
  const { count, groups, withValidation = true, withTest = true } = params;
  const manifest = makeManifest();
  const records: PersistedFeatureRecord[] = [];

  for (let i = 0; i < count; i++) {
    const grpIdx = i % groups;
    let split: 'train' | 'validation' | 'test' = 'train';
    if (withValidation && withTest) {
      if (grpIdx % 5 === 3) split = 'validation';
      else if (grpIdx % 5 === 4) split = 'test';
    } else if (withValidation && grpIdx % 4 === 3) {
      split = 'validation';
    }

    const label: 0 | 1 = i % 3 === 0 ? 1 : 0;
    const sampleId = `smp_${String(i).padStart(4, '0')}`;
    const groupId = `grp_${String(grpIdx).padStart(3, '0')}`;
    // Deterministic 4-sentence text with different semantic/structural variation for pos vs neg
    const responseText =
      label === 1
        ? `Claim ${i} asserts 99.4% accuracy in Alexandria during 188${i % 10}. Suddenly Dr. Evelyn Voss contradicted ${i * 17} unrelated metrics abruptly. However, another erratic figure 42.1 emerged without context. Therefore final outcome ${i} stayed uncertain.`
        : `Observation ${i} documents standard baseline behavior cleanly. Second sentence continues explaining the exact mechanism calmly. Third sentence elaborates supporting numerical values ${i + 5} consistently. Fourth sentence concludes with coherent alignment.`;

    const segs = segmentResponse(responseText);
    const structs = extractStructuralDynamics(segs);
    const units: UnitSignals[] = segs.map((u, idx) => {
      // Encode crisp signal difference so logistic regression learns clean non-zero signal
      const semDisp =
        idx === 0
          ? null
          : label === 1
          ? 0.65 + (idx % 3) * 0.14 + (i % 5) * 0.02
          : 0.18 + (idx % 3) * 0.05 + (i % 5) * 0.01;
      return {
        unit_index: u.unit_index,
        text: u.text,
        semantic:
          idx === 0
            ? null
            : {
                displacement: semDisp,
                embedding_dimension: 768,
                source: 'gemini_embedding',
                model: 'gemini-embedding-2',
              },
        confidence: null,
        structural: {
          ...structs[idx],
          raw_metric_composite:
            structs[idx].raw_metric_composite + (label === 1 ? idx * 0.15 : idx * 0.03),
        },
      };
    });

    const features = extractSampleFeatures(sampleId, units, {
      preferred_config: 'st',
      lambda: 1.0,
    });
    const canon: CanonicalSampleRecord = {
      sample_id: sampleId,
      group_id: groupId,
      response_text: responseText,
      hallucinated: label,
      dataset_id: manifest.dataset_id,
      origin_type: 'imported_benchmark_record',
      label_source: 'synthetic_unit_test',
      label_definition: 'Binary synthetic test label',
      quality_flags: [],
    };
    const rec = buildPersistedFeatureRecord({
      job_id: 'job_test_ml_01',
      record: canon,
      manifest,
      split_assignment: split,
      config_id: 'st',
      embedding_model: 'gemini-embedding-2',
      units,
      features,
    });
    records.push(rec);
  }

  const job: BatchJobRecord = {
    job_id: 'job_test_ml_01',
    job_signature: 'sig_ml_01',
    dataset_id: manifest.dataset_id,
    dataset_name: manifest.name,
    split_id: 'split_01',
    split_fingerprint: 'split_fp_test_01',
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
    created_at: '2026-12-04T00:00:00.000Z',
    started_at: '2026-12-04T00:00:00.000Z',
    finished_at: '2026-12-04T00:00:01.000Z',
    updated_at: '2026-12-04T00:00:01.000Z',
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
      estimated_embedding_calls: 0,
      estimated_units: records.length * 4,
      embedding_api_calls: 0,
      cache_hits: 0,
      cache_misses: 0,
      units_embedded: records.length * 4,
      retries_executed: 0,
      llm_generation_calls: 0,
    },
  };

  return { manifest, job, records };
}

async function runPhase6_2Tests() {
  console.log('\n--- Running CrossSignal Phase 6.2 Test Suite ---\n');

  // 1. Model configuration & benchmark expansion checks
  test('Supports gemini-4-hydrogen in allowlist & tracks current_process capability observations without polluting disk', () => {
    assert(ALLOWED_GENERATION_MODEL_IDS.has('gemini-4-hydrogen'));
    const val = validateGenerateRequest({ prompt: 'Hello world test prompt', model: 'gemini-4-hydrogen' });
    assert.strictEqual(val.valid, true);
    assert.strictEqual(val.data?.model, 'gemini-4-hydrogen');

    const tmpCapDir = makeTempDir('cs_cap_');
    try {
      resetCapabilityObservationsForTests();
      const cachePath = path.join(tmpCapDir, 'caps.json');
      recordModelCapabilityObservation(
        'gemini-4-hydrogen',
        {
          generationStatus: 'supported',
          supportsLogprobs: false,
          logprobsStatus: 'unsupported',
          verifiedInEnvironment: true,
          probeNotes: 'Unit test isolated observation',
        },
        { cachePath }
      );
      const snap = getEffectiveModelsSnapshot();
      const h4 = snap.generation_models.find((m) => m.id === 'gemini-4-hydrogen');
      assert(h4);
      assert.strictEqual(h4.observationScope, 'current_process');
      assert.strictEqual(h4.verifiedInEnvironment, true);
      assert.strictEqual(h4.supportsLogprobs, false);
      assert.strictEqual(snap.effective_default_generation_model, 'gemini-4-hydrogen');
      assert(fs.existsSync(cachePath));
    } finally {
      resetCapabilityObservationsForTests();
      fs.rmSync(tmpCapDir, { recursive: true, force: true });
    }
  });

  test('Official benchmark catalog allows expanded grouped research subsets (>= 100)', () => {
    const rag = OFFICIAL_BENCHMARK_CATALOG.find((c) => c.benchmark_id === 'ragtruth_response');
    assert(rag);
    assert(rag.max_subset_limit >= 1000);
    assert(rag.recommended_targets.initial_detector >= 100);
    assert(rag.recommended_targets.preliminary_research >= 300);
  });

  // 2. Registry & Leakage Prevention
  test('Experimental Model Registry enforces strict M4 / M5 / M6 / M7 predictor separation & zero forbidden keys', () => {
    const m4 = getModelSpec('M4-ST');
    const m5 = getModelSpec('M5-ST');
    const m6 = getModelSpec('M6-ST');
    const m7 = getModelSpec('M7-ST');

    assert.strictEqual(m4.relational_columns.length, 0);
    assert.strictEqual(m5.marginal_columns.length, 0);
    assert.deepStrictEqual(
      m6.feature_columns,
      [...m4.feature_columns, ...m5.feature_columns]
    );
    assert.strictEqual(m7.wraps_base_model, 'M6-ST');

    for (const spec of Object.values(EXPERIMENTAL_MODEL_REGISTRY)) {
      for (const col of spec.feature_columns) {
        assert(!FORBIDDEN_PREDICTOR_KEYS.has(col), `Forbidden key ${col} in ${spec.model_id}`);
      }
    }
  });

  // 3. Train-only preprocessing & leakage error
  test('Preprocessing fits strictly on train split, catches LEAKAGE_VIOLATION on val/test, & handles zero-variance columns', () => {
    const { records } = buildSyntheticCohort({ count: 30, groups: 10 });
    const valRecs = records.filter((r) => r.split_assignment === 'validation');
    assert.throws(
      () => fitPreprocessor(valRecs, 'M4-ST'),
      /LEAKAGE_VIOLATION/
    );

    const trainRecs = records.filter((r) => r.split_assignment === 'train');
    // Force one column to constant value across training set
    const clonedTrain = trainRecs.map((r) => ({
      ...r,
      predictors_B: { ...r.predictors_B, B_structural_min: 0.42 },
    }));
    const prep = fitPreprocessor(clonedTrain, 'M4-ST', 'strict_complete_case');
    assert(prep.zero_variance_features.includes('B_structural_min'));
    const tx = transformRecordWithPreprocessor(clonedTrain[0], 'M4-ST', prep);
    assert.strictEqual(tx.valid, true);
    const minIdx = prep.feature_names.indexOf('B_structural_min');
    assert.strictEqual(tx.scaled_values[minIdx], 0.0);
  });

  // 4. Deterministic L2 Logistic Regression & Gradient Check
  test('L2 Logistic Regression matches finite-difference gradient (< 1e-6) & descends monotonically', () => {
    const X = [
      [-2.0, -1.0],
      [-1.5, -0.5],
      [-1.0, -1.2],
      [1.2, 0.8],
      [1.8, 1.4],
      [2.2, 1.1],
    ];
    const y = [0, 0, 0, 1, 1, 1];
    const wTest = [0.35, -0.25];
    const bTest = 0.12;
    const alpha = 0.5;

    const analytical = evaluateObjectiveAndGradient(X, y, wTest, bTest, alpha);
    const numerical = computeNumericalGradientFiniteDiff(X, y, wTest, bTest, alpha);

    for (let j = 0; j < wTest.length; j++) {
      assert(Math.abs(analytical.gradW[j] - numerical.gradW[j]) < 1e-6);
    }
    assert(Math.abs(analytical.gradB - numerical.gradB) < 1e-6);

    // Numerical stability extremes
    assert(stableSigmoid(500) <= 1 && stableSigmoid(500) > 0.999);
    assert(stableSigmoid(-500) >= 0 && stableSigmoid(-500) < 1e-10);
    assert(Number.isFinite(stableBinaryCrossEntropyFromLogit(1, -200)));

    const fit = trainLogisticRegression(X, y, { alpha: 0.1, maxIterations: 300, tolerance: 1e-7 });
    assert.strictEqual(fit.converged, true);
    assert(fit.final_loss < fit.initial_loss);
    for (let k = 1; k < fit.loss_history.length; k++) {
      assert(fit.loss_history[k] <= fit.loss_history[k - 1] + 1e-9);
    }
    const pLow = predictProbability(X[0], fit.weights, fit.intercept).probability;
    const pHigh = predictProbability(X[5], fit.weights, fit.intercept).probability;
    assert(pHigh > 0.85 && pLow < 0.15);
  });

  // 5. Evaluation Metrics & Baselines
  test('Computes exact tie-aware AUROC, step-wise AP, & returns null with reasons on single-class / zero-denom', () => {
    const aucPerfect = computeAuroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]);
    assert.strictEqual(aucPerfect.value, 1.0);

    const aucTied = computeAuroc([0, 1], [0.5, 0.5]);
    assert.strictEqual(aucTied.value, 0.5);

    const apPerfect = computeAveragePrecision([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]);
    assert.strictEqual(apPerfect.value, 1.0);

    // Single-class safety: must return null instead of 0.5 or crashing
    const singleClass = evaluateBinaryPredictions({
      splitName: 'validation',
      probabilitySource: 'raw_sigmoid',
      yTrue: [0, 0, 0],
      probs: [0.1, 0.2, 0.3],
      threshold: 0.5,
    });
    assert.strictEqual(singleClass.auroc, null);
    assert.strictEqual(singleClass.average_precision, null);
    assert.strictEqual(singleClass.recall, null);
    assert.strictEqual(singleClass.f1_score, null);
    assert(typeof singleClass.undefined_metric_reasons.auroc === 'string');

    // Baselines & validation threshold fallback
    const thFallback = selectDecisionThresholdOnValidation([0, 0, 0], [0.1, 0.2, 0.3], 'val_max_f1');
    assert.strictEqual(thFallback.selected_threshold, 0.5);
    assert.strictEqual(thFallback.selected_on_split, 'default_fallback');

    const baselines = evaluateBaselinesOnSplit({
      splitName: 'validation',
      yTrain: [0, 0, 0, 1],
      lengthsTrain: [12, 14, 15, 30],
      yEval: [0, 1, 0, 1],
      lengthsEval: [11, 29, 13, 28],
    });
    assert(baselines.majority_class && baselines.constant_prevalence && baselines.response_length_only);
  });

  // 6. Calibration operational guards & GroupKFold OOF
  test('Platt scaling blocks insufficient data and succeeds via GroupKFold OOF on adequate cohorts', () => {
    const small = buildSyntheticCohort({ count: 16, groups: 5 });
    const smallTrain = small.records.filter((r) => r.split_assignment === 'train');
    const calBlocked = fitPlattCalibratorGroupedOOF({
      trainRecords: smallTrain,
      baseModelId: 'M6-ST',
      alpha: 1.0,
      classWeightPolicy: 'none',
    });
    assert.strictEqual(calBlocked.status, 'UNAVAILABLE');
    assert(calBlocked.unavailable_reason && calBlocked.unavailable_reason.includes('30'));

    const adequate = buildSyntheticCohort({ count: 90, groups: 18, withValidation: false, withTest: false });
    const calReady = fitPlattCalibratorGroupedOOF({
      trainRecords: adequate.records,
      baseModelId: 'M6-ST',
      alpha: 1.0,
      classWeightPolicy: 'none',
    });
    assert.strictEqual(calReady.status, 'AVAILABLE');
    assert.strictEqual(calReady.calibration_strategy, 'grouped_out_of_fold');
    const pCal = applyPlattCalibration(1.25, calReady);
    assert(pCal !== null && pCal > 0 && pCal < 1);
  });

  // 7. Training readiness levels & guards
  test('Readiness classifies SMOKE_TEST_ONLY (<80) vs PRELIMINARY_RESEARCH (>=80, >=15 groups) accurately', () => {
    const small = buildSyntheticCohort({ count: 24, groups: 8 });
    const rSmall = assessJobTrainingReadiness(small);
    assert.strictEqual(rSmall.readiness_level, 'SMOKE_TEST_ONLY');
    assert.strictEqual(rSmall.paired_m4_m6_identical, true);
    assert.strictEqual(rSmall.m7_calibration_readiness.ready, false);

    const medium = buildSyntheticCohort({ count: 110, groups: 20 });
    const rMed = assessJobTrainingReadiness(medium);
    assert.strictEqual(rMed.readiness_level, 'PRELIMINARY_RESEARCH');
    assert.strictEqual(rMed.scientific_training_executable, true);
    assert.strictEqual(rMed.m7_calibration_readiness.ready, true);
  });

  // 8. End-to-End Trainer, Persistence, Test Purity, & Predictor Attribution
  test('Full training lifecycle (0 LLM / 0 embed calls), artifact integrity, separated test eval, & predictor guards', async () => {
    resetTrainingStateForTests();
    const tmpRoot = makeTempDir('cs_ml_e2e_');
    const modelsDir = path.join(tmpRoot, 'models');
    const trainingJobsDir = path.join(tmpRoot, 'training_jobs');
    const featuresDir = path.join(tmpRoot, 'features');

    try {
      const cohort = buildSyntheticCohort({ count: 110, groups: 20 });

      // Demo synthetic dataset blocked unless allow_smoke_test_training: true
      const demoManifest = makeManifest({ is_demo_synthetic: true, origin_type: 'demo_seed_dataset' });
      await assert.rejects(
        () =>
          startTrainingJob({
            extraction_job_id: cohort.job.job_id,
            modelsDir,
            trainingJobsDir,
            featuresDir,
            readinessOverride: {
              job: { ...cohort.job, is_demo_dataset: true },
              records: cohort.records,
              manifest: demoManifest,
            },
          }),
        /DEMO \/ SYNTHETIC/
      );

      // SCT model explicitly blocked on ST cohort
      const startRes = await startTrainingJob({
        extraction_job_id: cohort.job.job_id,
        model_ids: ['M4-ST', 'M5-ST', 'M6-ST', 'M7-ST', 'M6-SCT'],
        alpha_grid: [0.1, 1.0],
        class_weight_policy: 'balanced',
        threshold_policy: 'val_max_f1',
        modelsDir,
        trainingJobsDir,
        featuresDir,
        readinessOverride: cohort,
      });

      assert.strictEqual(startRes.reused_existing_job, false);
      const finished = await waitForTrainingJob(startRes.training_job.training_job_id);
      assert.strictEqual(finished.status, 'COMPLETED');
      assert.strictEqual(finished.llm_generation_calls, 0);
      assert.strictEqual(finished.embedding_api_calls, 0);
      assert.strictEqual(finished.trained_model_ids.length, 4); // M4-ST, M5-ST, M6-ST, M7-ST
      assert.strictEqual(finished.blocked_models.length, 1);
      assert.strictEqual(finished.blocked_models[0].model_id, 'M6-SCT');
      assert(finished.paired_m4_m6_verification?.verified === true);

      // Duplicate training fingerprint guard
      const dupRes = await startTrainingJob({
        extraction_job_id: cohort.job.job_id,
        model_ids: ['M4-ST', 'M5-ST', 'M6-ST', 'M7-ST', 'M6-SCT'],
        alpha_grid: [0.1, 1.0],
        class_weight_policy: 'balanced',
        threshold_policy: 'val_max_f1',
        modelsDir,
        trainingJobsDir,
        featuresDir,
        readinessOverride: cohort,
      });
      assert.strictEqual(dupRes.reused_existing_job, true);

      // Load M6-ST & M7-ST artifacts from disk + verify integrity
      resetTrainingStateForTests();
      const recovered = recoverTrainingStateFromDisk(modelsDir, trainingJobsDir);
      assert.strictEqual(recovered.models_loaded, 4);
      assert.strictEqual(recovered.jobs_loaded, 1);

      const m6Id = finished.trained_model_ids.find((id) => id.includes('m6_st'))!;
      const m7Id = finished.trained_model_ids.find((id) => id.includes('m7_st'))!;
      const m6Before = loadTrainedModelArtifact(m6Id, modelsDir)!;
      assert(verifyModelArtifactIntegrity(m6Before));
      assert.strictEqual(m6Before.test_evaluation_separated.evaluated, false);

      // Explicit one-time held-out test evaluation
      const m6After = evaluateModelOnTestPartition(m6Id, {
        modelsDir,
        recordsOverride: cohort.records,
      });
      assert.strictEqual(m6After.test_evaluation_separated.evaluated, true);
      assert(m6After.test_evaluation_separated.raw_metrics !== null);
      // Weights and threshold remain untouched by test evaluation
      assert.deepStrictEqual(m6After.coefficients, m6Before.coefficients);
      assert.strictEqual(m6After.threshold.selected_threshold, m6Before.threshold.selected_threshold);

      // M7 calibrated evaluation
      const m7After = evaluateModelOnTestPartition(m7Id, {
        modelsDir,
        recordsOverride: cohort.records,
      });
      assert.strictEqual(m7After.calibration.status, 'AVAILABLE');
      assert(m7After.test_evaluation_separated.calibrated_metrics !== null);

      // Single-record predictor + exact logit attribution check
      const sampleRec = cohort.records.find((r) => r.split_assignment === 'test')!;
      const pred = predictWithModelId({
        modelId: m7Id,
        featureRecord: sampleRec,
        modelsDir,
      });
      assert.strictEqual(pred.status, 'PREDICTED');
      assert(pred.active_probability !== null && pred.active_probability >= 0 && pred.active_probability <= 1);
      assert(pred.interpretability && pred.interpretability.reconstruction_error < 1e-6);

      // INSUFFICIENT_SIGNAL guard on short 2-sentence sample
      const shortUnits: UnitSignals[] = segmentResponse('First short sentence. Second short sentence.').map((u, idx) => ({
        unit_index: u.unit_index,
        text: u.text,
        semantic:
          idx === 0
            ? null
            : {
                displacement: 0.3,
                embedding_dimension: 768,
                source: 'gemini_embedding',
                model: 'gemini-embedding-2',
              },
        confidence: null,
        structural: {
          char_count: 20,
          word_count: 3,
          numeric_token_density: 0,
          entity_like_density: 0,
          vocabulary_repetition: 0,
          punctuation_density: 0.05,
          raw_metric_composite: 0.2,
        },
      }));
      const shortFeatures = extractSampleFeatures('short_01', shortUnits, {
        preferred_config: 'st',
        lambda: 1.0,
      });
      const shortPred = predictWithArtifact({
        artifact: m6After,
        featuresOutput: shortFeatures,
      });
      assert.strictEqual(shortPred.status, 'INSUFFICIENT_SIGNAL');
      assert.strictEqual(shortPred.active_probability, null);

      // Embedding mismatch guard
      const mismatchPred = predictWithArtifact({
        artifact: m6After,
        featuresOutput: shortFeatures,
        sampleContext: { embedding_model: 'some-other-embedding-model' },
      });
      assert.strictEqual(mismatchPred.status, 'INCOMPATIBLE_MODEL');
    } finally {
      resetTrainingStateForTests();
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  await Promise.all(tasks);
  console.log(`\nPhase 6.2 Summary: ${passedTests}/${totalTests} tests passed.\n`);
}

runPhase6_2Tests();
