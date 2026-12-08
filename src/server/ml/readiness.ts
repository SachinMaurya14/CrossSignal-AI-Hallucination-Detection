/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Training & Calibration Readiness Assessment Engine
 * Evaluates dataset/split quality, group independence, leakage checks, M4-vs-M6 pairing,
 * and separates SMOKE_TEST_ONLY / PRELIMINARY_RESEARCH / RESEARCH_EVALUATION_READY / BLOCKED.
 */

import type { DatasetManifest, GroupedSplitPlan } from '../dataset/types.ts';
import type { PersistedFeatureRecord } from '../research/featureStore.ts';
import type { BatchJobRecord } from '../research/jobRunner.ts';
import {
  MIN_CALIBRATION_GROUPS,
  MIN_CALIBRATION_PER_CLASS,
  MIN_CALIBRATION_SAMPLES,
} from './calibration.ts';
import { computePairedM4M6Cohort } from './pairedComparison.ts';
import { selectCompleteRecordsForModel } from './preprocessing.ts';
import { getModelSpec, getModelsForConfig } from './registry.ts';
import type {
  ExperimentalModelId,
  SplitPartitionReadinessStats,
  TrainingReadinessAssessment,
} from './types.ts';

function summarizeSplit(
  records: PersistedFeatureRecord[],
  splitName: 'train' | 'validation' | 'test' | 'unassigned'
): SplitPartitionReadinessStats {
  const subset = records.filter((r) => r.split_assignment === splitName);
  const eligible = subset.filter((r) => r.eligibility.active_config_eligible);
  const positive = eligible.filter((r) => r.target_label === 1).length;
  const negative = eligible.filter((r) => r.target_label === 0).length;
  const groups = new Set(eligible.map((r) => r.group_id)).size;

  return {
    total: subset.length,
    eligible: eligible.length,
    positive,
    negative,
    distinct_groups: groups,
    has_both_classes: positive > 0 && negative > 0,
  };
}

export function assessJobTrainingReadiness(params: {
  job: BatchJobRecord;
  records: PersistedFeatureRecord[];
  manifest?: DatasetManifest | null;
  splitPlan?: GroupedSplitPlan | null;
}): TrainingReadinessAssessment {
  const { job, records, manifest, splitPlan } = params;
  const configId = job.feature_config_id;
  const isDemo = Boolean(
    job.is_demo_dataset ||
      manifest?.is_demo_synthetic ||
      manifest?.origin_type === 'demo_seed_dataset'
  );

  const eligibleActive = records.filter(
    (r) =>
      r.eligibility.active_config_eligible &&
      (r.target_label === 0 || r.target_label === 1)
  );
  const posTotal = eligibleActive.filter((r) => r.target_label === 1).length;
  const negTotal = eligibleActive.filter((r) => r.target_label === 0).length;
  const distinctGroups = new Set(eligibleActive.map((r) => r.group_id)).size;
  const excludedCount = records.length - eligibleActive.length;

  const splits = {
    train: summarizeSplit(records, 'train'),
    validation: summarizeSplit(records, 'validation'),
    test: summarizeSplit(records, 'test'),
    unassigned: summarizeSplit(records, 'unassigned'),
  };

  // Group leakage verification directly across persisted feature records
  const trainGroups = new Set(
    eligibleActive.filter((r) => r.split_assignment === 'train').map((r) => r.group_id)
  );
  const valGroups = new Set(
    eligibleActive.filter((r) => r.split_assignment === 'validation').map((r) => r.group_id)
  );
  const testGroups = new Set(
    eligibleActive.filter((r) => r.split_assignment === 'test').map((r) => r.group_id)
  );

  let groupLeakage = Boolean(splitPlan?.group_leakage_detected);
  for (const g of trainGroups) {
    if (valGroups.has(g) || testGroups.has(g)) groupLeakage = true;
  }
  for (const g of valGroups) {
    if (testGroups.has(g)) groupLeakage = true;
  }

  // Exact response SHA duplicate leakage across split boundaries
  const trainShas = new Set(
    eligibleActive.filter((r) => r.split_assignment === 'train').map((r) => r.response_sha256)
  );
  const valShas = new Set(
    eligibleActive.filter((r) => r.split_assignment === 'validation').map((r) => r.response_sha256)
  );
  const testShas = new Set(
    eligibleActive.filter((r) => r.split_assignment === 'test').map((r) => r.response_sha256)
  );

  let duplicateLeakage = Boolean(splitPlan?.exact_duplicate_leakage_detected);
  for (const h of trainShas) {
    if (valShas.has(h) || testShas.has(h)) duplicateLeakage = true;
  }
  for (const h of valShas) {
    if (testShas.has(h)) duplicateLeakage = true;
  }

  // Verify M4 vs M6 exact paired cohort
  const splitFp = job.split_fingerprint || splitPlan?.split_fingerprint || null;
  const pairedPlan = computePairedM4M6Cohort({
    records,
    configId,
    missingPolicy: 'strict_complete_case',
    splitFingerprint: splitFp,
  });
  const pairedIdentical = pairedPlan.naturally_identical && pairedPlan.common_count > 0;

  const blockers: string[] = [];
  const warnings: string[] = [];

  if (eligibleActive.length === 0) {
    blockers.push(`Zero eligible samples available for ${configId.toUpperCase()} configuration.`);
  }
  if (isDemo) {
    warnings.push(
      'Dataset is DEMO / SYNTHETIC (demo_seed_dataset). Scientific research training is prohibited; smoke tests only.'
    );
  }
  if (groupLeakage) {
    blockers.push('Cross-partition group_id leakage detected between train, validation, and test splits.');
  }
  if (duplicateLeakage) {
    warnings.push('Identical response text SHA-256 appears across different split partitions.');
  }
  if (!splits.train.has_both_classes) {
    blockers.push(
      `Training split lacks both classes (pos=${splits.train.positive}, neg=${splits.train.negative}). Binary logistic regression cannot train.`
    );
  }
  if (!splits.validation.has_both_classes) {
    warnings.push(
      `Validation split lacks both classes (pos=${splits.validation.positive}, neg=${splits.validation.negative}); scientific hyperparameter tuning and threshold optimization are blocked.`
    );
  }
  if (!splits.test.has_both_classes) {
    warnings.push(
      `Test split lacks both classes (pos=${splits.test.positive}, neg=${splits.test.negative}); held-out discrimination evaluation cannot be performed.`
    );
  }
  if (splits.unassigned.eligible > 0) {
    warnings.push(
      `${splits.unassigned.eligible} eligible record(s) have split_assignment="unassigned". Compute a grouped split before training.`
    );
  }

  // Calibration readiness assessed strictly separately from M6 feature readiness
  const calBlocking: string[] = [];
  if (splits.train.eligible < MIN_CALIBRATION_SAMPLES) {
    calBlocking.push(
      `Train eligible count ${splits.train.eligible} < operational calibration minimum ${MIN_CALIBRATION_SAMPLES}.`
    );
  }
  if (splits.train.distinct_groups < MIN_CALIBRATION_GROUPS) {
    calBlocking.push(
      `Train independent groups ${splits.train.distinct_groups} < operational minimum ${MIN_CALIBRATION_GROUPS}.`
    );
  }
  if (
    splits.train.positive < MIN_CALIBRATION_PER_CLASS ||
    splits.train.negative < MIN_CALIBRATION_PER_CLASS
  ) {
    calBlocking.push(
      `Calibration requires >= ${MIN_CALIBRATION_PER_CLASS} positive and negative samples in calibration folds (pos=${splits.train.positive}, neg=${splits.train.negative}).`
    );
  }
  if (groupLeakage) {
    calBlocking.push('Group leakage detected.');
  }

  const m7Ready = calBlocking.length === 0;

  // Determine overall ReadinessLevel with operational safeguards
  let readinessLevel: TrainingReadinessAssessment['readiness_level'];
  const allThreeSplitsValid =
    splits.train.has_both_classes &&
    splits.validation.has_both_classes &&
    splits.test.has_both_classes;

  if (eligibleActive.length === 0 || groupLeakage || !splits.train.has_both_classes) {
    readinessLevel = 'BLOCKED';
  } else if (
    isDemo ||
    eligibleActive.length < 80 ||
    distinctGroups < 15 ||
    !allThreeSplitsValid ||
    splits.train.distinct_groups < 3 ||
    splits.validation.distinct_groups < 2 ||
    splits.test.distinct_groups < 2
  ) {
    readinessLevel = 'SMOKE_TEST_ONLY';
    if (!isDemo && eligibleActive.length < 80) {
      warnings.push(
        `Cohort has ${eligibleActive.length} eligible samples across ${distinctGroups} groups (< 80 samples / < 15 groups operational threshold). Classified as SMOKE_TEST_ONLY; insufficient for scientific claims.`
      );
    }
  } else if (
    eligibleActive.length >= 300 &&
    distinctGroups >= 40 &&
    splits.train.positive >= 15 &&
    splits.train.negative >= 15 &&
    splits.validation.positive >= 5 &&
    splits.validation.negative >= 5 &&
    splits.test.positive >= 5 &&
    splits.test.negative >= 5 &&
    splits.train.distinct_groups >= 10 &&
    splits.validation.distinct_groups >= 4 &&
    splits.test.distinct_groups >= 4
  ) {
    readinessLevel = 'RESEARCH_EVALUATION_READY';
  } else {
    readinessLevel = 'PRELIMINARY_RESEARCH';
    warnings.push(
      `Cohort (${eligibleActive.length} samples, ${distinctGroups} groups) satisfies preliminary training checks (< 300 samples / < 40 groups target for RESEARCH_EVALUATION_READY).`
    );
  }

  const smokeExecutable = !groupLeakage && splits.train.has_both_classes && eligibleActive.length >= 4;
  const scientificExecutable =
    !isDemo &&
    (readinessLevel === 'PRELIMINARY_RESEARCH' || readinessLevel === 'RESEARCH_EVALUATION_READY');

  // Evaluate all models (both ST and SCT visibility, blocking SCT when config != sct)
  const candidateModelIds: ExperimentalModelId[] =
    configId === 'sct'
      ? ['M1-C', 'M2-S', 'M3-T', 'M4-SCT', 'M5-SCT', 'M6-SCT', 'M7-SCT']
      : ['M2-S', 'M3-T', 'M4-ST', 'M5-ST', 'M6-ST', 'M7-ST', 'M1-C', 'M4-SCT', 'M5-SCT', 'M6-SCT', 'M7-SCT'];

  const modelRows = candidateModelIds.map((mid) => {
    const spec = getModelSpec(mid);
    if (spec.requires_confidence && configId !== 'sct') {
      return {
        model_id: mid,
        config_id: spec.config_id,
        family: spec.family,
        feature_count: spec.feature_columns.length,
        feature_columns: spec.feature_columns,
        executable_smoke: false,
        executable_scientific: false,
        status: 'BLOCKED' as const,
        blocking_reason:
          'BLOCKED: Requires genuine token log-probabilities (SCT extraction). Never fabricated or switched from ST.',
      };
    }

    const { eligible } = selectCompleteRecordsForModel(records, mid, 'strict_complete_case');
    const tr = summarizeSplit(eligible, 'train');
    const va = summarizeSplit(eligible, 'validation');
    const te = summarizeSplit(eligible, 'test');

    if (mid === 'M7-ST' || mid === 'M7-SCT') {
      const m7CanRun = m7Ready && tr.has_both_classes && !groupLeakage;
      return {
        model_id: mid,
        config_id: spec.config_id,
        family: spec.family,
        feature_count: spec.feature_columns.length,
        feature_columns: spec.feature_columns,
        executable_smoke: false,
        executable_scientific: m7CanRun && scientificExecutable,
        status: (m7CanRun && scientificExecutable ? 'READY' : 'BLOCKED') as 'READY' | 'BLOCKED',
        blocking_reason: m7CanRun ? (scientificExecutable ? null : 'Cohort is SMOKE_TEST_ONLY; calibration requires larger corpus.') : `Calibration blocked: ${calBlocking[0] || 'Insufficient data'}`,
      };
    }

    if (!tr.has_both_classes || groupLeakage || eligible.length === 0) {
      return {
        model_id: mid,
        config_id: spec.config_id,
        family: spec.family,
        feature_count: spec.feature_columns.length,
        feature_columns: spec.feature_columns,
        executable_smoke: false,
        executable_scientific: false,
        status: 'BLOCKED' as const,
        blocking_reason: !tr.has_both_classes
          ? `Training split lacks both classes (pos=${tr.positive}, neg=${tr.negative}).`
          : groupLeakage
          ? 'Group leakage detected.'
          : 'Zero complete-case samples.',
      };
    }

    const modelSciReady =
      scientificExecutable && tr.has_both_classes && va.has_both_classes && te.has_both_classes;
    return {
      model_id: mid,
      config_id: spec.config_id,
      family: spec.family,
      feature_count: spec.feature_columns.length,
      feature_columns: spec.feature_columns,
      executable_smoke: true,
      executable_scientific: modelSciReady,
      status: (modelSciReady ? 'READY' : 'SMOKE_ONLY') as 'READY' | 'SMOKE_ONLY',
      blocking_reason: modelSciReady
        ? null
        : readinessLevel === 'SMOKE_TEST_ONLY'
        ? 'SMOKE_TEST_ONLY: Valid for pipeline verification only; insufficient samples/groups or single-class val/test.'
        : 'Validation or test split missing one class.',
    };
  });

  return {
    assessed_at: new Date().toISOString(),
    job_id: job.job_id,
    dataset_id: job.dataset_id,
    dataset_name: job.dataset_name,
    dataset_fingerprint: manifest?.file_checksum_sha256 || null,
    split_fingerprint: job.split_fingerprint || splitPlan?.split_fingerprint || null,
    extraction_job_fingerprint: job.job_signature,
    feature_config_id: configId,
    embedding_model: job.embedding_model,
    is_demo_synthetic: isDemo,
    readiness_level: readinessLevel,
    smoke_test_executable: smokeExecutable,
    scientific_training_executable: scientificExecutable,
    hyperparameter_tuning_feasible:
      !isDemo && splits.train.has_both_classes && splits.validation.has_both_classes && splits.validation.distinct_groups >= 2,
    total_records: records.length,
    total_eligible_samples: eligibleActive.length,
    positive_count: posTotal,
    negative_count: negTotal,
    distinct_groups_count: distinctGroups,
    missing_or_degenerate_excluded_count: excludedCount,
    duplicate_leakage_detected: duplicateLeakage,
    group_leakage_detected: groupLeakage,
    paired_m4_m6_identical: pairedIdentical,
    paired_m4_m6_sample_count: pairedPlan.common_count,
    paired_m4_m6_common_fingerprint: pairedPlan.common_cohort_fingerprint,
    paired_m4_m6_m4_eligible_count: pairedPlan.eligible_m4_count,
    paired_m4_m6_m6_eligible_count: pairedPlan.eligible_m6_count,
    paired_m4_m6_m4_only_excluded: pairedPlan.m4_only_excluded_sample_ids.length,
    paired_m4_m6_m6_only_excluded: pairedPlan.m6_only_excluded_sample_ids.length,
    paired_m4_m6_split_counts: {
      train: pairedPlan.common_train_count,
      validation: pairedPlan.common_val_count,
      test: pairedPlan.common_test_count,
      unassigned: pairedPlan.common_unassigned_count,
    },
    splits,
    m7_calibration_readiness: {
      ready: m7Ready,
      strategy: m7Ready ? 'grouped_out_of_fold' : 'unavailable',
      available_samples: splits.train.eligible,
      available_groups: splits.train.distinct_groups,
      positive_count: splits.train.positive,
      negative_count: splits.train.negative,
      blocking_reasons: calBlocking,
    },
    operational_safeguard_notes: [
      'Minimum counts (SMOKE_TEST_ONLY < 80 samples or < 15 groups; RESEARCH_EVALUATION_READY >= 300 samples, >= 40 groups, both classes in all splits) are operational engineering safeguards, NOT universal statistical power guarantees.',
      'M7 probability calibration readiness is evaluated separately from M6 feature availability.',
      `Supported models for active ${configId.toUpperCase()} extraction: ${getModelsForConfig(configId).join(', ')}.`,
    ],
    blockers,
    warnings,
    models: modelRows,
  };
}
