/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3A Strict Paired Cohort Alignment & Model Comparison Verification
 * Ensures M4 (marginal B) and M6 (B + R) — plus comparative wrappers M5/M7 —
 * are trained, tuned, and evaluated on strictly identical train/val/test cohorts,
 * identical group assignments, identical optimization settings, and common cohort fingerprints.
 */

import crypto from 'crypto';
import type { FeatureConfigurationId } from '../features.ts';
import type { PersistedFeatureRecord } from '../research/featureStore.ts';
import { selectCompleteRecordsForModel } from './preprocessing.ts';
import type {
  ExperimentalModelId,
  MissingValuePolicy,
  PairedCohortArtifactMeta,
  TrainedModelArtifact,
} from './types.ts';

export interface PairedCohortPlan {
  config_id: FeatureConfigurationId;
  missing_value_policy: MissingValuePolicy;
  split_fingerprint: string | null;
  m4_model_id: ExperimentalModelId;
  m6_model_id: ExperimentalModelId;
  eligible_m4_count: number;
  eligible_m6_count: number;
  common_count: number;
  common_train_count: number;
  common_val_count: number;
  common_test_count: number;
  common_unassigned_count: number;
  common_group_count: number;
  train_group_count: number;
  validation_group_count: number;
  test_group_count: number;
  train_sample_ids: string[];
  validation_sample_ids: string[];
  test_sample_ids: string[];
  unassigned_sample_ids: string[];
  train_group_ids: string[];
  validation_group_ids: string[];
  test_group_ids: string[];
  m4_only_excluded_sample_ids: string[];
  m6_only_excluded_sample_ids: string[];
  naturally_identical: boolean;
  common_cohort_fingerprint: string;
  common_sample_id_set: Set<string>;
}

export interface PairedComparisonDeltaMetrics {
  delta_auroc: number | null;
  delta_average_precision: number | null;
  delta_log_loss_reduction: number | null; // LL(M4) - LL(M6); positive => M6 lower log-loss
  delta_brier_reduction: number | null; // Brier(M4) - Brier(M6); positive => M6 lower Brier
  delta_balanced_accuracy: number | null;
  delta_f1_score: number | null;
}

export interface PairedModelComparisonResult {
  status: 'COMPARISON_VERIFIED' | 'COMPARISON_BLOCKED';
  verified: boolean;
  comparative_conclusions_allowed: boolean;
  m4_model_id: string;
  m6_model_id: string;
  m4_experimental_id: ExperimentalModelId;
  m6_experimental_id: ExperimentalModelId;
  common_cohort_fingerprint: string | null;
  checks: {
    identical_dataset_and_split: boolean;
    identical_config_and_embedding: boolean;
    identical_lambda: boolean;
    identical_policies_and_alpha_grid: boolean;
    identical_train_ids: boolean;
    identical_val_ids: boolean;
    identical_test_ids: boolean;
    identical_group_counts: boolean;
    common_cohort_fingerprint_matched: boolean;
  };
  sample_counts: {
    m4_train: number;
    m4_val: number;
    m4_test: number;
    m6_train: number;
    m6_val: number;
    m6_test: number;
  };
  blocking_reasons: string[];
  delta_validation: PairedComparisonDeltaMetrics | null;
  delta_test: PairedComparisonDeltaMetrics | null;
  exploratory_note: string | null;
}

export function computeCommonCohortFingerprint(params: {
  config_id: FeatureConfigurationId;
  missing_value_policy: MissingValuePolicy;
  split_fingerprint: string | null;
  train_sample_ids: string[];
  validation_sample_ids: string[];
  test_sample_ids: string[];
  train_group_ids?: string[];
  validation_group_ids?: string[];
  test_group_ids?: string[];
}): string {
  return crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        cohort_schema_version: 'phase6.3a-paired-cohort-v1',
        config_id: params.config_id,
        missing_value_policy: params.missing_value_policy,
        split_fingerprint: params.split_fingerprint || null,
        train_sample_ids: [...params.train_sample_ids].sort(),
        validation_sample_ids: [...params.validation_sample_ids].sort(),
        test_sample_ids: [...params.test_sample_ids].sort(),
        train_group_ids: [...(params.train_group_ids || [])].sort(),
        validation_group_ids: [...(params.validation_group_ids || [])].sort(),
        test_group_ids: [...(params.test_group_ids || [])].sort(),
      })
    )
    .digest('hex');
}

export function computePairedM4M6Cohort(params: {
  records: PersistedFeatureRecord[];
  configId: FeatureConfigurationId;
  missingPolicy: MissingValuePolicy;
  splitFingerprint: string | null;
  m4ColumnsOverride?: string[];
  m6ColumnsOverride?: string[];
  relationalVersionId?: string;
}): PairedCohortPlan {
  const {
    records,
    configId,
    missingPolicy,
    splitFingerprint,
    m4ColumnsOverride,
    m6ColumnsOverride,
    relationalVersionId,
  } = params;
  const m4Id: ExperimentalModelId = configId === 'sct' ? 'M4-SCT' : 'M4-ST';
  const m6Id: ExperimentalModelId = configId === 'sct' ? 'M6-SCT' : 'M6-ST';

  const m4Eligible = selectCompleteRecordsForModel(records, m4Id, missingPolicy, m4ColumnsOverride).eligible;
  const m6Eligible = selectCompleteRecordsForModel(records, m6Id, missingPolicy, m6ColumnsOverride).eligible;

  const m4Set = new Set(m4Eligible.map((r) => r.sample_id));
  const m6Set = new Set(m6Eligible.map((r) => r.sample_id));

  const commonRecords = records.filter(
    (r) => m4Set.has(r.sample_id) && m6Set.has(r.sample_id)
  );
  const commonSet = new Set(commonRecords.map((r) => r.sample_id));

  const trainRecs = commonRecords.filter((r) => r.split_assignment === 'train');
  const valRecs = commonRecords.filter((r) => r.split_assignment === 'validation');
  const testRecs = commonRecords.filter((r) => r.split_assignment === 'test');
  const unassignedRecs = commonRecords.filter((r) => r.split_assignment === 'unassigned');

  const trainIds = trainRecs.map((r) => r.sample_id).sort();
  const valIds = valRecs.map((r) => r.sample_id).sort();
  const testIds = testRecs.map((r) => r.sample_id).sort();
  const unassignedIds = unassignedRecs.map((r) => r.sample_id).sort();

  const trainGroupIds = Array.from(new Set(trainRecs.map((r) => r.group_id))).sort();
  const valGroupIds = Array.from(new Set(valRecs.map((r) => r.group_id))).sort();
  const testGroupIds = Array.from(new Set(testRecs.map((r) => r.group_id))).sort();

  const m4OnlyExcluded = m4Eligible
    .filter((r) => !commonSet.has(r.sample_id))
    .map((r) => r.sample_id)
    .sort();
  const m6OnlyExcluded = m6Eligible
    .filter((r) => !commonSet.has(r.sample_id))
    .map((r) => r.sample_id)
    .sort();

  const fingerprint = computeCommonCohortFingerprint({
    config_id: configId,
    missing_value_policy: missingPolicy,
    split_fingerprint: splitFingerprint,
    train_sample_ids: trainIds,
    validation_sample_ids: valIds,
    test_sample_ids: testIds,
    train_group_ids: trainGroupIds,
    validation_group_ids: valGroupIds,
    test_group_ids: testGroupIds,
  });

  return {
    config_id: configId,
    missing_value_policy: missingPolicy,
    split_fingerprint: splitFingerprint,
    m4_model_id: m4Id,
    m6_model_id: m6Id,
    eligible_m4_count: m4Eligible.length,
    eligible_m6_count: m6Eligible.length,
    common_count: commonRecords.length,
    common_train_count: trainIds.length,
    common_val_count: valIds.length,
    common_test_count: testIds.length,
    common_unassigned_count: unassignedIds.length,
    common_group_count: new Set(commonRecords.map((r) => r.group_id)).size,
    train_group_count: trainGroupIds.length,
    validation_group_count: valGroupIds.length,
    test_group_count: testGroupIds.length,
    train_sample_ids: trainIds,
    validation_sample_ids: valIds,
    test_sample_ids: testIds,
    unassigned_sample_ids: unassignedIds,
    train_group_ids: trainGroupIds,
    validation_group_ids: valGroupIds,
    test_group_ids: testGroupIds,
    m4_only_excluded_sample_ids: m4OnlyExcluded,
    m6_only_excluded_sample_ids: m6OnlyExcluded,
    naturally_identical: m4OnlyExcluded.length === 0 && m6OnlyExcluded.length === 0,
    common_cohort_fingerprint: fingerprint,
    common_sample_id_set: commonSet,
  };
}

export function buildPairedCohortArtifactMeta(
  plan: PairedCohortPlan,
  enforced: boolean
): PairedCohortArtifactMeta {
  return {
    mode: enforced ? 'strict_common_cohort' : 'independent',
    enforced_common_cohort: enforced,
    common_cohort_fingerprint: plan.common_cohort_fingerprint,
    eligible_m4_count: plan.eligible_m4_count,
    eligible_m6_count: plan.eligible_m6_count,
    common_sample_count: plan.common_count,
    excluded_from_m4_count: plan.m4_only_excluded_sample_ids.length,
    excluded_from_m6_count: plan.m6_only_excluded_sample_ids.length,
    excluded_m4_sample_ids: plan.m4_only_excluded_sample_ids,
    excluded_m6_sample_ids: plan.m6_only_excluded_sample_ids,
  };
}

function sortedArraysEqual(a: string[], b: string[]): boolean {
  const sa = [...a].sort();
  const sb = [...b].sort();
  return sa.length === sb.length && sa.every((v, idx) => v === sb[idx]);
}

function diffMetrics(
  m4: TrainedModelArtifact['validation_metrics'],
  m6: TrainedModelArtifact['validation_metrics']
): PairedComparisonDeltaMetrics | null {
  if (!m4 || !m6) return null;
  const sub = (a: number | null, b: number | null): number | null =>
    a !== null && b !== null && Number.isFinite(a) && Number.isFinite(b)
      ? parseFloat((a - b).toFixed(6))
      : null;

  return {
    delta_auroc: sub(m6.auroc, m4.auroc),
    delta_average_precision: sub(m6.average_precision, m4.average_precision),
    delta_log_loss_reduction: sub(m4.log_loss, m6.log_loss),
    delta_brier_reduction: sub(m4.brier_score, m6.brier_score),
    delta_balanced_accuracy: sub(m6.balanced_accuracy, m4.balanced_accuracy),
    delta_f1_score: sub(m6.f1_score, m4.f1_score),
  };
}

export function verifyPairedModelComparison(
  m4: TrainedModelArtifact,
  m6: TrainedModelArtifact
): PairedModelComparisonResult {
  const blockingReasons: string[] = [];

  const identicalDatasetAndSplit =
    m4.dataset_id === m6.dataset_id &&
    (m4.split_fingerprint || null) === (m6.split_fingerprint || null);
  if (!identicalDatasetAndSplit) {
    blockingReasons.push(
      `Dataset or split mismatch (M4: ${m4.dataset_id}/${m4.split_fingerprint}, M6: ${m6.dataset_id}/${m6.split_fingerprint}).`
    );
  }

  const m4Version = m4.relational_version_id || 'rv1';
  const m6Version = m6.relational_version_id || 'rv1';
  if (m4Version !== m6Version) {
    blockingReasons.push(
      `Relational math version mismatch (M4: ${m4Version}, M6: ${m6Version}). Paired comparison requires identical relational mathematics version.`
    );
  }

  const identicalConfigAndEmbedding =
    m4.config_id === m6.config_id &&
    m4.embedding_model === m6.embedding_model &&
    m4Version === m6Version;
  if (!identicalConfigAndEmbedding) {
    blockingReasons.push(
      `Config, embedding model, or relational version mismatch (M4: ${m4.config_id}/${m4.embedding_model}/${m4Version}, M6: ${m6.config_id}/${m6.embedding_model}/${m6Version}).`
    );
  }

  const identicalLambda = m4.relational_lambda === m6.relational_lambda;
  if (!identicalLambda) {
    blockingReasons.push(
      `Relational lambda mismatch (M4: ${m4.relational_lambda}, M6: ${m6.relational_lambda}).`
    );
  }

  const m4Alphas = m4.training_hyperparameters.alpha_grid_evaluated.map((a) => a.alpha).sort((a, b) => a - b);
  const m6Alphas = m6.training_hyperparameters.alpha_grid_evaluated.map((a) => a.alpha).sort((a, b) => a - b);
  const sameAlphaGrid =
    m4Alphas.length === m6Alphas.length && m4Alphas.every((v, idx) => v === m6Alphas[idx]);

  const identicalPoliciesAndAlphaGrid =
    m4.training_hyperparameters.class_weight_policy === m6.training_hyperparameters.class_weight_policy &&
    m4.training_hyperparameters.missing_value_policy === m6.training_hyperparameters.missing_value_policy &&
    m4.optimization.optimizer === m6.optimization.optimizer &&
    sameAlphaGrid;

  if (!identicalPoliciesAndAlphaGrid) {
    blockingReasons.push(
      `Optimization or preprocessing policy mismatch between ${m4.experimental_model_id} and ${m6.experimental_model_id}.`
    );
  }

  const identicalTrainIds = sortedArraysEqual(m4.training_sample_ids, m6.training_sample_ids);
  if (!identicalTrainIds) {
    blockingReasons.push(
      `Training sample cohort mismatch (${m4.experimental_model_id}=${m4.training_sample_ids.length} vs ${m6.experimental_model_id}=${m6.training_sample_ids.length} samples).`
    );
  }

  const identicalValIds = sortedArraysEqual(m4.validation_sample_ids, m6.validation_sample_ids);
  if (!identicalValIds) {
    blockingReasons.push(
      `Validation sample cohort mismatch (${m4.experimental_model_id}=${m4.validation_sample_ids.length} vs ${m6.experimental_model_id}=${m6.validation_sample_ids.length} samples).`
    );
  }

  const identicalTestIds = sortedArraysEqual(m4.test_sample_ids, m6.test_sample_ids);
  if (!identicalTestIds) {
    blockingReasons.push(
      `Test sample cohort mismatch (${m4.experimental_model_id}=${m4.test_sample_ids.length} vs ${m6.experimental_model_id}=${m6.test_sample_ids.length} samples).`
    );
  }

  const identicalGroupCounts =
    m4.training_group_count === m6.training_group_count &&
    m4.validation_group_count === m6.validation_group_count &&
    m4.test_group_count === m6.test_group_count;
  if (!identicalGroupCounts) {
    blockingReasons.push(
      `Group partition count mismatch (M4=${m4.training_group_count}/${m4.validation_group_count}/${m4.test_group_count}, M6=${m6.training_group_count}/${m6.validation_group_count}/${m6.test_group_count}).`
    );
  }

  const fpM4 = m4.paired_cohort?.common_cohort_fingerprint || null;
  const fpM6 = m6.paired_cohort?.common_cohort_fingerprint || null;
  const commonFingerprintMatched = Boolean(fpM4 && fpM6 && fpM4 === fpM6);

  if (!commonFingerprintMatched && identicalTrainIds && identicalValIds && identicalTestIds) {
    // Allow fallback verification only if both artifacts explicitly lack the new field? No: Task 1 requires persisted common cohort fingerprint!
    blockingReasons.push(
      'Missing or mismatched persisted common_cohort_fingerprint on paired artifacts (legacy Phase 6.2 exploratory artifacts must be retained as exploratory evidence).'
    );
  }

  const verified = blockingReasons.length === 0;

  const m4Test =
    m4.test_evaluation_separated.evaluated
      ? m4.test_evaluation_separated.calibrated_metrics || m4.test_evaluation_separated.raw_metrics
      : null;
  const m6Test =
    m6.test_evaluation_separated.evaluated
      ? m6.test_evaluation_separated.calibrated_metrics || m6.test_evaluation_separated.raw_metrics
      : null;

  return {
    status: verified ? 'COMPARISON_VERIFIED' : 'COMPARISON_BLOCKED',
    verified,
    comparative_conclusions_allowed: verified,
    m4_model_id: m4.model_id,
    m6_model_id: m6.model_id,
    m4_experimental_id: m4.experimental_model_id,
    m6_experimental_id: m6.experimental_model_id,
    common_cohort_fingerprint: commonFingerprintMatched ? fpM4 : null,
    checks: {
      identical_dataset_and_split: identicalDatasetAndSplit,
      identical_config_and_embedding: identicalConfigAndEmbedding,
      identical_lambda: identicalLambda,
      identical_policies_and_alpha_grid: identicalPoliciesAndAlphaGrid,
      identical_train_ids: identicalTrainIds,
      identical_val_ids: identicalValIds,
      identical_test_ids: identicalTestIds,
      identical_group_counts: identicalGroupCounts,
      common_cohort_fingerprint_matched: commonFingerprintMatched,
    },
    sample_counts: {
      m4_train: m4.training_sample_ids.length,
      m4_val: m4.validation_sample_ids.length,
      m4_test: m4.test_sample_ids.length,
      m6_train: m6.training_sample_ids.length,
      m6_val: m6.validation_sample_ids.length,
      m6_test: m6.test_sample_ids.length,
    },
    blocking_reasons: blockingReasons,
    delta_validation: verified ? diffMetrics(m4.validation_metrics, m6.validation_metrics) : null,
    delta_test: verified && m4Test && m6Test ? diffMetrics(m4Test, m6Test) : null,
    exploratory_note: verified
      ? null
      : 'Comparative research conclusions are BLOCKED because paired cohort verification failed. Retain mismatched artifacts solely as exploratory Phase 6.2 evidence.',
  };
}
