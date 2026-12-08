/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Machine Learning Detector Types & Persisted Artifact Contracts
 */

import type { FeatureConfigurationId } from '../features.ts';

export type ReadinessLevel =
  | 'SMOKE_TEST_ONLY'
  | 'PRELIMINARY_RESEARCH'
  | 'RESEARCH_EVALUATION_READY'
  | 'BLOCKED';

export type ExperimentalModelId =
  | 'M1-C'
  | 'M2-S'
  | 'M3-T'
  | 'M4-ST'
  | 'M5-ST'
  | 'M6-ST'
  | 'M7-ST'
  | 'M4-SCT'
  | 'M5-SCT'
  | 'M6-SCT'
  | 'M7-SCT';

export type ExperimentalModelFamily =
  | 'single_signal'
  | 'marginal'
  | 'relational'
  | 'combined'
  | 'calibrated';

export interface ExperimentalModelSpec {
  model_id: ExperimentalModelId;
  registry_version: string;
  config_id: FeatureConfigurationId;
  family: ExperimentalModelFamily;
  description: string;
  feature_columns: string[];
  marginal_columns: string[];
  relational_columns: string[];
  wraps_base_model?: ExperimentalModelId;
  requires_confidence: boolean;
}

export interface SplitPartitionReadinessStats {
  total: number;
  eligible: number;
  positive: number;
  negative: number;
  distinct_groups: number;
  has_both_classes: boolean;
}

export interface TrainingReadinessAssessment {
  assessed_at: string;
  job_id: string;
  dataset_id: string;
  dataset_name: string;
  dataset_fingerprint: string | null;
  split_fingerprint: string | null;
  extraction_job_fingerprint: string;
  feature_config_id: FeatureConfigurationId;
  embedding_model: string;
  is_demo_synthetic: boolean;
  readiness_level: ReadinessLevel;
  smoke_test_executable: boolean;
  scientific_training_executable: boolean;
  hyperparameter_tuning_feasible: boolean;
  total_records: number;
  total_eligible_samples: number;
  positive_count: number;
  negative_count: number;
  distinct_groups_count: number;
  missing_or_degenerate_excluded_count: number;
  duplicate_leakage_detected: boolean;
  group_leakage_detected: boolean;
  paired_m4_m6_identical: boolean;
  paired_m4_m6_sample_count: number;
  paired_m4_m6_common_fingerprint?: string;
  paired_m4_m6_m4_eligible_count?: number;
  paired_m4_m6_m6_eligible_count?: number;
  paired_m4_m6_m4_only_excluded?: number;
  paired_m4_m6_m6_only_excluded?: number;
  paired_m4_m6_split_counts?: {
    train: number;
    validation: number;
    test: number;
    unassigned: number;
  };
  splits: {
    train: SplitPartitionReadinessStats;
    validation: SplitPartitionReadinessStats;
    test: SplitPartitionReadinessStats;
    unassigned: SplitPartitionReadinessStats;
  };
  m7_calibration_readiness: {
    ready: boolean;
    strategy: 'grouped_out_of_fold' | 'dedicated_calibration_split' | 'unavailable';
    available_samples: number;
    available_groups: number;
    positive_count: number;
    negative_count: number;
    blocking_reasons: string[];
  };
  operational_safeguard_notes: string[];
  blockers: string[];
  warnings: string[];
  models: Array<{
    model_id: ExperimentalModelId;
    config_id: FeatureConfigurationId;
    family: ExperimentalModelFamily;
    feature_count: number;
    feature_columns: string[];
    executable_smoke: boolean;
    executable_scientific: boolean;
    status: 'READY' | 'SMOKE_ONLY' | 'BLOCKED';
    blocking_reason: string | null;
  }>;
}

export type MissingValuePolicy = 'strict_complete_case' | 'training_median_imputation';

export type PairedComparisonMode = 'strict_common_cohort' | 'independent';

export interface PairedCohortArtifactMeta {
  mode: PairedComparisonMode;
  enforced_common_cohort: boolean;
  common_cohort_fingerprint: string;
  eligible_m4_count: number;
  eligible_m6_count: number;
  common_sample_count: number;
  excluded_from_m4_count: number;
  excluded_from_m6_count: number;
  excluded_m4_sample_ids: string[];
  excluded_m6_sample_ids: string[];
}

export interface FittedPreprocessor {
  schema_version: string;
  feature_names: string[];
  missing_value_policy: MissingValuePolicy;
  fitted_on_sample_count: number;
  fitted_on_split: 'train';
  means: number[];
  stds: number[];
  medians: number[];
  zero_variance_features: string[];
  dropped_or_unscaled_indices: number[];
  pruned_features?: Array<{ column: string; reason: string }>;
}

export type ClassWeightPolicy = 'none' | 'balanced';

export interface LogisticRegressionTrainingConfig {
  alpha: number;
  regularize_intercept: false;
  learning_rate_initial: number;
  max_iterations: number;
  tolerance: number;
  class_weight_policy: ClassWeightPolicy;
  class_weights: { negative: number; positive: number };
}

export interface LogisticRegressionResult {
  weights: number[];
  intercept: number;
  iterations: number;
  converged: boolean;
  initial_loss: number;
  final_loss: number;
  gradient_norm: number;
  loss_history: number[];
  optimizer: 'full_batch_armijo_gd';
  initialization: 'zeros';
  config: LogisticRegressionTrainingConfig;
}

export interface PlattCalibratorArtifact {
  status: 'AVAILABLE' | 'UNAVAILABLE';
  method: 'platt_scaling';
  unavailable_reason: string | null;
  slope_a: number | null;
  intercept_c: number | null;
  calibration_strategy: 'grouped_out_of_fold' | 'dedicated_calibration_split' | 'none';
  calibration_sample_count: number;
  calibration_group_count: number;
  calibration_positive_count: number;
  calibration_negative_count: number;
  calibration_fingerprint: string | null;
  converged: boolean;
  calibrator_loss: number | null;
}

export type ThresholdPolicy =
  | 'fixed_0_5'
  | 'val_max_f1'
  | 'val_max_balanced_accuracy'
  | 'val_precision_floor';

export interface ThresholdSelectionArtifact {
  policy: ThresholdPolicy;
  selected_threshold: number;
  selected_on_split: 'validation' | 'default_fallback';
  validation_sample_count: number;
  criterion_value: number | null;
  notes: string;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface CalibrationBinSummary {
  bin_index: number;
  bin_start: number;
  bin_end: number;
  count: number;
  mean_predicted_prob: number | null;
  empirical_positive_rate: number | null;
}

export interface EvaluationMetricsReport {
  split_name: string;
  probability_source: 'raw_sigmoid' | 'platt_calibrated' | 'baseline_constant' | 'baseline_majority' | 'baseline_length';
  sample_count: number;
  positive_count: number;
  negative_count: number;
  prevalence: number | null;
  threshold_used: number;
  confusion_matrix: ConfusionMatrix;
  accuracy: number | null;
  balanced_accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1_score: number | null;
  specificity: number | null;
  auroc: number | null;
  average_precision: number | null;
  log_loss: number | null;
  brier_score: number | null;
  ece_10_bins: number | null;
  calibration_bins: CalibrationBinSummary[];
  undefined_metric_reasons: Record<string, string>;
}

export interface LearnedCoefficientEntry {
  feature_name: string;
  group: 'marginal_B' | 'relational_R';
  weight: number;
  abs_weight: number;
  training_mean: number;
  training_std: number;
  zero_variance: boolean;
}

export interface TrainedModelArtifact {
  artifact_schema_version: string;
  model_id: string;
  experimental_model_id: ExperimentalModelId;
  config_id: FeatureConfigurationId;
  family: ExperimentalModelFamily;
  algorithm: 'l2_logistic_regression' | 'platt_calibrated_l2_logistic_regression';
  registry_version: string;
  feature_schema_version: string;
  signal_schema_version: string;
  feature_names: string[];
  marginal_feature_names: string[];
  relational_feature_names: string[];
  embedding_provider: 'gemini';
  embedding_model: string;
  relational_lambda: number;
  dataset_id: string;
  dataset_name: string;
  dataset_origin_type: string;
  is_demo_synthetic: boolean;
  dataset_fingerprint: string | null;
  extraction_job_id: string;
  extraction_job_fingerprint: string;
  split_fingerprint: string | null;
  training_job_id: string;
  training_sample_ids: string[];
  validation_sample_ids: string[];
  test_sample_ids: string[];
  training_group_count: number;
  validation_group_count: number;
  test_group_count: number;
  paired_cohort?: PairedCohortArtifactMeta;
  relational_version_id?: string;
  development_only_test_locked?: boolean;
  split_test_partition_locked?: boolean;
  training_reference_norm_artifact_id?: string | null;
  pruning_summary?: {
    initial_feature_count: number;
    retained_feature_count: number;
    removed_columns: Array<{ column: string; category: string; reason: string }>;
  };
  preprocessing: FittedPreprocessor;
  coefficients: number[];
  intercept: number;
  coefficient_table: LearnedCoefficientEntry[];
  training_hyperparameters: {
    selected_alpha: number;
    alpha_grid_evaluated: Array<{
      alpha: number;
      validation_log_loss: number | null;
      train_loss: number;
      converged: boolean;
    }>;
    selection_criterion: 'validation_log_loss' | 'fixed_smoke_default';
    regularize_intercept: false;
    class_weight_policy: ClassWeightPolicy;
    class_weights: { negative: number; positive: number };
    missing_value_policy: MissingValuePolicy;
  };
  optimization: {
    optimizer: 'full_batch_armijo_gd';
    initialization: 'zeros';
    iterations: number;
    max_iterations: number;
    tolerance: number;
    converged: boolean;
    initial_loss: number;
    final_loss: number;
    gradient_norm: number;
    loss_history: number[];
  };
  calibration: PlattCalibratorArtifact;
  threshold: ThresholdSelectionArtifact;
  validation_metrics: EvaluationMetricsReport | null;
  validation_calibrated_metrics: EvaluationMetricsReport | null;
  baselines_validation: {
    majority_class: EvaluationMetricsReport | null;
    constant_prevalence: EvaluationMetricsReport | null;
    response_length_only: EvaluationMetricsReport | null;
  };
  test_evaluation_separated: {
    evaluated: boolean;
    evaluation_timestamp: string | null;
    raw_metrics: EvaluationMetricsReport | null;
    calibrated_metrics: EvaluationMetricsReport | null;
    warning: string;
  };
  research_readiness_status: ReadinessLevel;
  limitations: string[];
  training_timestamp: string;
  model_artifact_fingerprint: string;
  llm_generation_calls: 0;
  embedding_api_calls: 0;
}

export interface FeatureContributionEntry {
  feature_name: string;
  group: 'marginal_B' | 'relational_R';
  raw_value: number;
  transformed_value: number;
  learned_weight: number;
  contribution: number;
}

export interface PredictionResult {
  status: 'PREDICTED' | 'INELIGIBLE' | 'INSUFFICIENT_SIGNAL' | 'INCOMPATIBLE_MODEL';
  status_reason: string;
  model_id: string;
  experimental_model_id: ExperimentalModelId;
  config_id: FeatureConfigurationId;
  embedding_model: string;
  raw_probability: number | null;
  calibrated_probability: number | null;
  active_probability: number | null;
  probability_label: string;
  decision_threshold: number;
  predicted_label: 0 | 1 | null;
  predicted_label_description: string;
  calibration_status: 'AVAILABLE' | 'UNAVAILABLE';
  research_readiness_status: ReadinessLevel;
  domain_compatibility: {
    in_training_domain: boolean;
    training_dataset_name: string;
    training_origin_type: string;
    notice: string;
  };
  interpretability: {
    intercept: number;
    marginal_contribution_sum: number;
    relational_contribution_sum: number;
    reconstructed_logit: number;
    actual_logit: number;
    reconstruction_error: number;
    feature_contributions: FeatureContributionEntry[];
  } | null;
  limitations: string[];
}

export type TrainingJobStatus =
  | 'QUEUED'
  | 'RUNNING'
  | 'COMPLETED'
  | 'FAILED';

export interface TrainingJobRecord {
  training_job_id: string;
  training_config_fingerprint: string;
  extraction_job_id: string;
  dataset_id: string;
  dataset_name: string;
  feature_config_id: FeatureConfigurationId;
  embedding_model: string;
  requested_models: ExperimentalModelId[];
  alpha_grid: number[];
  class_weight_policy: ClassWeightPolicy;
  threshold_policy: ThresholdPolicy;
  missing_value_policy: MissingValuePolicy;
  allow_smoke_test_training: boolean;
  readiness_level: ReadinessLevel;
  status: TrainingJobStatus;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
  progress: {
    total_models: number;
    completed_models: number;
    current_model: ExperimentalModelId | null;
    percent: number;
  };
  trained_model_ids: string[];
  blocked_models: Array<{ model_id: ExperimentalModelId; reason: string }>;
  paired_comparison_mode?: PairedComparisonMode;
  relational_version_id?: string;
  development_only?: boolean;
  paired_m4_m6_verification: {
    verified: boolean;
    m4_model_id: string | null;
    m6_model_id: string | null;
    identical_train_ids: boolean;
    identical_val_ids: boolean;
    identical_test_ids: boolean;
    shared_sample_count: number;
    common_cohort_fingerprint?: string | null;
    identical_config_and_policies?: boolean;
    comparative_conclusions_allowed?: boolean;
    blocking_reasons?: string[];
  } | null;
  error: string | null;
  llm_generation_calls: 0;
  embedding_api_calls: 0;
}
