/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * CrossSignal Dataset Engineering & Canonical Research Schema Types — Phase 5–6.1
 * Enforces strictly typed, versioned data contracts for benchmark datasets,
 * label provenance, quality flags, dataset profiling, and grouped split plans.
 */

import type { GenerateResult, ResponseOriginType } from '../types.ts';

export const CANONICAL_SCHEMA_VERSION = "1.0.0";
export const RESEARCH_SCHEMA_VERSION = "1.1.0";

export type LabelCategory =
  | 'factual_correctness'
  | 'unsupported_grounded_claim'
  | 'context_contradiction'
  | 'benchmark_hallucination'
  | 'synthetic_demo_label'
  | 'unknown';

/**
 * Span-level annotation preserved from source datasets (e.g. RAGTruth).
 */
export interface HallucinationSpan {
  start_char: number;
  end_char: number;
  text: string;
  label_type: string; // e.g., 'Evident Conflict', 'Subtle Baseless Info', 'contradiction'
  due_to_null?: boolean;
  implicit_true?: boolean;
  metadata?: Record<string, unknown>;
}

/**
 * Canonical Sample Record: Exactly one response per record.
 * Distinguishes unknown/ambiguous labels (null) from negative labels (0).
 */
export interface CanonicalSampleRecord {
  sample_id: string; // Stable unique response identifier
  group_id: string; // Grouping identifier (question slug, source_id, or doc_id)
  response_text: string; // Exact original response text (no silent normalization)
  hallucinated: 0 | 1 | null; // 0 = correct, 1 = hallucinated, null = unknown/ambiguous
  dataset_id: string; // Dataset identifier (e.g. 'halueval', 'ragtruth')
  dataset_version?: string;
  source_record_id?: string; // Original ID in upstream benchmark file
  prompt?: string; // Original user query / prompt (never enters detector predictors)
  label_source: string; // Provenance of label
  label_definition: string; // Exact definition of label semantics
  label_category?: LabelCategory;
  source_model?: string; // Generator model if known (e.g. 'gpt-4-0613', 'mistral-7B-instruct')
  origin_type?: ResponseOriginType;
  domain?: string; // e.g. 'Summary', 'QA', 'Data2txt', 'general_query'
  task_type?: string; // e.g. 'summarization', 'qa', 'dialogue'
  context?: string; // Grounding reference or retrieved context (metadata only)
  source_split?: string; // Original source split ('train' | 'dev' | 'test')
  token_logprobs_metadata?: GenerateResult['candidate_metadata']; // Only when genuinely captured externally
  confidence_metadata_source?: string;
  quality_flags: string[]; // Quality tags (e.g., 'REFUSAL', 'TRUNCATED', 'AMBIGUOUS_LABEL')
  hallucination_spans?: HallucinationSpan[];
  import_timestamp?: string;
  source_fingerprint?: string;
  metadata?: Record<string, unknown>;
}

/**
 * Dataset Ingestion & Validation Summary Statistics.
 */
export interface DatasetStatistics {
  total_raw_records: number;
  valid_records: number;
  positive_count: number; // H = 1
  negative_count: number; // H = 0
  unknown_label_count: number; // H = null
  excluded_count: number;
  exclusion_reasons: Record<string, number>;
  duplicate_responses_count: number;
  distinct_groups_count: number;
  quality_flags_summary: Record<string, number>;
  domain_coverage: Record<string, number>;
  model_coverage: Record<string, number>;
  average_word_count: number;
}

export type DatasetOriginType =
  | 'demo_seed_dataset'
  | 'imported_benchmark'
  | 'custom_upload';

export interface OfficialBenchmarkSourceInfo {
  benchmark_name: string;
  repository_url: string;
  required_files: string[];
  schema_notes: string;
  subset_limit?: number;
  selection_procedure?: 'head_stream' | 'grouped_representative' | 'grouped_balanced';
  selection_seed?: number;
  pool_lines_scanned?: number;
  pool_prevalence?: number;
  selected_prevalence?: number;
  prevalence_note?: string;
  excluded_overlap_stats?: {
    excluded_dataset_ids: string[];
    candidate_lines_excluded: number;
    excluded_group_keys: number;
  };
}

/**
 * Reproducibility Manifest for an imported dataset.
 */
export interface DatasetManifest {
  manifest_version: string;
  dataset_id: string;
  dataset_version?: string;
  name: string;
  origin_type: DatasetOriginType;
  is_demo_synthetic?: boolean;
  source_format: 'csv' | 'json' | 'jsonl';
  file_checksum_sha256: string;
  canonical_schema_version: string;
  research_schema_version?: string;
  import_timestamp: string;
  source_version?: string;
  official_source_info?: OfficialBenchmarkSourceInfo;
  statistics: DatasetStatistics;
  label_mapping_policy: string;
  grouping_policy: string;
  exclusion_policy: string;
  confidence_free_mode_supported: boolean;
  active_split_id?: string;
}

/**
 * Summary for an individual split partition.
 */
export interface SplitPartitionSummary {
  name: 'train' | 'validation' | 'test';
  group_count: number;
  sample_count: number;
  positive_count: number;
  negative_count: number;
  unknown_count: number;
  positive_ratio: number;
  sample_ids: string[];
}

export interface LockedEvaluationAudit {
  excluded_dataset_ids: string[];
  excluded_group_count: number;
  excluded_sample_count: number;
  excluded_prompt_count: number;
  excluded_response_sha_count: number;
  zero_group_overlap: boolean;
  zero_sample_overlap: boolean;
  zero_prompt_overlap: boolean;
  zero_response_sha_overlap: boolean;
  locked_test_fingerprint: string;
  locked_at: string;
}

/**
 * Reproducible Leakage-Safe Grouped Split Plan.
 */
export interface GroupedSplitPlan {
  split_id: string;
  split_fingerprint?: string;
  dataset_id: string;
  created_at: string;
  random_seed: number;
  algorithm: 'stratified_group' | 'hash_group' | 'official_source_split';
  respected_source_splits?: boolean;
  target_ratios: { train: number; validation: number; test: number };
  group_leakage_detected: boolean;
  exact_duplicate_leakage_detected: boolean;
  near_duplicate_leakage_detected: boolean;
  stratification_status: 'optimal' | 'imbalanced_fallback' | 'impossible';
  test_partition_locked?: boolean;
  locked_evaluation_audit?: LockedEvaluationAudit;
  partitions: {
    train: SplitPartitionSummary;
    validation: SplitPartitionSummary;
    test: SplitPartitionSummary;
  };
  audit_log: string[];
}

/**
 * Dataset Validation & Pre-Extraction Eligibility Profile Report (Phase 6.1).
 */
export interface DatasetProfileReport {
  dataset_id: string;
  profiled_at: string;
  is_demo_synthetic: boolean;
  origin_type: DatasetOriginType;
  total_records: number;
  valid_labeled_records: number;
  excluded_unlabeled_records: number;
  exclusion_reasons: Record<string, number>;
  positive_count: number;
  negative_count: number;
  unknown_label_count: number;
  class_distribution: {
    positive_ratio: number;
    negative_ratio: number;
  };
  duplicate_response_count: number;
  duplicate_prompt_count: number;
  distinct_groups_count: number;
  word_count_distribution: {
    min: number;
    median: number;
    p90: number;
    max: number;
    mean: number;
  };
  unit_count_distribution: {
    min: number;
    median: number;
    p90: number;
    max: number;
    mean: number;
    histogram: {
      unit_0: number;
      unit_1: number;
      unit_2: number;
      unit_3_plus: number;
    };
  };
  confidence_metadata_available_count: number;
  confidence_metadata_available_ratio: number;
  potential_eligibility: {
    st_eligible_candidate_count: number;
    sct_eligible_candidate_count: number;
    ineligible_candidate_count: number;
    ineligible_reasons: Record<string, number>;
  };
  suitability_warnings: string[];
  recommended_for_st_experiment: boolean;
  recommended_for_sct_experiment: boolean;
}

export interface PilotSelectionResult {
  dataset_id: string;
  seed: number;
  requested_limit: number;
  actual_count: number;
  selection_policy: string;
  selected_sample_ids: string[];
  selected_group_count: number;
  positive_count: number;
  negative_count: number;
}

/**
 * Custom Column Mapping configuration for user-supplied datasets.
 */
export interface ColumnMappingConfig {
  sample_id_col?: string;
  group_id_col?: string;
  response_text_col: string;
  prompt_col?: string;
  hallucinated_col?: string;
  label_true_values?: string[]; // e.g. ['yes', 'true', '1']
  label_false_values?: string[]; // e.g. ['no', 'false', '0']
  context_col?: string;
  source_model_col?: string;
  domain_col?: string;
  task_type_col?: string;
  source_split_col?: string;
}
