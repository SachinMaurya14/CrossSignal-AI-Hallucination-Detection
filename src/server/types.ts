/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * CrossSignal Typed Data Contracts — Phase 2–6.0
 * Research schema for provider-independent generation, segmentation, alignment, and signals.
 */

export const SIGNAL_SCHEMA_VERSION = "1.1.0";

/** Generation origin taxonomy to separate genuine LLM runs from imports and demos. */
export type ResponseOriginType =
  | 'genuine_llm_generation'
  | 'imported_benchmark_record'
  | 'demo_seed_dataset'
  | 'synthetic_test_fixture';

/** Request body for single-pass generation. */
export interface GenerateRequest {
  prompt: string;
  model?: string;
  request_logprobs?: boolean;
}

/** Structured candidate token metadata preserved from provider response. */
export interface ChosenTokenMetadata {
  token: string;
  tokenId?: number;
  logProbability: number | null; // Strictly null when missing or invalid (never -999.0)
}

export interface TopCandidateToken {
  token: string;
  tokenId?: number;
  logProbability: number | null;
}

export interface CandidateStepMetadata {
  chosen?: ChosenTokenMetadata;
  topCandidates?: TopCandidateToken[];
}

/** Provider-independent normalized single-pass generation contract. */
export interface LLMGenerationProvider {
  readonly providerId: string;
  getModelCapabilities(modelName: string): {
    supports_logprobs: boolean | null;
    verified_in_environment: boolean;
  };
  generateSinglePass(params: GenerateRequest): Promise<GenerateResult>;
}

/** Complete audit record for a single LLM generation. */
export interface GenerateResult {
  origin_type?: ResponseOriginType;
  provider_id?: string;
  request_id: string;
  prompt_hash: string;
  model_name: string;
  generation_timestamp: string;
  response_text: string;
  temperature_configuration: number;
  prompt_token_count: number | null;
  candidate_token_count: number | null;
  total_token_count: number | null;
  candidate_metadata: {
    finish_reason?: string;
    avg_logprobs?: number;
    logprobs_result?: {
      chosen_candidates?: ChosenTokenMetadata[];
      top_candidates?: Array<{ candidates?: TopCandidateToken[] }>;
      log_probability_sum?: number;
    };
  } | null;
  response_logprobs_requested: boolean;
  confidence_available: boolean;
  confidence_unavailable_reason: string | null;
  generation_request_count: number;
  duration_ms: number;
  warnings: string[];
}

/** Deterministic sentence unit. */
export interface SentenceUnit {
  unit_index: number;
  text: string;
  char_start: number;
  char_end: number;
  word_count: number;
  uncertain_boundary_warning?: string;
}

/** Semantic dynamics signal (S_t) for sentence unit t. */
export interface SemanticSignalValue {
  displacement: number | null; // S_t = 1 - cos_sim(e_{t-1}, e_t). Null for t=0 or single unit.
  embedding_dimension: number | null;
  source: 'gemini_embedding';
  model: string;
}

export type ConfidenceAlignmentStatus =
  | 'VALID'
  | 'PARTIAL'
  | 'REJECTED_UNRELIABLE'
  | 'NO_LOGPROBS';

/** Token confidence dynamics signal (C_t) for sentence unit t. */
export interface ConfidenceSignalValue {
  confidence_score: number | null; // exp(mean_logprob) in [0, 1] when valid.
  mean_logprob: number | null;
  min_logprob: number | null;
  low_confidence_token_ratio: number | null;
  aligned_token_count: number;
  unaligned_token_count: number;
  alignment_coverage?: number | null; // Unit character coverage by aligned tokens in [0, 1]
  alignment_method: 'monotonic_offset_match' | 'token_span_match' | 'none';
  confidence_available: boolean;
  unavailable_reason: string | null;
}

/** Structural dynamics signal (T_t) for sentence unit t. */
export interface StructuralSignalValue {
  char_count: number;
  word_count: number;
  numeric_token_density: number;
  entity_like_density: number; // Heuristic capitalized entity-like span density.
  vocabulary_repetition: number; // 1 - (unique_words / total_words).
  punctuation_density: number;
  raw_metric_composite: number;
}

/** Per-unit multi-signal representation Z_t = (S_t, C_t, T_t). */
export interface UnitSignals {
  unit_index: number;
  text: string;
  semantic: SemanticSignalValue | null;
  confidence: ConfidenceSignalValue | null;
  structural: StructuralSignalValue | null;
}

/** Request body for POST /api/signals. */
export interface SignalExtractionRequest {
  sample_id: string;
  response_text: string;
  origin_type?: ResponseOriginType;
  generation_metadata?: GenerateResult['candidate_metadata'];
  options?: {
    include_semantic?: boolean;
    include_confidence?: boolean;
    include_structural?: boolean;
    embedding_model?: string;
  };
}

/** Response body for POST /api/signals. */
export interface SignalExtractionResult {
  schema_version: string;
  sample_id: string;
  origin_type?: ResponseOriginType;
  unit_count: number;
  units: UnitSignals[];
  signals_extracted: {
    semantic: boolean;
    confidence: boolean;
    structural: boolean;
  };
  overall_confidence_available: boolean;
  confidence_alignment?: {
    status: ConfidenceAlignmentStatus;
    token_coverage_ratio: number;
    char_coverage_ratio: number;
    matched_tokens: number;
    total_tokens: number;
    invalid_logprob_tokens: number;
    rejected_reason: string | null;
  };
  incomplete_signal_status: boolean;
  duration_ms: number;
  warnings: string[];
  embedding_usage?: {
    call_count: number;
    model: string;
    units_embedded: number;
  };
}

/** Structured standard API error. */
export interface ApiError {
  error: {
    code: string;
    message: string;
    actionable_guidance?: string;
    details?: Record<string, unknown>;
  };
}
