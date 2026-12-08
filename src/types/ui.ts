/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Shared UI types and safe HTTP/JSON client helpers for CrossSignal.
 */

import type { ModelDescriptor } from '../server/models.config.ts';
import type { FeatureExtractionOutput } from '../server/features.ts';
import type { DatasetOriginType } from '../server/dataset/types.ts';
import type { ResponseOriginType, SignalExtractionResult } from '../server/types.ts';

export type NavTab =
  | 'overview'
  | 'detect'
  | 'signals'
  | 'datasets'
  | 'results'
  | 'methodology'
  | 'advanced';

export interface ModelsSnapshotResponse {
  default_generation_model: string;
  effective_default_generation_model?: string;
  default_embedding_model: string;
  generation_models: ModelDescriptor[];
  embedding_models: ModelDescriptor[];
  any_configured_model_supports_logprobs: boolean;
}

export interface ImportedSampleContext {
  sample_id: string;
  group_id: string;
  dataset_id: string;
  dataset_name: string;
  origin_type: ResponseOriginType;
  response_text: string;
  hallucinated: 0 | 1 | null;
  label_source: string;
  source_model?: string;
  is_offline_cached?: boolean;
}

export interface OfflineDemoSampleItem {
  sample_id: string;
  extraction_job_id: string;
  dataset_id: string;
  dataset_name: string;
  origin_type: 'imported_benchmark_record';
  source_model: string | null;
  target_label: 0 | 1 | null;
  split_assignment: string;
  unit_count: number;
  response_text: string;
  response_text_preview: string;
  extraction_result: SignalExtractionResult;
  features: FeatureExtractionOutput;
}

export interface DatasetCoverageSummary {
  dataset_id: string;
  name: string;
  origin_type: DatasetOriginType;
  is_demo_synthetic: boolean;
  total_records: number;
  positive_count: number;
  negative_count: number;
  unknown_count: number;
  distinct_groups: number;
  extracted_samples: number;
  eligible_samples: number;
  pending_samples: number;
  extraction_status: string;
  extraction_job_id: string | null;
  test_partition_locked: boolean;
}

export interface ModelMetricSummary {
  auroc: number | null;
  average_precision: number | null;
  log_loss: number | null;
  brier_score: number | null;
  ece_10_bins: number | null;
  f1_score: number | null;
  balanced_accuracy: number | null;
  sample_count: number;
}

export interface SummarizedTrainedModel {
  model_id: string;
  experimental_model_id: string;
  config_id: string;
  relational_version_id: string;
  dataset_id: string;
  dataset_name: string;
  is_demo_synthetic: boolean;
  research_readiness_status: string;
  calibration_status: string;
  class_weight_policy: string;
  selected_alpha: number;
  selected_threshold: number;
  train_samples: number;
  val_samples: number;
  test_samples: number;
  paired_cohort_enforced: boolean;
  common_cohort_fingerprint: string | null;
  development_only_test_locked: boolean;
  validation_metrics: ModelMetricSummary | null;
  test_metrics: ModelMetricSummary | null;
  baselines_validation: {
    constant_prevalence_log_loss: number | null;
    response_length_auroc: number | null;
  };
  created_at: string;
}

export interface ResearchResultsSummaryResponse {
  generated_at: string;
  overview_counts: {
    total_benchmark_responses: number;
    extracted_benchmark_responses: number;
    total_datasets: number;
    trained_detectors_count: number;
    supported_configs: string[];
    sct_logprobs_supported: boolean;
  };
  datasets_coverage: DatasetCoverageSummary[];
  historical_exploratory_models: SummarizedTrainedModel[];
  paired_development_models: SummarizedTrainedModel[];
  locked_protocol: {
    protocol_id: string;
    created_at: string;
    dataset_id: string;
    dataset_name: string;
    extraction_job_id: string;
    extraction_coverage: {
      extracted_samples: number;
      eligible_samples: number;
      total_dataset_samples: number;
      status: string;
    };
    selected_candidate: {
      suite: 'primary' | 'secondary';
      relational_version_id: string;
      experimental_model_id: string;
      class_weight_policy: string;
      selected_alpha: number;
      selected_threshold: number;
      val_log_loss: number;
      val_auroc: number | null;
      val_average_precision: number | null;
      val_brier_score: number | null;
      val_ece_10_bins: number | null;
      paired_m4_val_log_loss: number;
      constant_prevalence_val_log_loss: number;
      delta_ll_vs_paired_m4: number;
      delta_ll_vs_constant: number;
      beats_paired_m4: boolean;
      beats_constant_prevalence: boolean;
      null_or_negative_result: boolean;
      selection_rationale: string;
    } | null;
    primary_cohort: {
      train_samples: number;
      train_groups: number;
      val_samples: number;
      val_groups: number;
      common_cohort_fingerprint: string;
    };
    primary_baselines_val: {
      constant_prevalence_log_loss: number | null;
      response_length_only: {
        auroc: number | null;
        log_loss: number | null;
      } | null;
    };
    primary_tuned_models: Array<{
      relational_version_id: string;
      version_short_code: string;
      experimental_model_id: string;
      class_weight_policy: string;
      selected_alpha: number;
      val_auroc: number | null;
      val_average_precision: number | null;
      val_log_loss: number | null;
      val_brier_score: number | null;
      val_ece_10_bins: number | null;
      delta_ll_vs_paired_m4: number | null;
      delta_ll_vs_constant: number | null;
    }>;
    secondary_suite: {
      available: boolean;
      cohort: { train_samples: number; val_samples: number } | null;
      constant_prevalence_log_loss: number | null;
      tuned_models: Array<{
        relational_version_id: string;
        version_short_code: string;
        experimental_model_id: string;
        class_weight_policy: string;
        selected_alpha: number;
        val_auroc: number | null;
        val_average_precision: number | null;
        val_log_loss: number | null;
        delta_ll_vs_paired_m4: number | null;
        delta_ll_vs_constant: number | null;
      }>;
      within_train_grouped_oof_check: {
        available: boolean;
        reason: string;
        fold_count: number;
        sample_count: number;
        m4_oof_log_loss: number | null;
        m6_rv5_oof_log_loss: number | null;
        delta_ll_m4_minus_m6: number | null;
      };
      unavailable_reason: string | null;
    };
    held_out_test_status: {
      test_partition_locked: boolean;
      locked_test_untouched_verified: boolean;
      total_assigned_test_samples: number;
      extracted_eligible_test_samples: number;
      extracted_test_groups: number;
      sufficient_for_confirmatory_test: boolean;
      status_note: string;
    };
  } | null;
  paired_uncertainty_controls: {
    paired_bootstrap: {
      available: boolean;
      reason: string;
      total_draws: number;
      valid_draws: number;
      group_count: number;
      sample_count: number;
      observed_delta_ll_m4_minus_m6: number | null;
      observed_delta_auroc_m6_minus_m4: number | null;
      delta_ll_mean: number | null;
      delta_ll_ci95: [number, number] | null;
      delta_auroc_mean: number | null;
      delta_auroc_ci95: [number, number] | null;
      proportion_m6_lower_log_loss: number | null;
    };
    alignment_permutation: {
      available: boolean;
      reason: string;
      permutation_count: number;
      val_sample_count: number;
      val_group_count: number;
      m4_val_log_loss: number | null;
      m6_observed_val_log_loss: number | null;
      m6_permuted_val_log_loss_mean: number | null;
      delta_ll_permuted_minus_observed: number | null;
      proportion_observed_beats_permuted: number | null;
    };
  } | null;
}

export interface ParsedApiError extends Error {
  code?: string;
  actionable?: string;
  status?: number;
  technicalDetail?: string;
}

export async function apiFetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const method = (init?.method || 'GET').toUpperCase();
  const isIdempotentGet = method === 'GET' || method === 'HEAD';
  const maxAttempts = isIdempotentGet ? 3 : 1;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const mergedHeaders = new Headers(init?.headers || {});
    if (!mergedHeaders.has('Accept')) {
      mergedHeaders.set('Accept', 'application/json');
    }

    let res: Response;
    try {
      res = await fetch(url, {
        credentials: 'include',
        cache: 'no-store',
        ...init,
        headers: mergedHeaders,
      });
    } catch (networkErr: unknown) {
      if (attempt < maxAttempts) {
        await new Promise((r) => setTimeout(r, 600 * attempt));
        continue;
      }
      const rawMsg = networkErr instanceof Error ? networkErr.message : String(networkErr);
      const err = new Error('Unable to reach the analysis server.') as ParsedApiError;
      err.code = 'SERVER_UNREACHABLE';
      err.actionable =
        'The browser could not connect to the backend server. Reload the page and verify the server is running.';
      err.technicalDetail = `Network error calling ${method} ${url}: ${rawMsg}`;
      throw err;
    }

    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    const rawBody = await res.text();
    const trimmed = rawBody.trimStart();

    const isPreviewCookieGate =
      (res.redirected && res.url.includes('__cookie_check')) ||
      rawBody.includes('__cookie_check') ||
      rawBody.includes('_aistudio-iframe.js') ||
      trimmed.toLowerCase().includes('<title>cookie check</title>');

    if (isPreviewCookieGate) {
      const err = new Error('Preview session verification required.') as ParsedApiError;
      err.code = 'PREVIEW_AUTH_COOKIE_REQUIRED';
      err.actionable =
        'Reload this page (or allow third-party cookies for the preview frame) so the preview session cookie can authenticate API requests.';
      err.technicalDetail = `Preview reverse proxy intercepted ${method} ${url} with cookie verification HTML (HTTP ${res.status}).`;
      err.status = res.status;
      throw err;
    }

    const isHtmlResponse =
      contentType.includes('text/html') ||
      trimmed.startsWith('<!doctype') ||
      trimmed.startsWith('<html') ||
      trimmed.startsWith('<');

    if (isHtmlResponse) {
      if (attempt < maxAttempts && (res.status === 502 || res.status === 503 || res.status === 504)) {
        await new Promise((r) => setTimeout(r, 800));
        continue;
      }
      const err = new Error('Unable to reach the analysis server.') as ParsedApiError;
      err.code = 'UNEXPECTED_HTML_RESPONSE';
      err.actionable =
        res.status >= 500
          ? `The preview proxy returned HTTP ${res.status} while contacting the backend. Wait a moment and retry, or reload the page.`
          : 'The server returned HTML instead of JSON. Reload the page or use Offline demo.';
      err.technicalDetail = `Endpoint ${method} ${url} returned HTML (HTTP ${res.status}, Content-Type: ${contentType || 'unknown'}).`;
      err.status = res.status;
      throw err;
    }

    let parsed: any = null;
    if (rawBody.length > 0) {
      try {
        parsed = JSON.parse(rawBody);
      } catch {
        const err = new Error('Unable to reach the analysis server.') as ParsedApiError;
        err.code = 'INVALID_JSON_RESPONSE';
        err.technicalDetail = `Invalid JSON returned by ${method} ${url} (HTTP ${res.status}).`;
        err.status = res.status;
        throw err;
      }
    }

    if (!res.ok) {
      const err = new Error(
        parsed?.error?.message || `Request failed with status ${res.status}.`
      ) as ParsedApiError;
      err.code = parsed?.error?.code || `HTTP_${res.status}`;
      err.actionable = parsed?.error?.actionable_guidance;
      err.technicalDetail = `${method} ${url} returned HTTP ${res.status} (${err.code}).`;
      err.status = res.status;
      throw err;
    }

    return parsed as T;
  }

  throw new Error(`Request to ${url} did not complete.`);
}

export function formatOriginTypeLabel(origin?: ResponseOriginType | DatasetOriginType): string {
  switch (origin) {
    case 'genuine_llm_generation':
      return 'Single-pass generated response';
    case 'demo_seed_dataset':
      return 'Demo seed fixture';
    case 'imported_benchmark':
    case 'imported_benchmark_record':
      return 'Official benchmark record';
    case 'custom_upload':
      return 'Uploaded or pasted text';
    case 'synthetic_test_fixture':
      return 'Test fixture';
    default:
      return 'Unspecified origin';
  }
}

export type AnalysisStage =
  | 'idle'
  | 'generating'
  | 'analysing_signals'
  | 'evaluating';

export function formatDatasetDisplayName(rawName: string): string {
  const map: Record<string, string> = {
    RAGTruth_Expanded_Disjoint_420: 'RAGTruth Disjoint Benchmark (420 responses)',
    RAGTruth_Grouped_Balanced_100: 'RAGTruth Balanced Cohort (100 responses)',
    RAGTruth_Live_Pilot_20: 'RAGTruth Pilot Cohort (20 responses)',
    HaluEval_General_Sample: 'HaluEval Sample Fixture (8 responses)',
    RAGTruth_Response_Sample: 'RAGTruth Sample Fixture (6 responses)',
  };
  if (map[rawName]) return map[rawName];
  return rawName.replace(/_/g, ' ');
}

export function formatDetectorOptionLabel(model: {
  experimental_model_id: string;
  calibration?: { status?: string };
  development_only_test_locked?: boolean;
  dataset_name?: string;
}): string {
  const familyName = (() => {
    switch (model.experimental_model_id) {
      case 'M7-ST':
        return 'Combined (M7-ST, Calibrated)';
      case 'M6-ST':
        return 'Combined (M6-ST, Uncalibrated)';
      case 'M5-ST':
        return 'Relational Only (M5-ST)';
      case 'M4-ST':
        return 'Marginal Only (M4-ST)';
      case 'M3-T':
        return 'Basic (M3-T, Structure)';
      case 'M2-S':
        return 'Meaning Only (M2-S)';
      default:
        return model.experimental_model_id;
    }
  })();

  if (model.development_only_test_locked) {
    return `${familyName} · Disjoint Dev`;
  }
  if (model.dataset_name?.includes('100')) {
    return `${familyName} · Historical 100`;
  }
  return familyName;
}

export function explainFeatureContribution(featureName: string): {
  title: string;
  summary: string;
} {
  const map: Record<string, { title: string; summary: string }> = {
    B_semantic_mean: {
      title: 'Average meaning shift between sentences',
      summary: 'Overall semantic distance from one sentence to the next across the answer.',
    },
    B_semantic_std: {
      title: 'Variability in meaning shifts',
      summary: 'How uneven the sentence-to-sentence topic jumps are across the response.',
    },
    B_semantic_q90: {
      title: 'Upper-tail meaning shifts',
      summary: 'Size of the larger topic jumps in the top 10% of sentence transitions.',
    },
    B_semantic_min: {
      title: 'Smallest meaning shift',
      summary: 'Minimum semantic transition observed between adjacent sentences.',
    },
    B_semantic_max: {
      title: 'Largest meaning shift',
      summary: 'Peak topic jump between any two consecutive sentences.',
    },
    B_structural_mean: {
      title: 'Average text structure density',
      summary: 'Typical sentence length, numeric density, and structural complexity.',
    },
    B_structural_std: {
      title: 'Variation in text structure',
      summary: 'How strongly sentence length and structural complexity fluctuate.',
    },
    B_structural_q90: {
      title: 'Upper-tail text structure',
      summary: 'High structural complexity across the denser sentences of the answer.',
    },
    B_structural_min: {
      title: 'Lowest text structure complexity',
      summary: 'Simplest sentence structure observed in the response.',
    },
    B_structural_max: {
      title: 'Highest text structure complexity',
      summary: 'Most structurally dense sentence in the response.',
    },
    R_mismatch_mean: {
      title: 'Average mismatch between signals',
      summary: 'Mean gap between normalized meaning changes and text structure changes.',
    },
    R_mismatch_median: {
      title: 'Typical mismatch between signals',
      summary: 'Median divergence between meaning shifts and structural shifts across transitions.',
    },
    R_mismatch_q90: {
      title: 'Strong mismatch spikes',
      summary: 'Upper-tail divergence where meaning and text structure behave differently.',
    },
    R_mismatch_max: {
      title: 'Peak mismatch between signals',
      summary: 'Maximum observed mismatch between meaning shift and structural change.',
    },
    R_directional_conflict_mean: {
      title: 'Opposing changes across sentences',
      summary: 'Average rate at which meaning and structure move in opposite directions.',
    },
    R_directional_conflict_q90: {
      title: 'Upper-tail opposing changes',
      summary: 'Presence of opposing directional shifts between meaning and text structure.',
    },
    R_directional_conflict_rate: {
      title: 'Share of opposing sentence transitions',
      summary: 'Proportion of adjacent sentences where meaning and structure shift oppositely.',
    },
    R_composite_mean: {
      title: 'Combined relational divergence (average)',
      summary: 'Overall joint strength of signal mismatch and opposing changes.',
    },
    R_composite_median: {
      title: 'Combined relational divergence (typical)',
      summary: 'Median joint score of cross-signal mismatch and directional conflict.',
    },
    R_composite_q90: {
      title: 'Combined relational divergence (upper tail)',
      summary: 'Elevated cross-signal divergence in the top transitions of the response.',
    },
    R_composite_max: {
      title: 'Peak combined relational divergence',
      summary: 'Strongest single transition where meaning and text structure diverge.',
    },
    R_soft_mismatch_mean: {
      title: 'Average smoothed signal mismatch',
      summary: 'Continuous magnitude difference between meaning and structural trajectories.',
    },
    R_soft_mismatch_q90: {
      title: 'Upper-tail smoothed mismatch',
      summary: 'Larger continuous gaps between meaning shifts and text structure.',
    },
    R_weighted_dir_mean: {
      title: 'Weighted opposing changes',
      summary: 'Magnitude-weighted opposing shifts between meaning and structure.',
    },
    R_weighted_dir_q90: {
      title: 'Peak weighted opposing changes',
      summary: 'Strongest magnitude-weighted directional conflict across transitions.',
    },
    R_lagged_assoc: {
      title: 'Within-response signal coupling',
      summary: 'Correlation between meaning changes and structural changes across transitions.',
    },
    B_confidence_mean: {
      title: 'Average token confidence',
      summary: 'Mean token-level confidence where genuine log-probabilities are available.',
    },
    B_confidence_low_unit_rate: {
      title: 'Low-confidence sentence rate',
      summary: 'Share of sentences with low aligned token log-probabilities.',
    },
    R_high_conflict_rate: {
      title: 'High-confidence signal conflict rate',
      summary: 'Rate of transitions showing both high confidence and signal divergence.',
    },
  };

  if (map[featureName]) return map[featureName];
  return {
    title: featureName.replace(/_/g, ' '),
    summary: featureName.startsWith('R_')
      ? 'Cross-signal relational summary across sentence transitions.'
      : 'Marginal summary of response-level signal values.',
  };
}

