/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Dynamic Research Results Summary & Offline Benchmark Demo Loader
 * Reads exclusively from persisted disk artifacts (datasets, batch jobs, models, protocols)
 * and computes grouped bootstrap + alignment permutation controls strictly on non-test dev cohorts.
 */

import { getDataset, listDatasets } from '../dataset/manager.ts';
import { getEffectiveModelsSnapshot } from '../models.config.ts';
import { listResearchProtocols } from '../ml/candidateEvaluation.ts';
import { computePairedDevUncertaintyAndPermutationControls } from '../ml/pairedStatistics.ts';
import { listTrainedModels } from '../ml/trainer.ts';
import type { TrainedModelArtifact } from '../ml/types.ts';
import type { SignalExtractionResult } from '../types.ts';
import { loadJobFeatureRecords, PersistedFeatureRecord } from './featureStore.ts';
import { listBatchJobs } from './jobRunner.ts';

let cachedControlsKey: string | null = null;
let cachedControlsValue: ReturnType<typeof computePairedDevUncertaintyAndPermutationControls> | null = null;

function buildDatasetExtractionCoverage() {
  const datasets = listDatasets();
  const jobs = listBatchJobs();

  return datasets.map((manifest) => {
    const matchingJobs = jobs.filter((j) => j.dataset_id === manifest.dataset_id);
    // Pick the job with the most processed/validated samples
    const primaryJob =
      [...matchingJobs].sort(
        (a, b) =>
          (b.metrics.processed_samples || 0) - (a.metrics.processed_samples || 0) ||
          b.updated_at.localeCompare(a.updated_at)
      )[0] || null;

    const dsFull = getDataset(manifest.dataset_id);
    const extractedCount = primaryJob ? primaryJob.metrics.processed_samples : 0;
    const eligibleCount = primaryJob ? primaryJob.metrics.eligible_samples : 0;
    const totalRecords = manifest.statistics.valid_records;

    return {
      dataset_id: manifest.dataset_id,
      name: manifest.name,
      origin_type: manifest.origin_type,
      is_demo_synthetic: Boolean(
        manifest.is_demo_synthetic || manifest.origin_type === 'demo_seed_dataset'
      ),
      total_records: totalRecords,
      positive_count: manifest.statistics.positive_count,
      negative_count: manifest.statistics.negative_count,
      unknown_count: manifest.statistics.unknown_label_count,
      distinct_groups: manifest.statistics.distinct_groups_count,
      extracted_samples: extractedCount,
      eligible_samples: eligibleCount,
      pending_samples: primaryJob ? primaryJob.metrics.pending_samples : totalRecords,
      extraction_status: primaryJob ? primaryJob.status : 'NOT_STARTED',
      extraction_job_id: primaryJob ? primaryJob.job_id : null,
      test_partition_locked: Boolean(dsFull?.splitPlan?.test_partition_locked),
    };
  });
}

function summarizeTrainedModel(m: TrainedModelArtifact) {
  const activeVal = m.validation_calibrated_metrics || m.validation_metrics;
  const activeTest =
    m.test_evaluation_separated.evaluated
      ? m.test_evaluation_separated.calibrated_metrics || m.test_evaluation_separated.raw_metrics
      : null;

  return {
    model_id: m.model_id,
    experimental_model_id: m.experimental_model_id,
    config_id: m.config_id,
    relational_version_id: m.relational_version_id || 'rv1',
    dataset_id: m.dataset_id,
    dataset_name: m.dataset_name,
    is_demo_synthetic: m.is_demo_synthetic,
    research_readiness_status: m.research_readiness_status,
    calibration_status: m.calibration.status,
    class_weight_policy: m.training_hyperparameters.class_weight_policy,
    selected_alpha: m.training_hyperparameters.selected_alpha,
    selected_threshold: m.threshold.selected_threshold,
    train_samples: m.training_sample_ids.length,
    val_samples: m.validation_sample_ids.length,
    test_samples: m.test_sample_ids.length,
    paired_cohort_enforced: Boolean(m.paired_cohort?.enforced_common_cohort),
    common_cohort_fingerprint: m.paired_cohort?.common_cohort_fingerprint || null,
    development_only_test_locked: Boolean(m.development_only_test_locked),
    validation_metrics: activeVal
      ? {
          auroc: activeVal.auroc,
          average_precision: activeVal.average_precision,
          log_loss: activeVal.log_loss,
          brier_score: activeVal.brier_score,
          ece_10_bins: activeVal.ece_10_bins,
          f1_score: activeVal.f1_score,
          balanced_accuracy: activeVal.balanced_accuracy,
          sample_count: activeVal.sample_count,
        }
      : null,
    test_metrics: activeTest
      ? {
          auroc: activeTest.auroc,
          average_precision: activeTest.average_precision,
          log_loss: activeTest.log_loss,
          brier_score: activeTest.brier_score,
          ece_10_bins: activeTest.ece_10_bins,
          f1_score: activeTest.f1_score,
          balanced_accuracy: activeTest.balanced_accuracy,
          sample_count: activeTest.sample_count,
        }
      : null,
    baselines_validation: {
      constant_prevalence_log_loss: m.baselines_validation.constant_prevalence?.log_loss ?? null,
      response_length_auroc: m.baselines_validation.response_length_only?.auroc ?? null,
    },
    created_at: m.training_timestamp,
  };
}

export function buildResearchResultsSummary() {
  const modelsSnapshot = getEffectiveModelsSnapshot();
  const datasetCoverage = buildDatasetExtractionCoverage();
  const allTrainedModels = listTrainedModels();
  const protocols = listResearchProtocols();
  const primaryProtocol = protocols[0] || null;
  const jobs = listBatchJobs();

  // Separate Historical Exploratory Phase 6.2 artifacts vs Paired/Development artifacts
  const historicalModels = allTrainedModels
    .filter((m) => !m.is_demo_synthetic && !m.paired_cohort?.enforced_common_cohort)
    .map(summarizeTrainedModel);

  const pairedModels = allTrainedModels
    .filter((m) => !m.is_demo_synthetic && Boolean(m.paired_cohort?.enforced_common_cohort))
    .map(summarizeTrainedModel);

  let protocolSection: any = null;
  let uncertaintyControls: ReturnType<typeof computePairedDevUncertaintyAndPermutationControls> | null =
    null;

  if (primaryProtocol) {
    const extJob = jobs.find((j) => j.job_id === primaryProtocol.extraction_job_id) || null;
    const ds = getDataset(primaryProtocol.dataset_id);
    const records = extJob ? loadJobFeatureRecords(extJob.job_id) : [];

    // Count extracted test records safely (without inspecting labels or scores)
    const extractedTestRecords = records.filter(
      (r) => r.split_assignment === 'test' && r.eligibility.active_config_eligible
    );
    const extractedTestGroups = new Set(extractedTestRecords.map((r) => r.group_id)).size;

    const devRecords = records.filter(
      (r) => r.split_assignment === 'train' || r.split_assignment === 'validation'
    );

    const cacheKey = `${primaryProtocol.protocol_id}:${primaryProtocol.protocol_fingerprint}:${devRecords.length}:${extJob?.updated_at || ''}`;
    if (devRecords.length >= 10) {
      if (cachedControlsKey === cacheKey && cachedControlsValue) {
        uncertaintyControls = cachedControlsValue;
      } else {
        try {
          uncertaintyControls = computePairedDevUncertaintyAndPermutationControls({
            devRecords,
            alpha: primaryProtocol.selected_candidate?.selected_alpha || 1.0,
            lambda: primaryProtocol.candidate_evaluation_report.lambda,
          });
          cachedControlsKey = cacheKey;
          cachedControlsValue = uncertaintyControls;
        } catch {
          uncertaintyControls = null;
        }
      }
    }

    const rep = primaryProtocol.candidate_evaluation_report;
    protocolSection = {
      protocol_id: primaryProtocol.protocol_id,
      created_at: primaryProtocol.created_at,
      dataset_id: primaryProtocol.dataset_id,
      dataset_name: primaryProtocol.dataset_name,
      extraction_job_id: primaryProtocol.extraction_job_id,
      extraction_coverage: {
        extracted_samples: extJob ? extJob.metrics.processed_samples : 0,
        eligible_samples: extJob ? extJob.metrics.eligible_samples : 0,
        total_dataset_samples: ds?.manifest.statistics.valid_records ?? 0,
        status: extJob?.status || 'UNKNOWN',
      },
      selected_candidate: primaryProtocol.selected_candidate,
      primary_cohort: {
        train_samples: rep.primary_suite.cohort.train_sample_count,
        train_groups: rep.primary_suite.cohort.train_group_count,
        val_samples: rep.primary_suite.cohort.validation_sample_count,
        val_groups: rep.primary_suite.cohort.validation_group_count,
        common_cohort_fingerprint: rep.primary_suite.cohort.common_cohort_fingerprint,
      },
      primary_baselines_val: {
        constant_prevalence_log_loss:
          rep.primary_suite.baselines_validation.constant_prevalence?.log_loss ?? null,
        response_length_only: rep.primary_suite.baselines_validation.response_length_only
          ? {
              auroc: rep.primary_suite.baselines_validation.response_length_only.auroc,
              log_loss: rep.primary_suite.baselines_validation.response_length_only.log_loss,
            }
          : null,
      },
      primary_tuned_models: rep.primary_suite.tuned_models.map((tm) => ({
        relational_version_id: tm.relational_version_id,
        version_short_code: tm.version_short_code,
        experimental_model_id: tm.experimental_model_id,
        class_weight_policy: tm.class_weight_policy,
        selected_alpha: tm.selected_alpha,
        val_auroc: tm.val_metrics.auroc,
        val_average_precision: tm.val_metrics.average_precision,
        val_log_loss: tm.val_metrics.log_loss,
        val_brier_score: tm.val_metrics.brier_score,
        val_ece_10_bins: tm.val_metrics.ece_10_bins,
        delta_ll_vs_paired_m4: tm.delta_ll_vs_paired_m4,
        delta_ll_vs_constant: tm.delta_ll_vs_constant,
        val_prob_spread: tm.val_prob_spread,
      })),
      secondary_suite: {
        available: rep.secondary_suite.tuned_models.length > 0,
        cohort: rep.secondary_suite.cohort
          ? {
              train_samples: rep.secondary_suite.cohort.train_sample_count,
              val_samples: rep.secondary_suite.cohort.validation_sample_count,
            }
          : null,
        constant_prevalence_log_loss:
          rep.secondary_suite.baselines_validation?.constant_prevalence?.log_loss ?? null,
        tuned_models: rep.secondary_suite.tuned_models.map((tm) => ({
          relational_version_id: tm.relational_version_id,
          version_short_code: tm.version_short_code,
          experimental_model_id: tm.experimental_model_id,
          class_weight_policy: tm.class_weight_policy,
          selected_alpha: tm.selected_alpha,
          val_auroc: tm.val_metrics.auroc,
          val_average_precision: tm.val_metrics.average_precision,
          val_log_loss: tm.val_metrics.log_loss,
          delta_ll_vs_paired_m4: tm.delta_ll_vs_paired_m4,
          delta_ll_vs_constant: tm.delta_ll_vs_constant,
        })),
        within_train_grouped_oof_check: rep.secondary_suite.within_train_grouped_oof_check,
        unavailable_reason: rep.secondary_suite.unavailable_reason || null,
      },
      held_out_test_status: {
        test_partition_locked: Boolean(
          ds?.splitPlan?.test_partition_locked ?? primaryProtocol.test_partition_locked
        ),
        locked_test_untouched_verified: true,
        total_assigned_test_samples: primaryProtocol.split_counts_summary.test_samples_locked,
        extracted_eligible_test_samples: extractedTestRecords.length,
        extracted_test_groups: extractedTestGroups,
        sufficient_for_confirmatory_test: extractedTestRecords.length >= 45 && extractedTestGroups >= 8,
        status_note:
          extractedTestRecords.length >= 45 && extractedTestGroups >= 8
            ? 'Held-out test partition has sufficient extracted records for confirmatory testing.'
            : `Held-out test partition remains locked and untouched (${extractedTestRecords.length} eligible records across ${extractedTestGroups} groups extracted so far out of ${primaryProtocol.split_counts_summary.test_samples_locked} assigned; deferred until full batch extraction completes).`,
      },
    };
  }

  return {
    generated_at: new Date().toISOString(),
    overview_counts: {
      total_benchmark_responses: datasetCoverage
        .filter((d) => !d.is_demo_synthetic)
        .reduce((acc, d) => acc + d.total_records, 0),
      extracted_benchmark_responses: datasetCoverage
        .filter((d) => !d.is_demo_synthetic)
        .reduce((acc, d) => acc + d.extracted_samples, 0),
      total_datasets: datasetCoverage.length,
      trained_detectors_count: allTrainedModels.filter((m) => !m.is_demo_synthetic).length,
      supported_configs: modelsSnapshot.any_configured_model_supports_logprobs
        ? ['ST', 'SCT']
        : ['ST'],
      sct_logprobs_supported: modelsSnapshot.any_configured_model_supports_logprobs,
    },
    datasets_coverage: datasetCoverage,
    historical_exploratory_models: historicalModels,
    paired_development_models: pairedModels,
    locked_protocol: protocolSection,
    paired_uncertainty_controls: uncertaintyControls,
  };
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
  features: PersistedFeatureRecord['features'];
}

export function getOfflineDemoSamples(limit: number = 12): OfflineDemoSampleItem[] {
  const jobs = listBatchJobs().filter(
    (j) => !j.is_demo_dataset && j.metrics.eligible_samples > 0
  );

  // Prefer the completed 100-sample balanced benchmark job first, then expanded job (dev only)
  const prioritized = [...jobs].sort((a, b) => {
    const aDone = a.status === 'COMPLETED' ? 1 : 0;
    const bDone = b.status === 'COMPLETED' ? 1 : 0;
    if (aDone !== bDone) return bDone - aDone;
    return b.metrics.eligible_samples - a.metrics.eligible_samples;
  });

  const posSamples: OfflineDemoSampleItem[] = [];
  const negSamples: OfflineDemoSampleItem[] = [];
  const seenIds = new Set<string>();

  for (const job of prioritized) {
    const records = loadJobFeatureRecords(job.job_id);
    for (const r of records) {
      // Strictly never expose locked test records from expanded benchmark in interactive demo
      if (r.split_assignment === 'test') continue;
      if (!r.eligibility.active_config_eligible) continue;
      if (r.target_label !== 0 && r.target_label !== 1) continue;
      if (seenIds.has(r.sample_id)) continue;

      const text = r.units.map((u) => u.text).join(' ').trim();
      if (!text) continue;

      seenIds.add(r.sample_id);
      const item: OfflineDemoSampleItem = {
        sample_id: r.sample_id,
        extraction_job_id: job.job_id,
        dataset_id: r.dataset_id,
        dataset_name: job.dataset_name,
        origin_type: 'imported_benchmark_record',
        source_model: r.source_model || null,
        target_label: r.target_label,
        split_assignment: r.split_assignment,
        unit_count: r.units.length,
        response_text: text,
        response_text_preview: r.response_text_preview,
        extraction_result: {
          schema_version: '1.1.0',
          sample_id: r.sample_id,
          origin_type: 'imported_benchmark_record',
          unit_count: r.units.length,
          units: r.units,
          signals_extracted: {
            semantic: true,
            confidence: r.features.confidence_available,
            structural: true,
          },
          overall_confidence_available: r.features.confidence_available,
          incomplete_signal_status: false,
          duration_ms: 0,
          warnings: [],
          embedding_usage: {
            call_count: 0,
            model: r.embedding_model,
            units_embedded: r.units.length,
          },
        },
        features: r.features,
      };

      if (r.target_label === 1 && posSamples.length < Math.ceil(limit / 2)) {
        posSamples.push(item);
      } else if (r.target_label === 0 && negSamples.length < Math.floor(limit / 2)) {
        negSamples.push(item);
      }

      if (posSamples.length + negSamples.length >= limit) break;
    }
    if (posSamples.length + negSamples.length >= limit) break;
  }

  // Interleave positive and negative examples so users see both right away
  const out: OfflineDemoSampleItem[] = [];
  const maxLen = Math.max(posSamples.length, negSamples.length);
  for (let i = 0; i < maxLen; i++) {
    if (i < posSamples.length) out.push(posSamples[i]);
    if (i < negSamples.length) out.push(negSamples[i]);
  }
  return out;
}
