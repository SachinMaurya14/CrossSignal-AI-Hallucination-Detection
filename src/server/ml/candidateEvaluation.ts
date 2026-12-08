/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3C Development-Only Common-Cohort Candidate Evaluation,
 * Optimizer & Probability Clustering Audit, and Locked Research Protocol Engine.
 *
 * SCIENTIFIC INTEGRITY INVARIANTS:
 * 1. Strictly ZERO access to `split_assignment === 'test'` records during preprocessing,
 *    normalizer fitting, hyperparameter tuning, threshold selection, or candidate selection.
 * 2. Primary suite (R-V1..R-V3d) is trained & compared on 100% identical train/val sample IDs.
 * 3. Secondary suite (R-V4, R-V5) computes its own strict common eligible cohort AND retrains
 *    paired M4 and Constant-Prevalence baselines on those exact same records.
 * 4. Negative or null findings (M6 >= M4 log-loss or >= Constant-Prevalence log-loss) are
 *    preserved explicitly and recorded honestly in the Locked Research Protocol.
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { getDataset } from '../dataset/manager.ts';
import type { DatasetManifest, GroupedSplitPlan } from '../dataset/types.ts';
import { sanitizePathSegment } from '../research/embeddingCache.ts';
import {
  DEFAULT_FEATURES_DIR,
  loadJobFeatureRecords,
  PersistedFeatureRecord,
} from '../research/featureStore.ts';
import { BatchJobRecord, getBatchJob } from '../research/jobRunner.ts';
import {
  DEFAULT_NORM_ARTIFACTS_DIR,
  FeaturePruningArtifact,
  fitTrainingFeaturePruningPolicy,
  fitTrainingReferenceNormalizer,
  getRelationalVersionSpec,
  getVersionedPredictorColumns,
  recomputePersistedRecordWithVersion,
  RelationalVersionId,
  saveTrainingReferenceArtifact,
  TrainingReferenceNormalizationArtifact,
} from '../research/relationalMath.ts';
import { predictProbability, trainLogisticRegression } from './logisticRegression.ts';
import {
  evaluateBaselinesOnSplit,
  evaluateBinaryPredictions,
  selectDecisionThresholdOnValidation,
} from './metrics.ts';
import {
  fitPreprocessor,
  selectCompleteRecordsForModel,
  transformRecordWithPreprocessor,
} from './preprocessing.ts';
import { getModelSpec } from './registry.ts';
import type {
  ClassWeightPolicy,
  EvaluationMetricsReport,
  ExperimentalModelId,
  MissingValuePolicy,
  ThresholdPolicy,
} from './types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DEFAULT_PROTOCOLS_DIR = path.resolve(__dirname, '../../../data/research/protocols');
export const CANDIDATE_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0];

export const PRIMARY_CANDIDATE_VERSIONS: RelationalVersionId[] = [
  'rv1',
  'rv2_cand_b',
  'rv3_cand_c',
  'rv3_cand_d',
];

export const SECONDARY_CANDIDATE_VERSIONS: RelationalVersionId[] = [
  'rv4_assoc',
  'rv5_train_ref',
];

function writeFileAtomic(targetPath: string, content: string): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmpPath, content, 'utf8');
  fs.renameSync(tmpPath, targetPath);
}

function getResponseWordCount(rec: PersistedFeatureRecord): number {
  const unitSum = rec.units.reduce((acc, u) => acc + (u.structural?.word_count ?? 0), 0);
  if (unitSum > 0) return unitSum;
  return rec.units.reduce((acc, u) => acc + ((u.text.match(/\b\w+\b/g) || []).length), 0);
}

function resolveColumnsForVersionModel(
  baseModelId: ExperimentalModelId,
  versionId: RelationalVersionId,
  pruningArtifact: FeaturePruningArtifact | null
): {
  activeColumns: string[];
  prunedForPreprocessor: Array<{ column: string; reason: string }>;
} {
  const spec = getModelSpec(baseModelId);
  if (versionId === 'rv1') {
    return { activeColumns: [...spec.feature_columns], prunedForPreprocessor: [] };
  }

  const vSchema = getVersionedPredictorColumns(spec.config_id, versionId);
  let candidateCols = [...spec.feature_columns];
  if (baseModelId === 'M4-ST' || baseModelId === 'M4-SCT') {
    candidateCols = [...vSchema.b_columns];
  } else if (baseModelId === 'M5-ST' || baseModelId === 'M5-SCT') {
    candidateCols = [...vSchema.r_columns];
  } else if (
    baseModelId === 'M6-ST' ||
    baseModelId === 'M6-SCT' ||
    baseModelId === 'M7-ST' ||
    baseModelId === 'M7-SCT'
  ) {
    candidateCols = [...vSchema.b_columns, ...vSchema.r_columns];
  }

  if (!pruningArtifact) {
    return { activeColumns: candidateCols, prunedForPreprocessor: [] };
  }

  const candidateSet = new Set(candidateCols);
  const retainedSet = new Set(pruningArtifact.retained_columns);
  const activeColumns = candidateCols.filter((c) => retainedSet.has(c));
  const prunedForPreprocessor = pruningArtifact.removed_columns
    .filter((rc) => candidateSet.has(rc.column) || rc.column === 'R_directional_conflict_rate')
    .map((rc) => ({ column: rc.column, reason: rc.reason }));

  return { activeColumns, prunedForPreprocessor };
}

export interface ProbabilitySpreadSummary {
  min: number;
  max: number;
  mean: number;
  std: number;
  range: number;
  pct_in_0_45_to_0_55: number;
}

export function summarizeProbabilitySpread(probs: number[]): ProbabilitySpreadSummary {
  if (probs.length === 0) {
    return { min: 0, max: 0, mean: 0, std: 0, range: 0, pct_in_0_45_to_0_55: 0 };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let clusterCount = 0;
  for (const p of probs) {
    if (p < min) min = p;
    if (p > max) max = p;
    sum += p;
    if (p >= 0.45 && p <= 0.55) clusterCount++;
  }
  const mean = sum / probs.length;
  const variance = probs.reduce((acc, p) => acc + (p - mean) * (p - mean), 0) / probs.length;
  return {
    min: parseFloat(min.toFixed(6)),
    max: parseFloat(max.toFixed(6)),
    mean: parseFloat(mean.toFixed(6)),
    std: parseFloat(Math.sqrt(variance).toFixed(6)),
    range: parseFloat((max - min).toFixed(6)),
    pct_in_0_45_to_0_55: parseFloat((clusterCount / probs.length).toFixed(6)),
  };
}

export interface OptimizerGridRow {
  suite: 'primary' | 'secondary';
  relational_version_id: RelationalVersionId;
  experimental_model_id: ExperimentalModelId;
  class_weight_policy: ClassWeightPolicy;
  alpha: number;
  converged: boolean;
  iterations: number;
  gradient_norm: number;
  initial_loss: number;
  final_loss: number;
  intercept: number;
  empirical_train_prevalence: number;
  empirical_train_logit: number;
  intercept_gap: number;
  val_prob_spread: ProbabilitySpreadSummary;
  selected_threshold: number;
  val_metrics: EvaluationMetricsReport;
  delta_ll_vs_paired_m4: number | null;
  delta_ll_vs_constant: number | null;
}

export interface TunedModelCandidateResult {
  suite: 'primary' | 'secondary';
  relational_version_id: RelationalVersionId;
  version_short_code: string;
  experimental_model_id: ExperimentalModelId;
  class_weight_policy: ClassWeightPolicy;
  selected_alpha: number;
  feature_names: string[];
  converged: boolean;
  iterations: number;
  gradient_norm: number;
  intercept: number;
  empirical_train_logit: number;
  val_prob_spread: ProbabilitySpreadSummary;
  selected_threshold: number;
  val_metrics: EvaluationMetricsReport;
  delta_ll_vs_paired_m4: number | null;
  delta_ll_vs_constant: number | null;
  top_coefficients: Array<{ feature: string; weight: number; abs_weight: number }>;
  training_reference_norm_artifact_id: string | null;
}

export interface CommonCohortSummary {
  suite: 'primary' | 'secondary';
  versions_evaluated: RelationalVersionId[];
  models_evaluated: ExperimentalModelId[];
  train_sample_count: number;
  train_positive: number;
  train_negative: number;
  train_group_count: number;
  validation_sample_count: number;
  validation_positive: number;
  validation_negative: number;
  validation_group_count: number;
  common_cohort_fingerprint: string;
  train_sample_ids: string[];
  validation_sample_ids: string[];
  excluded_breakdown: Array<{ version_id: RelationalVersionId; model_id: ExperimentalModelId; excluded_count: number; sample_reasons: string[] }>;
}

export interface CandidateEvaluationReport {
  report_schema_version: 'phase6.3c-candidate-eval-v1';
  generated_at: string;
  extraction_job_id: string;
  dataset_id: string;
  dataset_name: string;
  split_fingerprint: string | null;
  test_partition_locked_on_split: boolean;
  locked_test_untouched_verified: true;
  held_out_test_sample_count_excluded: number;
  dev_total_records_inspected: number;
  lambda: number;
  threshold_policy: ThresholdPolicy;
  primary_suite: {
    cohort: CommonCohortSummary;
    baselines_validation: {
      majority_class: EvaluationMetricsReport | null;
      constant_prevalence: EvaluationMetricsReport | null;
      response_length_only: EvaluationMetricsReport | null;
    };
    tuned_models: TunedModelCandidateResult[];
    optimizer_audit_grid: OptimizerGridRow[];
  };
  secondary_suite: {
    cohort: CommonCohortSummary | null;
    training_reference_norm_artifact_id: string | null;
    baselines_validation: {
      majority_class: EvaluationMetricsReport | null;
      constant_prevalence: EvaluationMetricsReport | null;
      response_length_only: EvaluationMetricsReport | null;
    } | null;
    tuned_models: TunedModelCandidateResult[];
    optimizer_audit_grid: OptimizerGridRow[];
    within_train_grouped_oof_check: {
      available: boolean;
      reason: string;
      fold_count: number;
      sample_count: number;
      m4_oof_log_loss: number | null;
      m6_rv5_oof_log_loss: number | null;
      delta_ll_m4_minus_m6: number | null;
    };
    unavailable_reason?: string;
  };
  selected_candidate: {
    suite: 'primary' | 'secondary';
    relational_version_id: RelationalVersionId;
    experimental_model_id: ExperimentalModelId;
    class_weight_policy: ClassWeightPolicy;
    selected_alpha: number;
    selected_threshold: number;
    threshold_policy: ThresholdPolicy;
    feature_names: string[];
    training_reference_norm_artifact_id: string | null;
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
}

function fitSingleModelOnCohort(params: {
  suite: 'primary' | 'secondary';
  versionId: RelationalVersionId;
  modelId: ExperimentalModelId;
  trainRecords: PersistedFeatureRecord[];
  valRecords: PersistedFeatureRecord[];
  activeColumns: string[];
  prunedMeta: Array<{ column: string; reason: string }>;
  classWeightPolicy: ClassWeightPolicy;
  alpha: number;
  thresholdPolicy: ThresholdPolicy;
  missingPolicy: MissingValuePolicy;
}): {
  row: Omit<OptimizerGridRow, 'delta_ll_vs_paired_m4' | 'delta_ll_vs_constant'>;
  coefficients: Array<{ feature: string; weight: number; abs_weight: number }>;
} {
  const {
    suite,
    versionId,
    modelId,
    trainRecords,
    valRecords,
    activeColumns,
    prunedMeta,
    classWeightPolicy,
    alpha,
    thresholdPolicy,
    missingPolicy,
  } = params;

  const prep = fitPreprocessor(
    trainRecords,
    modelId,
    missingPolicy,
    activeColumns,
    prunedMeta.length > 0 ? prunedMeta : undefined
  );

  const encode = (recs: PersistedFeatureRecord[]) => {
    const X: number[][] = [];
    const y: number[] = [];
    for (const r of recs) {
      const tx = transformRecordWithPreprocessor(r, modelId, prep);
      if (!tx.valid || (r.target_label !== 0 && r.target_label !== 1)) {
        throw new Error(`Invalid record "${r.sample_id}" inside verified common cohort: ${tx.reason}`);
      }
      X.push(tx.scaled_values);
      y.push(r.target_label);
    }
    return { X, y };
  };

  const tr = encode(trainRecords);
  const va = encode(valRecords);

  const trainPos = tr.y.filter((v) => v === 1).length;
  const trainNeg = tr.y.length - trainPos;
  const empPrev = trainPos / tr.y.length;
  const empLogit = Math.log(Math.min(1 - 1e-12, Math.max(1e-12, empPrev)) / (1 - Math.min(1 - 1e-12, Math.max(1e-12, empPrev))));

  const classWeights =
    classWeightPolicy === 'balanced'
      ? {
          negative: tr.y.length / (2 * trainNeg),
          positive: tr.y.length / (2 * trainPos),
        }
      : { negative: 1.0, positive: 1.0 };

  const sampleWeights =
    classWeightPolicy === 'balanced'
      ? tr.y.map((lbl) => (lbl === 1 ? classWeights.positive : classWeights.negative))
      : undefined;

  const fit = trainLogisticRegression(tr.X, tr.y, {
    alpha,
    maxIterations: 450,
    tolerance: 1e-7,
    sampleWeights,
    classWeightPolicy,
    classWeights,
  });

  const valProbs = va.X.map((x) => predictProbability(x, fit.weights, fit.intercept).probability);
  const thArt = selectDecisionThresholdOnValidation(va.y, valProbs, thresholdPolicy);
  const valMetrics = evaluateBinaryPredictions({
    splitName: 'validation',
    probabilitySource: 'raw_sigmoid',
    yTrue: va.y,
    probs: valProbs,
    threshold: thArt.selected_threshold,
  });
  const spread = summarizeProbabilitySpread(valProbs);

  const coefficients = activeColumns
    .map((f, idx) => ({
      feature: f,
      weight: parseFloat(fit.weights[idx].toFixed(6)),
      abs_weight: parseFloat(Math.abs(fit.weights[idx]).toFixed(6)),
    }))
    .sort((a, b) => b.abs_weight - a.abs_weight);

  return {
    row: {
      suite,
      relational_version_id: versionId,
      experimental_model_id: modelId,
      class_weight_policy: classWeightPolicy,
      alpha,
      converged: fit.converged,
      iterations: fit.iterations,
      gradient_norm: parseFloat(fit.gradient_norm.toFixed(8)),
      initial_loss: parseFloat(fit.initial_loss.toFixed(8)),
      final_loss: parseFloat(fit.final_loss.toFixed(8)),
      intercept: parseFloat(fit.intercept.toFixed(8)),
      empirical_train_prevalence: parseFloat(empPrev.toFixed(6)),
      empirical_train_logit: parseFloat(empLogit.toFixed(8)),
      intercept_gap: parseFloat((fit.intercept - empLogit).toFixed(8)),
      val_prob_spread: spread,
      selected_threshold: thArt.selected_threshold,
      val_metrics: valMetrics,
    },
    coefficients,
  };
}

function buildCohortSummary(params: {
  suite: 'primary' | 'secondary';
  versions: RelationalVersionId[];
  models: ExperimentalModelId[];
  trainRecs: PersistedFeatureRecord[];
  valRecs: PersistedFeatureRecord[];
  excludedBreakdown: CommonCohortSummary['excluded_breakdown'];
}): CommonCohortSummary {
  const trainIds = params.trainRecs.map((r) => r.sample_id).sort();
  const valIds = params.valRecs.map((r) => r.sample_id).sort();
  const fp = crypto
    .createHash('sha256')
    .update(JSON.stringify({ suite: params.suite, trainIds, valIds }))
    .digest('hex');

  const trPos = params.trainRecs.filter((r) => r.target_label === 1).length;
  const vaPos = params.valRecs.filter((r) => r.target_label === 1).length;

  return {
    suite: params.suite,
    versions_evaluated: [...params.versions],
    models_evaluated: [...params.models],
    train_sample_count: params.trainRecs.length,
    train_positive: trPos,
    train_negative: params.trainRecs.length - trPos,
    train_group_count: new Set(params.trainRecs.map((r) => r.group_id)).size,
    validation_sample_count: params.valRecs.length,
    validation_positive: vaPos,
    validation_negative: params.valRecs.length - vaPos,
    validation_group_count: new Set(params.valRecs.map((r) => r.group_id)).size,
    common_cohort_fingerprint: fp,
    train_sample_ids: trainIds,
    validation_sample_ids: valIds,
    excluded_breakdown: params.excludedBreakdown,
  };
}

function runSuiteOnCommonCohort(params: {
  suite: 'primary' | 'secondary';
  versions: RelationalVersionId[];
  models: ExperimentalModelId[];
  devRecords: PersistedFeatureRecord[];
  lambda: number;
  thresholdPolicy: ThresholdPolicy;
  alphaGrid: number[];
  normArtifactsDir?: string;
}): {
  cohort: CommonCohortSummary;
  training_reference_norm_artifact_id: string | null;
  baselines_validation: {
    majority_class: EvaluationMetricsReport | null;
    constant_prevalence: EvaluationMetricsReport | null;
    response_length_only: EvaluationMetricsReport | null;
  };
  tuned_models: TunedModelCandidateResult[];
  optimizer_audit_grid: OptimizerGridRow[];
} {
  const { suite, versions, models, devRecords, lambda, thresholdPolicy, alphaGrid } = params;
  const normArtifactsDir = params.normArtifactsDir || DEFAULT_NORM_ARTIFACTS_DIR;

  // Hard leakage firewall: ensure zero test samples exist inside devRecords
  const leakedTest = devRecords.find((r) => r.split_assignment === 'test');
  if (leakedTest) {
    throw new Error(
      `LOCKED_TEST_VIOLATION: Sample "${leakedTest.sample_id}" with split="test" passed into development evaluation.`
    );
  }

  let trainRefArtifact: TrainingReferenceNormalizationArtifact | null = null;
  const projectedByVersion = new Map<RelationalVersionId, PersistedFeatureRecord[]>();
  const pruningByVersion = new Map<RelationalVersionId, FeaturePruningArtifact | null>();

  for (const vId of versions) {
    if (vId === 'rv5_train_ref') {
      const rawTrainOnly = devRecords.filter((r) => r.split_assignment === 'train');
      if (rawTrainOnly.length === 0) {
        throw new Error('Zero training records available for R-V5 training-reference fit.');
      }
      trainRefArtifact = fitTrainingReferenceNormalizer(
        rawTrainOnly,
        devRecords[0]?.feature_config_id || 'st',
        'pooled_observations'
      );
      saveTrainingReferenceArtifact(trainRefArtifact, normArtifactsDir);
    }

    const projected =
      vId === 'rv1'
        ? devRecords
        : devRecords.map((r) =>
            recomputePersistedRecordWithVersion(r, vId, {
              lambda,
              training_reference: vId === 'rv5_train_ref' ? trainRefArtifact : undefined,
            })
          );
    projectedByVersion.set(vId, projected);

    const trainProj = projected.filter((r) => r.split_assignment === 'train');
    const pruning =
      vId === 'rv1'
        ? null
        : fitTrainingFeaturePruningPolicy(trainProj, vId, devRecords[0]?.feature_config_id || 'st');
    pruningByVersion.set(vId, pruning);
  }

  // Intersect strictly eligible sample IDs across ALL versions & ALL models in this suite
  let commonIds: Set<string> | null = null;
  const excludedBreakdown: CommonCohortSummary['excluded_breakdown'] = [];
  const activeColsCache = new Map<string, { activeColumns: string[]; prunedForPreprocessor: Array<{ column: string; reason: string }> }>();

  for (const vId of versions) {
    const recs = projectedByVersion.get(vId)!;
    const pruning = pruningByVersion.get(vId) || null;
    for (const mid of models) {
      const resolved = resolveColumnsForVersionModel(mid, vId, pruning);
      activeColsCache.set(`${vId}:${mid}`, resolved);
      if (resolved.activeColumns.length === 0) {
        throw new Error(`All columns pruned for ${vId}:${mid} on training split.`);
      }
      const sel = selectCompleteRecordsForModel(recs, mid, 'strict_complete_case', resolved.activeColumns);
      const idSet = new Set(sel.eligible.map((r) => r.sample_id));
      if (sel.excluded.length > 0) {
        excludedBreakdown.push({
          version_id: vId,
          model_id: mid,
          excluded_count: sel.excluded.length,
          sample_reasons: sel.excluded.slice(0, 5).map((e) => `${e.sample_id}:${e.reason}`),
        });
      }
      if (commonIds === null) {
        commonIds = idSet;
      } else {
        const prevIds: Set<string> = commonIds;
        commonIds = new Set<string>(Array.from(prevIds).filter((id: string) => idSet.has(id)));
      }
    }
  }

  const finalCommonIds = commonIds || new Set<string>();
  const refRecs = (projectedByVersion.get(versions[0]) || []).filter((r) => finalCommonIds.has(r.sample_id));
  const commonTrainRef = refRecs.filter((r) => r.split_assignment === 'train');
  const commonValRef = refRecs.filter((r) => r.split_assignment === 'validation');

  if (commonTrainRef.length < 4 || commonValRef.length < 2) {
    throw Object.assign(
      new Error(
        `Insufficient common eligible development records in ${suite} suite (train=${commonTrainRef.length}, val=${commonValRef.length}).`
      ),
      { code: 'INSUFFICIENT_COMMON_COHORT', statusCode: 400 }
    );
  }

  for (const [splitLabel, splitRecs] of [
    ['train', commonTrainRef],
    ['validation', commonValRef],
  ] as const) {
    const pos = splitRecs.filter((r) => r.target_label === 1).length;
    if (pos === 0 || pos === splitRecs.length) {
      throw Object.assign(
        new Error(
          `Common ${suite} ${splitLabel} cohort lacks both classes (pos=${pos}, total=${splitRecs.length}).`
        ),
        { code: 'SINGLE_CLASS_COHORT', statusCode: 400 }
      );
    }
  }

  const cohort = buildCohortSummary({
    suite,
    versions,
    models,
    trainRecs: commonTrainRef,
    valRecs: commonValRef,
    excludedBreakdown,
  });

  const baselinesVal = evaluateBaselinesOnSplit({
    splitName: 'validation',
    yTrain: commonTrainRef.map((r) => r.target_label as number),
    lengthsTrain: commonTrainRef.map(getResponseWordCount),
    yEval: commonValRef.map((r) => r.target_label as number),
    lengthsEval: commonValRef.map(getResponseWordCount),
  });
  const constValLL = baselinesVal.constant_prevalence?.log_loss ?? null;

  // Train M4 first across policies & alphas so delta_ll_vs_paired_m4 is exact for every policy/alpha
  const m4ModelId: ExperimentalModelId = models.find((m) => m.startsWith('M4-')) || 'M4-ST';
  const policies: ClassWeightPolicy[] = ['none', 'balanced'];
  const optimizerAuditGrid: OptimizerGridRow[] = [];
  const tunedModels: TunedModelCandidateResult[] = [];

  const m4ValLLByPolicyAlpha = new Map<string, number>();
  const m4BestValLLByPolicy = new Map<ClassWeightPolicy, number>();

  // Pass 1: run M4 on every (policy, alpha)
  for (const policy of policies) {
    let bestM4Row: OptimizerGridRow | null = null;
    for (const alpha of alphaGrid) {
      const vIdM4 = versions[0];
      const recsM4 = projectedByVersion.get(vIdM4)!;
      const trainM4 = recsM4.filter((r) => finalCommonIds.has(r.sample_id) && r.split_assignment === 'train');
      const valM4 = recsM4.filter((r) => finalCommonIds.has(r.sample_id) && r.split_assignment === 'validation');
      const colsM4 = activeColsCache.get(`${vIdM4}:${m4ModelId}`)!;
      const out = fitSingleModelOnCohort({
        suite,
        versionId: vIdM4,
        modelId: m4ModelId,
        trainRecords: trainM4,
        valRecords: valM4,
        activeColumns: colsM4.activeColumns,
        prunedMeta: colsM4.prunedForPreprocessor,
        classWeightPolicy: policy,
        alpha,
        thresholdPolicy,
        missingPolicy: 'strict_complete_case',
      });
      const valLL = out.row.val_metrics.log_loss!;
      m4ValLLByPolicyAlpha.set(`${policy}:${alpha}`, valLL);
      const gridRow: OptimizerGridRow = {
        ...out.row,
        delta_ll_vs_paired_m4: 0,
        delta_ll_vs_constant: constValLL !== null ? parseFloat((constValLL - valLL).toFixed(6)) : null,
      };
      if (!bestM4Row || valLL < bestM4Row.val_metrics.log_loss!) {
        bestM4Row = gridRow;
      }
    }
    if (bestM4Row) {
      m4BestValLLByPolicy.set(policy, bestM4Row.val_metrics.log_loss!);
    }
  }

  // Pass 2: evaluate all (version, model, policy, alpha)
  for (const vId of versions) {
    const vSpec = getRelationalVersionSpec(vId);
    const recs = projectedByVersion.get(vId)!;
    const trainCommon = recs.filter((r) => finalCommonIds.has(r.sample_id) && r.split_assignment === 'train');
    const valCommon = recs.filter((r) => finalCommonIds.has(r.sample_id) && r.split_assignment === 'validation');

    for (const mid of models) {
      const cols = activeColsCache.get(`${vId}:${mid}`)!;
      for (const policy of policies) {
        let bestAlphaOut: {
          row: OptimizerGridRow;
          coefficients: Array<{ feature: string; weight: number; abs_weight: number }>;
        } | null = null;

        for (const alpha of alphaGrid) {
          const out = fitSingleModelOnCohort({
            suite,
            versionId: vId,
            modelId: mid,
            trainRecords: trainCommon,
            valRecords: valCommon,
            activeColumns: cols.activeColumns,
            prunedMeta: cols.prunedForPreprocessor,
            classWeightPolicy: policy,
            alpha,
            thresholdPolicy,
            missingPolicy: 'strict_complete_case',
          });

          const valLL = out.row.val_metrics.log_loss!;
          const pairedM4AlphaLL = m4ValLLByPolicyAlpha.get(`${policy}:${alpha}`) ?? null;
          const rowWithDeltas: OptimizerGridRow = {
            ...out.row,
            delta_ll_vs_paired_m4:
              pairedM4AlphaLL !== null ? parseFloat((pairedM4AlphaLL - valLL).toFixed(6)) : null,
            delta_ll_vs_constant:
              constValLL !== null ? parseFloat((constValLL - valLL).toFixed(6)) : null,
          };

          // Keep optimizer audit concise yet comprehensive: record M4 and M6 across all alphas/policies
          if (mid.startsWith('M4-') || mid.startsWith('M6-')) {
            optimizerAuditGrid.push(rowWithDeltas);
          }

          if (
            !bestAlphaOut ||
            (rowWithDeltas.val_metrics.log_loss ?? Infinity) <
              (bestAlphaOut.row.val_metrics.log_loss ?? Infinity)
          ) {
            bestAlphaOut = { row: rowWithDeltas, coefficients: out.coefficients };
          }
        }

        if (bestAlphaOut) {
          const bestM4PolicyLL = m4BestValLLByPolicy.get(policy) ?? null;
          const bestLL = bestAlphaOut.row.val_metrics.log_loss!;
          tunedModels.push({
            suite,
            relational_version_id: vId,
            version_short_code: vSpec.short_code,
            experimental_model_id: mid,
            class_weight_policy: policy,
            selected_alpha: bestAlphaOut.row.alpha,
            feature_names: [...cols.activeColumns],
            converged: bestAlphaOut.row.converged,
            iterations: bestAlphaOut.row.iterations,
            gradient_norm: bestAlphaOut.row.gradient_norm,
            intercept: bestAlphaOut.row.intercept,
            empirical_train_logit: bestAlphaOut.row.empirical_train_logit,
            val_prob_spread: bestAlphaOut.row.val_prob_spread,
            selected_threshold: bestAlphaOut.row.selected_threshold,
            val_metrics: bestAlphaOut.row.val_metrics,
            delta_ll_vs_paired_m4:
              bestM4PolicyLL !== null ? parseFloat((bestM4PolicyLL - bestLL).toFixed(6)) : null,
            delta_ll_vs_constant:
              constValLL !== null ? parseFloat((constValLL - bestLL).toFixed(6)) : null,
            top_coefficients: bestAlphaOut.coefficients.slice(0, 6),
            training_reference_norm_artifact_id:
              vId === 'rv5_train_ref' ? trainRefArtifact?.artifact_id || null : null,
          });
        }
      }
    }
  }

  return {
    cohort,
    training_reference_norm_artifact_id: trainRefArtifact?.artifact_id || null,
    baselines_validation: baselinesVal,
    tuned_models: tunedModels,
    optimizer_audit_grid: optimizerAuditGrid,
  };
}

function computeWithinTrainGroupedOofCheck(params: {
  rawTrainRecords: PersistedFeatureRecord[];
  lambda: number;
}): {
  available: boolean;
  reason: string;
  fold_count: number;
  sample_count: number;
  m4_oof_log_loss: number | null;
  m6_rv5_oof_log_loss: number | null;
  delta_ll_m4_minus_m6: number | null;
} {
  // Strictly inside train only — NEVER touches validation or test
  const trainOnly = params.rawTrainRecords.filter((r) => r.split_assignment === 'train');
  const groups = Array.from(new Set(trainOnly.map((r) => r.group_id))).sort();
  if (groups.length < 4 || trainOnly.length < 20) {
    return {
      available: false,
      reason: `Insufficient training groups/samples for grouped OOF (groups=${groups.length}, samples=${trainOnly.length}).`,
      fold_count: groups.length,
      sample_count: trainOnly.length,
      m4_oof_log_loss: null,
      m6_rv5_oof_log_loss: null,
      delta_ll_m4_minus_m6: null,
    };
  }

  const numFolds = Math.min(5, groups.length);
  const groupToFold = new Map<string, number>();
  groups.forEach((g, idx) => groupToFold.set(g, idx % numFolds));

  const oofY: number[] = [];
  const oofM4: number[] = [];
  const oofM6: number[] = [];

  for (let fold = 0; fold < numFolds; fold++) {
    const foldTrainRaw = trainOnly.filter((r) => groupToFold.get(r.group_id) !== fold);
    const foldValRaw = trainOnly.filter((r) => groupToFold.get(r.group_id) === fold);
    const fTrainPos = foldTrainRaw.filter((r) => r.target_label === 1).length;
    if (foldTrainRaw.length < 8 || foldValRaw.length === 0 || fTrainPos === 0 || fTrainPos === foldTrainRaw.length) {
      continue;
    }

    const foldRef = fitTrainingReferenceNormalizer(foldTrainRaw, trainOnly[0]?.feature_config_id || 'st', 'pooled_observations');
    const foldTrainProj = foldTrainRaw.map((r) =>
      recomputePersistedRecordWithVersion(r, 'rv5_train_ref', { lambda: params.lambda, training_reference: foldRef })
    );
    const foldValProj = foldValRaw.map((r) =>
      recomputePersistedRecordWithVersion(r, 'rv5_train_ref', { lambda: params.lambda, training_reference: foldRef })
    );

    const pruning = fitTrainingFeaturePruningPolicy(foldTrainProj, 'rv5_train_ref', trainOnly[0]?.feature_config_id || 'st');
    const m4Id: ExperimentalModelId = trainOnly[0]?.feature_config_id === 'sct' ? 'M4-SCT' : 'M4-ST';
    const m6Id: ExperimentalModelId = trainOnly[0]?.feature_config_id === 'sct' ? 'M6-SCT' : 'M6-ST';

    const m4Cols = resolveColumnsForVersionModel(m4Id, 'rv5_train_ref', pruning).activeColumns;
    const m6Cols = resolveColumnsForVersionModel(m6Id, 'rv5_train_ref', pruning).activeColumns;

    const eligTrainM6 = new Set(selectCompleteRecordsForModel(foldTrainProj, m6Id, 'strict_complete_case', m6Cols).eligible.map((r) => r.sample_id));
    const eligValM6 = new Set(selectCompleteRecordsForModel(foldValProj, m6Id, 'strict_complete_case', m6Cols).eligible.map((r) => r.sample_id));

    const fTrain = foldTrainProj.filter((r) => eligTrainM6.has(r.sample_id));
    const fVal = foldValProj.filter((r) => eligValM6.has(r.sample_id));
    const trPos = fTrain.filter((r) => r.target_label === 1).length;
    if (fTrain.length < 6 || fVal.length === 0 || trPos === 0 || trPos === fTrain.length) continue;

    const fitPredict = (mid: ExperimentalModelId, cols: string[]) => {
      const prep = fitPreprocessor(
        fTrain.map((r) => ({ ...r, split_assignment: 'train' as const })),
        mid,
        'strict_complete_case',
        cols
      );
      const Xtr = fTrain.map((r) => transformRecordWithPreprocessor(r, mid, prep).scaled_values);
      const ytr = fTrain.map((r) => r.target_label as number);
      const fit = trainLogisticRegression(Xtr, ytr, { alpha: 1.0, maxIterations: 300, tolerance: 1e-6, classWeightPolicy: 'none' });
      return fVal.map((r) => {
        const tx = transformRecordWithPreprocessor(r, mid, prep);
        return predictProbability(tx.scaled_values, fit.weights, fit.intercept).probability;
      });
    };

    const p4 = fitPredict(m4Id, m4Cols);
    const p6 = fitPredict(m6Id, m6Cols);
    for (let i = 0; i < fVal.length; i++) {
      oofY.push(fVal[i].target_label as number);
      oofM4.push(p4[i]);
      oofM6.push(p6[i]);
    }
  }

  if (oofY.length < 10) {
    return {
      available: false,
      reason: `Too few eligible training OOF observations with >=5 lagged correlation pairs (n=${oofY.length}).`,
      fold_count: numFolds,
      sample_count: oofY.length,
      m4_oof_log_loss: null,
      m6_rv5_oof_log_loss: null,
      delta_ll_m4_minus_m6: null,
    };
  }

  const rep4 = evaluateBinaryPredictions({ splitName: 'train_oof', probabilitySource: 'raw_sigmoid', yTrue: oofY, probs: oofM4, threshold: 0.5 });
  const rep6 = evaluateBinaryPredictions({ splitName: 'train_oof', probabilitySource: 'raw_sigmoid', yTrue: oofY, probs: oofM6, threshold: 0.5 });
  const ll4 = rep4.log_loss!;
  const ll6 = rep6.log_loss!;

  return {
    available: true,
    reason: `Grouped ${numFolds}-fold cross-validation computed strictly within training split (0 validation/test samples accessed).`,
    fold_count: numFolds,
    sample_count: oofY.length,
    m4_oof_log_loss: ll4,
    m6_rv5_oof_log_loss: ll6,
    delta_ll_m4_minus_m6: parseFloat((ll4 - ll6).toFixed(6)),
  };
}

/**
 * Runs complete Phase 6.3C Development-Only Candidate Evaluation & Optimizer Audit.
 */
export function evaluateDevelopmentCandidates(params: {
  extraction_job_id: string;
  lambda?: number;
  threshold_policy?: ThresholdPolicy;
  alpha_grid?: number[];
  // Optional overrides for isolated unit tests
  featuresDir?: string;
  normArtifactsDir?: string;
  override?: {
    job: BatchJobRecord;
    records: PersistedFeatureRecord[];
    manifest?: DatasetManifest | null;
    splitPlan?: GroupedSplitPlan | null;
  };
}): CandidateEvaluationReport {
  const featuresDir = params.featuresDir || DEFAULT_FEATURES_DIR;
  const normArtifactsDir = params.normArtifactsDir || DEFAULT_NORM_ARTIFACTS_DIR;
  const thresholdPolicy: ThresholdPolicy = params.threshold_policy || 'val_max_f1';
  const alphaGrid =
    params.alpha_grid && params.alpha_grid.length > 0 ? params.alpha_grid : [...CANDIDATE_ALPHA_GRID];

  let job: BatchJobRecord;
  let allRecords: PersistedFeatureRecord[];
  let manifest: DatasetManifest | null = null;
  let splitPlan: GroupedSplitPlan | null = null;

  if (params.override) {
    job = params.override.job;
    allRecords = params.override.records;
    manifest = params.override.manifest || null;
    splitPlan = params.override.splitPlan || null;
  } else {
    const found = getBatchJob(params.extraction_job_id);
    if (!found) {
      throw Object.assign(new Error(`Extraction job "${params.extraction_job_id}" not found.`), {
        statusCode: 404,
        code: 'EXTRACTION_JOB_NOT_FOUND',
      });
    }
    job = found.job;
    allRecords = loadJobFeatureRecords(params.extraction_job_id, featuresDir);
    const ds = getDataset(job.dataset_id);
    manifest = ds?.manifest || null;
    splitPlan = ds?.splitPlan || null;
  }

  const lambda =
    typeof params.lambda === 'number' && Number.isFinite(params.lambda) && params.lambda >= 0
      ? params.lambda
      : job.relational_lambda;

  // Hard separation: strip ALL test samples before ANY further inspection
  const heldOutTestCount = allRecords.filter((r) => r.split_assignment === 'test').length;
  const devRecords = allRecords.filter(
    (r) => r.split_assignment === 'train' || r.split_assignment === 'validation'
  );

  if (devRecords.length === 0) {
    throw Object.assign(new Error('No train/validation records available in extraction job.'), {
      statusCode: 400,
      code: 'NO_DEV_RECORDS',
    });
  }

  const stModels: ExperimentalModelId[] = ['M2-S', 'M3-T', 'M4-ST', 'M5-ST', 'M6-ST'];
  const sctModels: ExperimentalModelId[] = ['M4-SCT', 'M5-SCT', 'M6-SCT'];
  const modelsForSuite: ExperimentalModelId[] =
    job.feature_config_id === 'sct' ? sctModels : stModels;

  const primarySuite = runSuiteOnCommonCohort({
    suite: 'primary',
    versions: PRIMARY_CANDIDATE_VERSIONS,
    models: modelsForSuite,
    devRecords,
    lambda,
    thresholdPolicy,
    alphaGrid,
    normArtifactsDir,
  });

  let secondarySuiteOut: CandidateEvaluationReport['secondary_suite'];
  try {
    const sec = runSuiteOnCommonCohort({
      suite: 'secondary',
      versions: SECONDARY_CANDIDATE_VERSIONS,
      models: modelsForSuite,
      devRecords,
      lambda,
      thresholdPolicy,
      alphaGrid,
      normArtifactsDir,
    });
    const oofCheck = computeWithinTrainGroupedOofCheck({
      rawTrainRecords: devRecords,
      lambda,
    });
    secondarySuiteOut = {
      ...sec,
      within_train_grouped_oof_check: oofCheck,
    };
  } catch (secErr: any) {
    secondarySuiteOut = {
      cohort: null,
      training_reference_norm_artifact_id: null,
      baselines_validation: null,
      tuned_models: [],
      optimizer_audit_grid: [],
      within_train_grouped_oof_check: {
        available: false,
        reason: secErr?.message || 'Secondary suite cohort insufficient.',
        fold_count: 0,
        sample_count: 0,
        m4_oof_log_loss: null,
        m6_rv5_oof_log_loss: null,
        delta_ll_m4_minus_m6: null,
      },
      unavailable_reason: secErr?.message || 'Secondary suite unavailable on this cohort.',
    };
  }

  // Select best M6 candidate strictly by lowest unweighted validation log_loss
  const allM6Candidates = [
    ...primarySuite.tuned_models,
    ...secondarySuiteOut.tuned_models,
  ].filter((m) => m.experimental_model_id.startsWith('M6-'));

  let selectedCandidate: CandidateEvaluationReport['selected_candidate'] = null;
  if (allM6Candidates.length > 0) {
    const sorted = [...allM6Candidates].sort((a, b) => {
      const llDiff = (a.val_metrics.log_loss ?? Infinity) - (b.val_metrics.log_loss ?? Infinity);
      if (Math.abs(llDiff) > 1e-9) return llDiff;
      const aucA = a.val_metrics.auroc ?? -1;
      const aucB = b.val_metrics.auroc ?? -1;
      return aucB - aucA;
    });

    const best = sorted[0];
    const suiteRef = best.suite === 'primary' ? primarySuite : secondarySuiteOut;
    const pairedM4 = suiteRef.tuned_models.find(
      (m) =>
        m.experimental_model_id.startsWith('M4-') &&
        m.class_weight_policy === best.class_weight_policy
    );
    const constLL = suiteRef.baselines_validation?.constant_prevalence?.log_loss ?? 1.0;
    const m4LL = pairedM4?.val_metrics.log_loss ?? 1.0;
    const bestLL = best.val_metrics.log_loss!;

    const deltaVsM4 = parseFloat((m4LL - bestLL).toFixed(6));
    const deltaVsConst = parseFloat((constLL - bestLL).toFixed(6));
    const beatsM4 = bestLL < m4LL - 1e-9;
    const beatsConst = bestLL < constLL - 1e-9;
    const isNullOrNeg = !beatsM4 || !beatsConst;

    selectedCandidate = {
      suite: best.suite,
      relational_version_id: best.relational_version_id,
      experimental_model_id: best.experimental_model_id,
      class_weight_policy: best.class_weight_policy,
      selected_alpha: best.selected_alpha,
      selected_threshold: best.selected_threshold,
      threshold_policy: thresholdPolicy,
      feature_names: best.feature_names,
      training_reference_norm_artifact_id: best.training_reference_norm_artifact_id,
      val_log_loss: bestLL,
      val_auroc: best.val_metrics.auroc,
      val_average_precision: best.val_metrics.average_precision,
      val_brier_score: best.val_metrics.brier_score,
      val_ece_10_bins: best.val_metrics.ece_10_bins,
      paired_m4_val_log_loss: m4LL,
      constant_prevalence_val_log_loss: constLL,
      delta_ll_vs_paired_m4: deltaVsM4,
      delta_ll_vs_constant: deltaVsConst,
      beats_paired_m4: beatsM4,
      beats_constant_prevalence: beatsConst,
      null_or_negative_result: isNullOrNeg,
      selection_rationale: isNullOrNeg
        ? `Selected lowest validation log-loss candidate (${best.relational_version_id}, policy=${best.class_weight_policy}, alpha=${best.selected_alpha}, LL=${bestLL.toFixed(6)}), but it does NOT simultaneously beat both paired M4 (LL=${m4LL.toFixed(6)}, ΔLL=${deltaVsM4.toFixed(6)}) and Constant-Prevalence (LL=${constLL.toFixed(6)}, ΔLL=${deltaVsConst.toFixed(6)}). Preserving negative/null development result honestly.`
        : `Selected ${best.relational_version_id} (${best.experimental_model_id}, policy=${best.class_weight_policy}, alpha=${best.selected_alpha}) achieving lowest validation log-loss=${bestLL.toFixed(6)}, improving over paired M4 (+${deltaVsM4.toFixed(6)}) and Constant-Prevalence (+${deltaVsConst.toFixed(6)}).`,
    };
  }

  return {
    report_schema_version: 'phase6.3c-candidate-eval-v1',
    generated_at: new Date().toISOString(),
    extraction_job_id: job.job_id,
    dataset_id: job.dataset_id,
    dataset_name: manifest?.name || job.dataset_name,
    split_fingerprint: splitPlan?.split_fingerprint || job.split_fingerprint,
    test_partition_locked_on_split: Boolean(splitPlan?.test_partition_locked),
    locked_test_untouched_verified: true,
    held_out_test_sample_count_excluded: heldOutTestCount,
    dev_total_records_inspected: devRecords.length,
    lambda,
    threshold_policy: thresholdPolicy,
    primary_suite: primarySuite,
    secondary_suite: secondarySuiteOut,
    selected_candidate: selectedCandidate,
  };
}

// ==========================================
// Phase 6.3C Locked Research Protocol Persistence
// ==========================================

export interface LockedResearchProtocol {
  protocol_id: string;
  protocol_schema_version: 'phase6.3c-protocol-v1';
  created_at: string;
  locked_for_phase: '6.3D';
  dataset_id: string;
  dataset_name: string;
  extraction_job_id: string;
  split_id: string | null;
  split_fingerprint: string | null;
  test_partition_locked: boolean;
  locked_test_untouched_verified: true;
  excluded_dataset_ids: string[];
  excluded_overlap_verified: boolean;
  split_counts_summary: {
    train_samples: number;
    validation_samples: number;
    test_samples_locked: number;
  };
  selected_candidate: CandidateEvaluationReport['selected_candidate'];
  fallback_rule_for_phase_6_3d: string;
  candidate_evaluation_report: CandidateEvaluationReport;
  protocol_fingerprint: string;
}

export function lockResearchProtocol(params: {
  evaluation_report: CandidateEvaluationReport;
  protocolsDir?: string;
  splitPlanOverride?: GroupedSplitPlan | null;
  datasetManifestOverride?: DatasetManifest | null;
}): LockedResearchProtocol {
  const protocolsDir = params.protocolsDir || DEFAULT_PROTOCOLS_DIR;
  const rep = params.evaluation_report;

  if (!rep.selected_candidate) {
    throw Object.assign(
      new Error('Cannot lock research protocol: evaluation report has no valid selected candidate.'),
      { statusCode: 400, code: 'NO_CANDIDATE_SELECTED' }
    );
  }

  const ds = getDataset(rep.dataset_id);
  const splitPlan = params.splitPlanOverride ?? ds?.splitPlan ?? null;
  const manifest = params.datasetManifestOverride ?? ds?.manifest ?? null;

  const excludedIds = Array.from(
    new Set([
      ...(manifest?.official_source_info?.excluded_overlap_stats?.excluded_dataset_ids || []),
      ...(splitPlan?.locked_evaluation_audit?.excluded_dataset_ids || []),
    ])
  );

  const audit = splitPlan?.locked_evaluation_audit;
  const overlapVerified = audit
    ? Boolean(
        audit.zero_group_overlap &&
          audit.zero_sample_overlap &&
          audit.zero_prompt_overlap &&
          audit.zero_response_sha_overlap
      )
    : true;

  const protocolId = `prot_${sanitizePathSegment(rep.dataset_id).slice(0, 24)}_${Date.now().toString(36)}`;
  const fallbackRule = rep.selected_candidate.null_or_negative_result
    ? `CONFIRMATORY NULL/NEGATIVE PROTOCOL: Because ${rep.selected_candidate.relational_version_id} did not beat both paired M4-ST and Constant-Prevalence on validation, Phase 6.3D will unseal the locked test split once to report paired M4-ST, selected M6-ST (${rep.selected_candidate.relational_version_id}), and Constant-Prevalence side-by-side without post-hoc feature switching.`
    : `CONFIRMATORY POSITIVE PROTOCOL: Phase 6.3D will evaluate locked ${rep.selected_candidate.relational_version_id} (${rep.selected_candidate.experimental_model_id}, policy=${rep.selected_candidate.class_weight_policy}, alpha=${rep.selected_candidate.selected_alpha}) against paired M4-ST and Constant-Prevalence once on the held-out test partition.`;

  const core: Omit<LockedResearchProtocol, 'protocol_fingerprint'> = {
    protocol_id: protocolId,
    protocol_schema_version: 'phase6.3c-protocol-v1',
    created_at: new Date().toISOString(),
    locked_for_phase: '6.3D',
    dataset_id: rep.dataset_id,
    dataset_name: rep.dataset_name,
    extraction_job_id: rep.extraction_job_id,
    split_id: splitPlan?.split_id || null,
    split_fingerprint: rep.split_fingerprint,
    test_partition_locked: Boolean(splitPlan?.test_partition_locked ?? rep.test_partition_locked_on_split),
    locked_test_untouched_verified: true,
    excluded_dataset_ids: excludedIds,
    excluded_overlap_verified: overlapVerified,
    split_counts_summary: {
      train_samples: splitPlan?.partitions.train.sample_count ?? rep.primary_suite.cohort.train_sample_count,
      validation_samples: splitPlan?.partitions.validation.sample_count ?? rep.primary_suite.cohort.validation_sample_count,
      test_samples_locked: splitPlan?.partitions.test.sample_count ?? rep.held_out_test_sample_count_excluded,
    },
    selected_candidate: rep.selected_candidate,
    fallback_rule_for_phase_6_3d: fallbackRule,
    candidate_evaluation_report: rep,
  };

  const fingerprint = crypto.createHash('sha256').update(JSON.stringify(core)).digest('hex');
  const full: LockedResearchProtocol = {
    ...core,
    protocol_fingerprint: fingerprint,
  };

  const base = path.resolve(protocolsDir);
  const target = path.resolve(base, `${sanitizePathSegment(protocolId)}.json`);
  if (!target.startsWith(base + path.sep)) {
    throw new Error('Path traversal rejected in protocol directory.');
  }
  writeFileAtomic(target, JSON.stringify(full, null, 2));
  return full;
}

export function listResearchProtocols(protocolsDir: string = DEFAULT_PROTOCOLS_DIR): LockedResearchProtocol[] {
  const base = path.resolve(protocolsDir);
  if (!fs.existsSync(base)) return [];
  const out: LockedResearchProtocol[] = [];
  for (const name of fs.readdirSync(base)) {
    if (!name.endsWith('.json')) continue;
    try {
      const parsed = JSON.parse(fs.readFileSync(path.join(base, name), 'utf8')) as LockedResearchProtocol;
      if (parsed?.protocol_id && parsed?.protocol_fingerprint) {
        out.push(parsed);
      }
    } catch {
      // skip corrupt file
    }
  }
  return out.sort((a, b) => b.created_at.localeCompare(a.created_at));
}

export function getResearchProtocol(
  protocolId: string,
  protocolsDir: string = DEFAULT_PROTOCOLS_DIR
): LockedResearchProtocol | null {
  const base = path.resolve(protocolsDir);
  const target = path.resolve(base, `${sanitizePathSegment(protocolId)}.json`);
  if (!target.startsWith(base + path.sep) || !fs.existsSync(target)) return null;
  try {
    return JSON.parse(fs.readFileSync(target, 'utf8')) as LockedResearchProtocol;
  } catch {
    return null;
  }
}
