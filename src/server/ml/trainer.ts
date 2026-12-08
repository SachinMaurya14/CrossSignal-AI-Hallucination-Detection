/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Machine Learning Detector Trainer, Artifact Persistence & Job Runner
 *
 * SCIENTIFIC INTEGRITY INVARIANTS:
 * - Zero LLM generation calls & zero embedding API calls during training (0 / 0).
 * - Preprocessing (mean/std/median), L2 alpha selection, and decision threshold selection
 *   NEVER touch the held-out test partition.
 * - M4 (marginal B) and M6 (B + R) trained & compared on strictly identical paired cohorts.
 * - Missing confidence NEVER switches SCT to ST or fabricates confidence values.
 * - M7 calibration uses only leakage-safe grouped OOF Platt scaling (blocked if insufficient).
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
import { applyPlattCalibration, fitPlattCalibratorGroupedOOF } from './calibration.ts';
import {
  predictProbability,
  trainLogisticRegression,
} from './logisticRegression.ts';
import {
  evaluateBaselinesOnSplit,
  evaluateBinaryPredictions,
  selectDecisionThresholdOnValidation,
} from './metrics.ts';
import {
  buildPairedCohortArtifactMeta,
  computePairedM4M6Cohort,
  verifyPairedModelComparison,
} from './pairedComparison.ts';
import {
  fitPreprocessor,
  selectCompleteRecordsForModel,
  transformRecordWithPreprocessor,
} from './preprocessing.ts';
import { assessJobTrainingReadiness } from './readiness.ts';
import { getModelSpec, getModelsForConfig } from './registry.ts';
import {
  DEFAULT_NORM_ARTIFACTS_DIR,
  FeaturePruningArtifact,
  fitTrainingFeaturePruningPolicy,
  fitTrainingReferenceNormalizer,
  getVersionedPredictorColumns,
  isValidRelationalVersionId,
  recomputePersistedRecordWithVersion,
  RelationalVersionId,
  saveTrainingReferenceArtifact,
  TrainingReferenceNormalizationArtifact,
} from '../research/relationalMath.ts';
import type {
  ClassWeightPolicy,
  EvaluationMetricsReport,
  ExperimentalModelId,
  LearnedCoefficientEntry,
  MissingValuePolicy,
  PairedCohortArtifactMeta,
  PairedComparisonMode,
  PlattCalibratorArtifact,
  ThresholdPolicy,
  ThresholdSelectionArtifact,
  TrainedModelArtifact,
  TrainingJobRecord,
  TrainingReadinessAssessment,
} from './types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const ARTIFACT_SCHEMA_VERSION = 'phase6.2-artifact-v1';
export const DEFAULT_MODELS_DIR = path.resolve(__dirname, '../../../data/research/models');
export const DEFAULT_TRAINING_JOBS_DIR = path.resolve(
  __dirname,
  '../../../data/research/training_jobs'
);
export const DEFAULT_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0];

const inMemoryModels = new Map<string, TrainedModelArtifact>();
const inMemoryTrainingJobs = new Map<string, TrainingJobRecord>();
const activeTrainingPromises = new Map<string, Promise<void>>();

function writeFileAtomic(targetPath: string, content: string): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmpPath, content, 'utf8');
  fs.renameSync(tmpPath, targetPath);
}

function resolveModelPath(modelId: string, modelsDir: string = DEFAULT_MODELS_DIR): string {
  const base = path.resolve(modelsDir);
  const safe = sanitizePathSegment(modelId);
  const target = path.resolve(base, `${safe}.json`);
  if (!target.startsWith(base + path.sep)) {
    throw new Error('Path traversal rejected in model artifact resolution.');
  }
  return target;
}

function resolveTrainingJobPath(
  trainingJobId: string,
  trainingJobsDir: string = DEFAULT_TRAINING_JOBS_DIR
): string {
  const base = path.resolve(trainingJobsDir);
  const safe = sanitizePathSegment(trainingJobId);
  const target = path.resolve(base, `${safe}.json`);
  if (!target.startsWith(base + path.sep)) {
    throw new Error('Path traversal rejected in training job resolution.');
  }
  return target;
}

export function computeModelArtifactFingerprint(
  artifact: Omit<TrainedModelArtifact, 'model_artifact_fingerprint' | 'test_evaluation_separated'>
): string {
  return crypto.createHash('sha256').update(JSON.stringify(artifact)).digest('hex');
}

export function verifyModelArtifactIntegrity(artifact: TrainedModelArtifact): boolean {
  const { model_artifact_fingerprint, test_evaluation_separated: _ignoredTest, ...core } = artifact;
  const expected = computeModelArtifactFingerprint(core);
  return model_artifact_fingerprint === expected;
}

function getResponseWordCount(rec: PersistedFeatureRecord): number {
  const unitSum = rec.units.reduce((acc, u) => acc + (u.structural?.word_count ?? 0), 0);
  if (unitSum > 0) return unitSum;
  return rec.units.reduce((acc, u) => acc + ((u.text.match(/\b\w+\b/g) || []).length), 0);
}

export interface ReadinessLookupOverride {
  job: BatchJobRecord;
  records: PersistedFeatureRecord[];
  manifest?: DatasetManifest | null;
  splitPlan?: GroupedSplitPlan | null;
}

export function buildTrainingReadinessForJob(
  extractionJobId: string,
  options?: {
    featuresDir?: string;
    override?: ReadinessLookupOverride;
  }
): {
  readiness: TrainingReadinessAssessment;
  job: BatchJobRecord;
  records: PersistedFeatureRecord[];
  manifest: DatasetManifest | null;
  splitPlan: GroupedSplitPlan | null;
} {
  if (options?.override) {
    const { job, records, manifest = null, splitPlan = null } = options.override;
    return {
      readiness: assessJobTrainingReadiness({ job, records, manifest, splitPlan }),
      job,
      records,
      manifest,
      splitPlan,
    };
  }

  const foundJob = getBatchJob(extractionJobId);
  if (!foundJob) {
    const err = new Error(`Extraction job "${extractionJobId}" not found.`);
    (err as any).statusCode = 404;
    (err as any).code = 'EXTRACTION_JOB_NOT_FOUND';
    throw err;
  }

  const records = loadJobFeatureRecords(
    extractionJobId,
    options?.featuresDir || DEFAULT_FEATURES_DIR
  );
  const ds = getDataset(foundJob.job.dataset_id);
  const manifest = ds?.manifest || null;
  const splitPlan = ds?.splitPlan || null;

  const readiness = assessJobTrainingReadiness({
    job: foundJob.job,
    records,
    manifest,
    splitPlan,
  });

  return {
    readiness,
    job: foundJob.job,
    records,
    manifest,
    splitPlan,
  };
}

export interface StartTrainingJobParams {
  extraction_job_id: string;
  model_ids?: ExperimentalModelId[];
  alpha_grid?: number[];
  class_weight_policy?: ClassWeightPolicy;
  threshold_policy?: ThresholdPolicy;
  missing_value_policy?: MissingValuePolicy;
  paired_comparison_mode?: PairedComparisonMode;
  relational_version_id?: RelationalVersionId;
  development_only?: boolean;
  allow_smoke_test_training?: boolean;
  force_retrain?: boolean;
  // Test / storage overrides
  featuresDir?: string;
  modelsDir?: string;
  trainingJobsDir?: string;
  normArtifactsDir?: string;
  readinessOverride?: ReadinessLookupOverride;
}

function isComparativeHypothesisModel(mid: ExperimentalModelId): boolean {
  return (
    mid.startsWith('M4-') ||
    mid.startsWith('M5-') ||
    mid.startsWith('M6-') ||
    mid.startsWith('M7-')
  );
}

function resolveVersionedModelColumns(
  baseModelId: ExperimentalModelId,
  versionId: RelationalVersionId,
  pruningArtifact: FeaturePruningArtifact | null
): {
  activeColumns: string[];
  activeMarginal: string[];
  activeRelational: string[];
  removedColumnsMeta: Array<{ column: string; category: string; reason: string }>;
  prunedForPreprocessor: Array<{ column: string; reason: string }>;
  initialCount: number;
} {
  const spec = getModelSpec(baseModelId);
  if (versionId === 'rv1') {
    return {
      activeColumns: [...spec.feature_columns],
      activeMarginal: [...spec.marginal_columns],
      activeRelational: [...spec.relational_columns],
      removedColumnsMeta: [],
      prunedForPreprocessor: [],
      initialCount: spec.feature_columns.length,
    };
  }

  const vSchema = getVersionedPredictorColumns(spec.config_id, versionId);
  let baseMarginal = [...spec.marginal_columns];
  let baseRelational = [...spec.relational_columns];
  let candidateCols = [...spec.feature_columns];

  if (baseModelId === 'M4-ST' || baseModelId === 'M4-SCT') {
    baseMarginal = [...vSchema.b_columns];
    baseRelational = [];
    candidateCols = [...baseMarginal];
  } else if (baseModelId === 'M5-ST' || baseModelId === 'M5-SCT') {
    baseMarginal = [];
    baseRelational = [...vSchema.r_columns];
    candidateCols = [...baseRelational];
  } else if (
    baseModelId === 'M6-ST' ||
    baseModelId === 'M6-SCT' ||
    baseModelId === 'M7-ST' ||
    baseModelId === 'M7-SCT'
  ) {
    baseMarginal = [...vSchema.b_columns];
    baseRelational = [...vSchema.r_columns];
    candidateCols = [...baseMarginal, ...baseRelational];
  }

  const candidateSet = new Set(candidateCols);
  if (!pruningArtifact) {
    return {
      activeColumns: candidateCols,
      activeMarginal: baseMarginal,
      activeRelational: baseRelational,
      removedColumnsMeta: [],
      prunedForPreprocessor: [],
      initialCount: candidateCols.length,
    };
  }

  const retainedSet = new Set(pruningArtifact.retained_columns);
  const removedInScope = pruningArtifact.removed_columns.filter(
    (rc) =>
      candidateSet.has(rc.column) ||
      (rc.category === 'static_mathematical_duplicate' &&
        (baseModelId === 'M5-ST' || baseModelId === 'M6-ST' || baseModelId === 'M7-ST') &&
        rc.column === 'R_directional_conflict_rate')
  );

  const activeColumns = candidateCols.filter((c) => retainedSet.has(c));
  const activeSet = new Set(activeColumns);
  const activeMarginal = baseMarginal.filter((c) => activeSet.has(c));
  const activeRelational = baseRelational.filter((c) => activeSet.has(c));

  const removedMeta = removedInScope.map((r) => ({
    column: r.column,
    category: r.category,
    reason: r.reason,
  }));

  return {
    activeColumns,
    activeMarginal,
    activeRelational,
    removedColumnsMeta: removedMeta,
    prunedForPreprocessor: removedMeta.map((r) => ({ column: r.column, reason: r.reason })),
    initialCount: candidateCols.length + vSchema.removed_static_columns.filter((s) => baseRelational.length > 0 && s.column === 'R_directional_conflict_rate').length,
  };
}

function trainSingleExperimentalModel(params: {
  experimentalModelId: ExperimentalModelId;
  trainingJobId: string;
  job: BatchJobRecord;
  records: PersistedFeatureRecord[];
  manifest: DatasetManifest | null;
  readiness: TrainingReadinessAssessment;
  alphaGrid: number[];
  classWeightPolicy: ClassWeightPolicy;
  thresholdPolicy: ThresholdPolicy;
  missingPolicy: MissingValuePolicy;
  cohortWhitelist?: Set<string> | null;
  pairedCohortMeta?: PairedCohortArtifactMeta | null;
  versionId?: RelationalVersionId;
  developmentOnly?: boolean;
  trainingRefNormArtifactId?: string | null;
  pruningArtifact?: FeaturePruningArtifact | null;
  splitTestPartitionLocked?: boolean;
}): TrainedModelArtifact {
  const {
    experimentalModelId,
    trainingJobId,
    job,
    records,
    manifest,
    readiness,
    alphaGrid,
    classWeightPolicy,
    thresholdPolicy,
    missingPolicy,
    cohortWhitelist,
    pairedCohortMeta,
    versionId = 'rv1',
    developmentOnly = false,
    trainingRefNormArtifactId = null,
    pruningArtifact = null,
    splitTestPartitionLocked = false,
  } = params;

  const spec = getModelSpec(experimentalModelId);
  const isCalibratedWrapper = Boolean(spec.wraps_base_model);
  const baseModelId = spec.wraps_base_model || experimentalModelId;

  const resolvedCols = resolveVersionedModelColumns(baseModelId, versionId, pruningArtifact);
  if (resolvedCols.activeColumns.length === 0) {
    throw Object.assign(
      new Error(`All candidate features for ${experimentalModelId} under ${versionId} were pruned cleanly on training split.`),
      { code: 'ALL_FEATURES_PRUNED' }
    );
  }
  const featureOverride = versionId === 'rv1' ? undefined : resolvedCols.activeColumns;

  if (spec.requires_confidence && job.feature_config_id !== 'sct') {
    throw Object.assign(
      new Error(
        `Model ${experimentalModelId} requires SCT extraction with genuine token log-probabilities (never switched from ST).`
      ),
      { code: 'SCT_CONFIDENCE_REQUIRED' }
    );
  }

  if (isCalibratedWrapper && !readiness.m7_calibration_readiness.ready) {
    throw Object.assign(
      new Error(
        `Model ${experimentalModelId} calibration blocked: ${readiness.m7_calibration_readiness.blocking_reasons.join(' ')}`
      ),
      { code: 'M7_CALIBRATION_UNAVAILABLE' }
    );
  }

  const rawSelected = selectCompleteRecordsForModel(records, baseModelId, missingPolicy, featureOverride);
  const eligible = cohortWhitelist
    ? rawSelected.eligible.filter((r) => cohortWhitelist.has(r.sample_id))
    : rawSelected.eligible;
  const trainRecords = eligible.filter((r) => r.split_assignment === 'train');
  const valRecords = eligible.filter((r) => r.split_assignment === 'validation');
  const testRecords = eligible.filter((r) => r.split_assignment === 'test');

  if (trainRecords.length === 0) {
    throw Object.assign(new Error(`Zero eligible training records for ${experimentalModelId}.`), {
      code: 'NO_TRAINING_RECORDS',
    });
  }

  const trainPos = trainRecords.filter((r) => r.target_label === 1).length;
  const trainNeg = trainRecords.length - trainPos;
  if (trainPos === 0 || trainNeg === 0) {
    throw Object.assign(
      new Error(
        `Training split for ${experimentalModelId} lacks both classes (pos=${trainPos}, neg=${trainNeg}).`
      ),
      { code: 'SINGLE_CLASS_TRAINING_SPLIT' }
    );
  }

  // Strictly fit preprocessor on TRAIN split ONLY
  const preprocessor = fitPreprocessor(
    trainRecords,
    baseModelId,
    missingPolicy,
    featureOverride,
    resolvedCols.prunedForPreprocessor.length > 0 ? resolvedCols.prunedForPreprocessor : undefined
  );

  const transformSplit = (splitRecs: PersistedFeatureRecord[]) => {
    const validRecs: PersistedFeatureRecord[] = [];
    const X: number[][] = [];
    const y: number[] = [];
    const lengths: number[] = [];
    for (const r of splitRecs) {
      const tx = transformRecordWithPreprocessor(r, baseModelId, preprocessor);
      if (tx.valid && (r.target_label === 0 || r.target_label === 1)) {
        validRecs.push(r);
        X.push(tx.scaled_values);
        y.push(r.target_label);
        lengths.push(getResponseWordCount(r));
      }
    }
    return { validRecs, X, y, lengths };
  };

  const tr = transformSplit(trainRecords);
  const va = transformSplit(valRecords);
  const te = transformSplit(testRecords);

  // Class weights computed strictly from training split class counts
  const classWeights =
    classWeightPolicy === 'balanced'
      ? {
          negative: parseFloat((tr.y.length / (2 * trainNeg)).toFixed(6)),
          positive: parseFloat((tr.y.length / (2 * trainPos)).toFixed(6)),
        }
      : { negative: 1.0, positive: 1.0 };

  const sampleWeights =
    classWeightPolicy === 'balanced'
      ? tr.y.map((label) => (label === 1 ? classWeights.positive : classWeights.negative))
      : undefined;

  // Alpha grid selection strictly on VALIDATION log-loss when feasible
  const valHasBoth =
    va.y.some((v) => v === 1) && va.y.some((v) => v === 0);
  const canTuneOnVal =
    va.X.length > 0 && valHasBoth && readiness.hyperparameter_tuning_feasible;

  const candidateAlphas =
    alphaGrid.length === 1
      ? alphaGrid
      : canTuneOnVal
      ? alphaGrid
      : [1.0];

  const alphaEvaluations: Array<{
    alpha: number;
    validation_log_loss: number | null;
    train_loss: number;
    converged: boolean;
    fit: ReturnType<typeof trainLogisticRegression>;
  }> = [];

  for (const alphaVal of candidateAlphas) {
    const fit = trainLogisticRegression(tr.X, tr.y, {
      alpha: alphaVal,
      maxIterations: 450,
      tolerance: 1e-7,
      sampleWeights,
      classWeightPolicy,
      classWeights,
    });

    let valLogLoss: number | null = null;
    if (va.X.length > 0) {
      const valProbs = va.X.map(
        (row) => predictProbability(row, fit.weights, fit.intercept).probability
      );
      const valRep = evaluateBinaryPredictions({
        splitName: 'validation',
        probabilitySource: 'raw_sigmoid',
        yTrue: va.y,
        probs: valProbs,
        threshold: 0.5,
      });
      valLogLoss = valRep.log_loss;
    }

    alphaEvaluations.push({
      alpha: alphaVal,
      validation_log_loss: valLogLoss,
      train_loss: parseFloat(fit.final_loss.toFixed(6)),
      converged: fit.converged,
      fit,
    });
  }

  let bestEval = alphaEvaluations[0];
  if (canTuneOnVal) {
    for (const ev of alphaEvaluations) {
      if (
        ev.validation_log_loss !== null &&
        (bestEval.validation_log_loss === null ||
          ev.validation_log_loss < bestEval.validation_log_loss)
      ) {
        bestEval = ev;
      }
    }
  }

  const bestFit = bestEval.fit;

  // Calibration (M7 only): strictly leakage-safe grouped OOF inside training set
  let calibrator: PlattCalibratorArtifact;
  if (isCalibratedWrapper) {
    calibrator = fitPlattCalibratorGroupedOOF({
      trainRecords: tr.validRecs,
      baseModelId,
      alpha: bestEval.alpha,
      classWeightPolicy,
      featureColumnsOverride: featureOverride,
      missingPolicy,
    });
    if (calibrator.status !== 'AVAILABLE') {
      throw Object.assign(
        new Error(calibrator.unavailable_reason || 'Platt calibration failed operational checks.'),
        { code: 'M7_CALIBRATION_UNAVAILABLE' }
      );
    }
  } else {
    calibrator = {
      status: 'UNAVAILABLE',
      method: 'platt_scaling',
      unavailable_reason:
        'Un-calibrated base experimental model (raw sigmoid output). Platt calibration applies to M7-ST / M7-SCT.',
      slope_a: null,
      intercept_c: null,
      calibration_strategy: 'none',
      calibration_sample_count: 0,
      calibration_group_count: 0,
      calibration_positive_count: 0,
      calibration_negative_count: 0,
      calibration_fingerprint: null,
      converged: false,
      calibrator_loss: null,
    };
  }

  // Compute validation probabilities & select threshold strictly on validation
  const valPreds = va.X.map((row) =>
    predictProbability(row, bestFit.weights, bestFit.intercept)
  );
  const valRawProbs = valPreds.map((p) => p.probability);
  const valCalProbs =
    calibrator.status === 'AVAILABLE'
      ? valPreds.map((p) => applyPlattCalibration(p.logit, calibrator) ?? p.probability)
      : null;

  const activeValProbs = valCalProbs ?? valRawProbs;
  const thresholdArtifact: ThresholdSelectionArtifact =
    selectDecisionThresholdOnValidation(va.y, activeValProbs, thresholdPolicy);

  const validationMetrics: EvaluationMetricsReport | null =
    va.X.length > 0
      ? evaluateBinaryPredictions({
          splitName: 'validation',
          probabilitySource: 'raw_sigmoid',
          yTrue: va.y,
          probs: valRawProbs,
          threshold: thresholdArtifact.selected_threshold,
        })
      : null;

  const validationCalibratedMetrics: EvaluationMetricsReport | null =
    valCalProbs && va.X.length > 0
      ? evaluateBinaryPredictions({
          splitName: 'validation',
          probabilitySource: 'platt_calibrated',
          yTrue: va.y,
          probs: valCalProbs,
          threshold: thresholdArtifact.selected_threshold,
        })
      : null;

  const baselinesVal = evaluateBaselinesOnSplit({
    splitName: 'validation',
    yTrain: tr.y,
    lengthsTrain: tr.lengths,
    yEval: va.y,
    lengthsEval: va.lengths,
  });

  const marginalSet = new Set(resolvedCols.activeMarginal);
  const coefficientTable: LearnedCoefficientEntry[] = resolvedCols.activeColumns
    .map((fname, idx) => ({
      feature_name: fname,
      group: marginalSet.has(fname) ? ('marginal_B' as const) : ('relational_R' as const),
      weight: parseFloat(bestFit.weights[idx].toFixed(8)),
      abs_weight: parseFloat(Math.abs(bestFit.weights[idx]).toFixed(8)),
      training_mean: parseFloat(preprocessor.means[idx].toFixed(6)),
      training_std: parseFloat(preprocessor.stds[idx].toFixed(6)),
      zero_variance: preprocessor.zero_variance_features.includes(fname),
    }))
    .sort((a, b) => b.abs_weight - a.abs_weight);

  const limitations: string[] = [];
  if (developmentOnly) {
    limitations.push(
      `DEVELOPMENT_ONLY_TEST_LOCKED: Trained for Phase 6.3B methodology comparison (${versionId}) with held-out test partition locked.`
    );
  }
  if (readiness.readiness_level === 'SMOKE_TEST_ONLY') {
    limitations.push(
      'SMOKE_TEST_ONLY: Cohort size or split class balance is below preliminary scientific thresholds; do NOT interpret as generalization evidence.'
    );
  } else if (readiness.readiness_level === 'PRELIMINARY_RESEARCH') {
    limitations.push(
      `PRELIMINARY_RESEARCH: Fitted on ${tr.validRecs.length} train / ${va.validRecs.length} val / ${te.validRecs.length} test eligible samples (< 300 full target cohort).`
    );
  }
  if (job.feature_config_id === 'st') {
    limitations.push(
      'Confidence-Free ST Model: Token log-probabilities unavailable; does not test full three-signal I(H; R | B) > 0 hypothesis.'
    );
  }
  if (manifest?.official_source_info?.prevalence_note) {
    limitations.push(manifest.official_source_info.prevalence_note);
  }
  if (calibrator.status === 'UNAVAILABLE' && !isCalibratedWrapper) {
    limitations.push('Uncalibrated raw logistic regression probabilities.');
  }

  const nowIso = new Date().toISOString();
  const safeSlug = experimentalModelId.toLowerCase().replace(/[^a-z0-9]/g, '_');
  const modelId = `mdl_${safeSlug}_${job.job_id.slice(0, 14)}_${Date.now().toString(36)}`;

  const coreArtifact: Omit<
    TrainedModelArtifact,
    'model_artifact_fingerprint' | 'test_evaluation_separated'
  > = {
    artifact_schema_version: ARTIFACT_SCHEMA_VERSION,
    model_id: modelId,
    experimental_model_id: experimentalModelId,
    config_id: spec.config_id,
    family: spec.family,
    algorithm: isCalibratedWrapper
      ? 'platt_calibrated_l2_logistic_regression'
      : 'l2_logistic_regression',
    registry_version: spec.registry_version,
    feature_schema_version: '1.3.0',
    signal_schema_version: '1.0.0',
    feature_names: [...resolvedCols.activeColumns],
    marginal_feature_names: [...resolvedCols.activeMarginal],
    relational_feature_names: [...resolvedCols.activeRelational],
    embedding_provider: 'gemini',
    embedding_model: job.embedding_model,
    relational_lambda: job.relational_lambda,
    dataset_id: job.dataset_id,
    dataset_name: job.dataset_name,
    dataset_origin_type: manifest?.origin_type || 'imported_benchmark',
    is_demo_synthetic: Boolean(readiness.is_demo_synthetic),
    dataset_fingerprint: readiness.dataset_fingerprint,
    extraction_job_id: job.job_id,
    extraction_job_fingerprint: job.job_signature,
    split_fingerprint: readiness.split_fingerprint,
    training_job_id: trainingJobId,
    training_sample_ids: tr.validRecs.map((r) => r.sample_id).sort(),
    validation_sample_ids: va.validRecs.map((r) => r.sample_id).sort(),
    test_sample_ids: te.validRecs.map((r) => r.sample_id).sort(),
    training_group_count: new Set(tr.validRecs.map((r) => r.group_id)).size,
    validation_group_count: new Set(va.validRecs.map((r) => r.group_id)).size,
    test_group_count: new Set(te.validRecs.map((r) => r.group_id)).size,
    ...(pairedCohortMeta ? { paired_cohort: pairedCohortMeta } : {}),
    ...(versionId !== 'rv1' || developmentOnly || splitTestPartitionLocked
      ? {
          relational_version_id: versionId,
          development_only_test_locked: developmentOnly,
          ...(splitTestPartitionLocked ? { split_test_partition_locked: true } : {}),
          training_reference_norm_artifact_id: trainingRefNormArtifactId,
          pruning_summary: {
            initial_feature_count: resolvedCols.initialCount,
            retained_feature_count: resolvedCols.activeColumns.length,
            removed_columns: resolvedCols.removedColumnsMeta,
          },
        }
      : {}),
    preprocessing: preprocessor,
    coefficients: bestFit.weights.map((w) => parseFloat(w.toFixed(8))),
    intercept: parseFloat(bestFit.intercept.toFixed(8)),
    coefficient_table: coefficientTable,
    training_hyperparameters: {
      selected_alpha: bestEval.alpha,
      alpha_grid_evaluated: alphaEvaluations.map((e) => ({
        alpha: e.alpha,
        validation_log_loss: e.validation_log_loss,
        train_loss: e.train_loss,
        converged: e.converged,
      })),
      selection_criterion: canTuneOnVal ? 'validation_log_loss' : 'fixed_smoke_default',
      regularize_intercept: false,
      class_weight_policy: classWeightPolicy,
      class_weights: classWeights,
      missing_value_policy: missingPolicy,
    },
    optimization: {
      optimizer: 'full_batch_armijo_gd',
      initialization: 'zeros',
      iterations: bestFit.iterations,
      max_iterations: bestFit.config.max_iterations,
      tolerance: bestFit.config.tolerance,
      converged: bestFit.converged,
      initial_loss: parseFloat(bestFit.initial_loss.toFixed(8)),
      final_loss: parseFloat(bestFit.final_loss.toFixed(8)),
      gradient_norm: parseFloat(bestFit.gradient_norm.toFixed(8)),
      loss_history: bestFit.loss_history,
    },
    calibration: calibrator,
    threshold: thresholdArtifact,
    validation_metrics: validationMetrics,
    validation_calibrated_metrics: validationCalibratedMetrics,
    baselines_validation: baselinesVal,
    research_readiness_status: readiness.readiness_level,
    limitations,
    training_timestamp: nowIso,
    llm_generation_calls: 0,
    embedding_api_calls: 0,
  };

  return {
    ...coreArtifact,
    test_evaluation_separated: {
      evaluated: false,
      evaluation_timestamp: null,
      raw_metrics: null,
      calibrated_metrics: null,
      warning: developmentOnly
        ? 'LOCKED FOR DEVELOPMENT-ONLY COMPARISON: Held-out test partition was strictly untouched and locked against evaluation during Phase 6.3B methodology refinement.'
        : 'Held-out test partition was strictly untouched during preprocessing, hyperparameter selection, threshold optimization, and calibration. Run separate test evaluation explicitly.',
    },
    model_artifact_fingerprint: computeModelArtifactFingerprint(coreArtifact),
  };
}

export async function startTrainingJob(params: StartTrainingJobParams): Promise<{
  training_job: TrainingJobRecord;
  reused_existing_job: boolean;
}> {
  const modelsDir = params.modelsDir || DEFAULT_MODELS_DIR;
  const trainingJobsDir = params.trainingJobsDir || DEFAULT_TRAINING_JOBS_DIR;
  const normArtifactsDir = params.normArtifactsDir || DEFAULT_NORM_ARTIFACTS_DIR;

  const versionId: RelationalVersionId = params.relational_version_id || 'rv1';
  if (!isValidRelationalVersionId(versionId)) {
    throw Object.assign(
      new Error(`Invalid relational_version_id "${String(params.relational_version_id)}".`),
      { statusCode: 400, code: 'INVALID_RELATIONAL_VERSION' }
    );
  }
  const developmentOnly = Boolean(params.development_only);

  const { readiness, job, records, manifest, splitPlan } = buildTrainingReadinessForJob(
    params.extraction_job_id,
    {
      featuresDir: params.featuresDir,
      override: params.readinessOverride,
    }
  );

  if (readiness.is_demo_synthetic && !params.allow_smoke_test_training) {
    throw Object.assign(
      new Error(
        `Dataset "${job.dataset_name}" is marked DEMO / SYNTHETIC. Scientific detector training is blocked by default; set allow_smoke_test_training: true only for smoke-test verification.`
      ),
      { statusCode: 400, code: 'DEMO_DATASET_TRAINING_BLOCKED' }
    );
  }

  if (readiness.readiness_level === 'BLOCKED') {
    throw Object.assign(
      new Error(
        `Training is BLOCKED on extraction job "${job.job_id}": ${readiness.blockers.join(' ')}`
      ),
      { statusCode: 400, code: 'TRAINING_BLOCKED' }
    );
  }

  if (developmentOnly) {
    const devReasons: string[] = [];
    if (!readiness.splits.train.has_both_classes) {
      devReasons.push(
        `training split lacks both classes (pos=${readiness.splits.train.positive}, neg=${readiness.splits.train.negative})`
      );
    }
    if (!readiness.splits.validation.has_both_classes) {
      devReasons.push(
        `validation split lacks both classes (pos=${readiness.splits.validation.positive}, neg=${readiness.splits.validation.negative})`
      );
    }
    if (readiness.splits.train.eligible < 6 || readiness.splits.validation.eligible < 2) {
      devReasons.push(
        `insufficient train/val eligible samples (train=${readiness.splits.train.eligible}, val=${readiness.splits.validation.eligible})`
      );
    }
    if (devReasons.length > 0) {
      throw Object.assign(
        new Error(
          `Development-only training is BLOCKED on job "${job.job_id}": ${devReasons.join('; ')}.`
        ),
        { statusCode: 400, code: 'TRAINING_BLOCKED' }
      );
    }
  } else if (readiness.readiness_level === 'SMOKE_TEST_ONLY' && !params.allow_smoke_test_training) {
    throw Object.assign(
      new Error(
        `Extraction job "${job.job_id}" is classified as SMOKE_TEST_ONLY (${readiness.total_eligible_samples} eligible samples across ${readiness.distinct_groups_count} groups). Set allow_smoke_test_training: true for non-scientific smoke verification, or expand cohort to >= 80 samples across >= 15 groups with both classes in train/val/test.`
      ),
      { statusCode: 400, code: 'SMOKE_TEST_ONLY_CONFIRMATION_REQUIRED' }
    );
  }

  const requestedModels: ExperimentalModelId[] =
    params.model_ids && params.model_ids.length > 0
      ? Array.from(new Set(params.model_ids))
      : getModelsForConfig(job.feature_config_id);

  // Validate model IDs upfront
  for (const mid of requestedModels) {
    getModelSpec(mid);
  }

  const alphaGrid =
    params.alpha_grid && params.alpha_grid.length > 0
      ? params.alpha_grid.filter((a) => typeof a === 'number' && Number.isFinite(a) && a >= 0)
      : [...DEFAULT_ALPHA_GRID];
  if (alphaGrid.length === 0) {
    throw Object.assign(new Error('alpha_grid must contain finite non-negative numbers.'), {
      statusCode: 400,
      code: 'INVALID_ALPHA_GRID',
    });
  }

  const classWeightPolicy: ClassWeightPolicy =
    params.class_weight_policy === 'balanced' ? 'balanced' : 'none';
  const thresholdPolicy: ThresholdPolicy = params.threshold_policy || 'val_max_f1';
  const missingPolicy: MissingValuePolicy =
    params.missing_value_policy === 'training_median_imputation'
      ? 'training_median_imputation'
      : 'strict_complete_case';
  const pairedComparisonMode: PairedComparisonMode =
    params.paired_comparison_mode === 'independent' ? 'independent' : 'strict_common_cohort';

  // Fit R-V5 training-reference normalization strictly on train split if requested (0 API calls)
  let trainRefArtifact: TrainingReferenceNormalizationArtifact | null = null;
  if (versionId === 'rv5_train_ref') {
    const rawTrain = records.filter((r) => r.split_assignment === 'train');
    if (rawTrain.length === 0) {
      throw Object.assign(
        new Error('Training split has 0 records; cannot fit R-V5 training-reference normalizer.'),
        { statusCode: 400, code: 'TRAINING_BLOCKED' }
      );
    }
    trainRefArtifact = fitTrainingReferenceNormalizer(
      rawTrain,
      job.feature_config_id,
      'pooled_observations'
    );
    saveTrainingReferenceArtifact(trainRefArtifact, normArtifactsDir);
  }

  const workingRecords =
    versionId === 'rv1'
      ? records
      : records.map((r) =>
          recomputePersistedRecordWithVersion(r, versionId, {
            training_reference: trainRefArtifact,
          })
        );

  const trainWorkingRecords = workingRecords.filter((r) => r.split_assignment === 'train');
  const pruningArtifact =
    versionId === 'rv1'
      ? null
      : fitTrainingFeaturePruningPolicy(trainWorkingRecords, versionId, job.feature_config_id);

  const m4Id: ExperimentalModelId = job.feature_config_id === 'sct' ? 'M4-SCT' : 'M4-ST';
  const m6Id: ExperimentalModelId = job.feature_config_id === 'sct' ? 'M6-SCT' : 'M6-ST';
  const m4Resolved = resolveVersionedModelColumns(m4Id, versionId, pruningArtifact);
  const m6Resolved = resolveVersionedModelColumns(m6Id, versionId, pruningArtifact);

  const pairedPlan = computePairedM4M6Cohort({
    records: workingRecords,
    configId: job.feature_config_id,
    missingPolicy,
    splitFingerprint: readiness.split_fingerprint,
    m4ColumnsOverride: versionId === 'rv1' ? undefined : m4Resolved.activeColumns,
    m6ColumnsOverride: versionId === 'rv1' ? undefined : m6Resolved.activeColumns,
    relationalVersionId: versionId,
  });

  const trainingConfigFingerprint = crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        extraction_job_id: job.job_id,
        extraction_job_fingerprint: job.job_signature,
        split_fingerprint: readiness.split_fingerprint,
        requested_models: [...requestedModels].sort(),
        alpha_grid: alphaGrid,
        class_weight_policy: classWeightPolicy,
        threshold_policy: thresholdPolicy,
        missing_value_policy: missingPolicy,
        paired_comparison_mode: pairedComparisonMode,
        common_cohort_fingerprint:
          pairedComparisonMode === 'strict_common_cohort'
            ? pairedPlan.common_cohort_fingerprint
            : null,
        allow_smoke_test_training: Boolean(params.allow_smoke_test_training),
        ...(versionId !== 'rv1' || developmentOnly
          ? { relational_version_id: versionId, development_only: developmentOnly }
          : {}),
      })
    )
    .digest('hex');

  if (!params.force_retrain) {
    for (const existing of inMemoryTrainingJobs.values()) {
      if (
        existing.training_config_fingerprint === trainingConfigFingerprint &&
        (existing.status === 'QUEUED' ||
          existing.status === 'RUNNING' ||
          existing.status === 'COMPLETED')
      ) {
        return { training_job: existing, reused_existing_job: true };
      }
    }
  }

  const nowIso = new Date().toISOString();
  const trainingJobId = `tr_${job.feature_config_id}_${trainingConfigFingerprint.slice(0, 8)}_${Date.now().toString(36)}`;

  const trainingJob: TrainingJobRecord = {
    training_job_id: trainingJobId,
    training_config_fingerprint: trainingConfigFingerprint,
    extraction_job_id: job.job_id,
    dataset_id: job.dataset_id,
    dataset_name: job.dataset_name,
    feature_config_id: job.feature_config_id,
    embedding_model: job.embedding_model,
    requested_models: requestedModels,
    alpha_grid: alphaGrid,
    class_weight_policy: classWeightPolicy,
    threshold_policy: thresholdPolicy,
    missing_value_policy: missingPolicy,
    paired_comparison_mode: pairedComparisonMode,
    ...(versionId !== 'rv1' || developmentOnly
      ? { relational_version_id: versionId, development_only: developmentOnly }
      : {}),
    allow_smoke_test_training: Boolean(params.allow_smoke_test_training),
    readiness_level: readiness.readiness_level,
    status: 'QUEUED',
    created_at: nowIso,
    started_at: null,
    finished_at: null,
    updated_at: nowIso,
    progress: {
      total_models: requestedModels.length,
      completed_models: 0,
      current_model: null,
      percent: 0,
    },
    trained_model_ids: [],
    blocked_models: [],
    paired_m4_m6_verification: null,
    error: null,
    llm_generation_calls: 0,
    embedding_api_calls: 0,
  };

  inMemoryTrainingJobs.set(trainingJobId, trainingJob);
  writeFileAtomic(
    resolveTrainingJobPath(trainingJobId, trainingJobsDir),
    JSON.stringify(trainingJob, null, 2)
  );

  const runPromise = (async () => {
    // Yield microtask/event loop so HTTP 202 returns immediately
    await new Promise<void>((resolve) => setImmediate(resolve));

    trainingJob.status = 'RUNNING';
    trainingJob.started_at = new Date().toISOString();
    trainingJob.updated_at = trainingJob.started_at;
    writeFileAtomic(
      resolveTrainingJobPath(trainingJobId, trainingJobsDir),
      JSON.stringify(trainingJob, null, 2)
    );

    const trainedArtifacts = new Map<ExperimentalModelId, TrainedModelArtifact>();

    try {
      for (let i = 0; i < requestedModels.length; i++) {
        const mid = requestedModels[i];
        trainingJob.progress.current_model = mid;
        trainingJob.updated_at = new Date().toISOString();
        writeFileAtomic(
          resolveTrainingJobPath(trainingJobId, trainingJobsDir),
          JSON.stringify(trainingJob, null, 2)
        );

        try {
          const applyPairedCohort =
            pairedComparisonMode === 'strict_common_cohort' &&
            isComparativeHypothesisModel(mid);
          const artifact = trainSingleExperimentalModel({
            experimentalModelId: mid,
            trainingJobId,
            job,
            records: workingRecords,
            manifest,
            readiness,
            alphaGrid,
            classWeightPolicy,
            thresholdPolicy,
            missingPolicy,
            cohortWhitelist: applyPairedCohort ? pairedPlan.common_sample_id_set : null,
            pairedCohortMeta: applyPairedCohort
              ? buildPairedCohortArtifactMeta(pairedPlan, true)
              : null,
            versionId,
            developmentOnly,
            trainingRefNormArtifactId: trainRefArtifact?.artifact_id || null,
            pruningArtifact,
            splitTestPartitionLocked: Boolean(splitPlan?.test_partition_locked),
          });
          inMemoryModels.set(artifact.model_id, artifact);
          writeFileAtomic(
            resolveModelPath(artifact.model_id, modelsDir),
            JSON.stringify(artifact, null, 2)
          );
          trainedArtifacts.set(mid, artifact);
          trainingJob.trained_model_ids.push(artifact.model_id);
        } catch (err: any) {
          trainingJob.blocked_models.push({
            model_id: mid,
            reason: err?.message || 'Model training blocked.',
          });
        }

        trainingJob.progress.completed_models = i + 1;
        trainingJob.progress.percent = Math.round(
          ((i + 1) / requestedModels.length) * 100
        );
        trainingJob.updated_at = new Date().toISOString();
        writeFileAtomic(
          resolveTrainingJobPath(trainingJobId, trainingJobsDir),
          JSON.stringify(trainingJob, null, 2)
        );
      }

      // Paired M4 vs M6 verification check (blocks comparative conclusions on failure)
      const m4Art =
        trainedArtifacts.get('M4-ST') || trainedArtifacts.get('M4-SCT') || null;
      const m6Art =
        trainedArtifacts.get('M6-ST') || trainedArtifacts.get('M6-SCT') || null;
      if (m4Art && m6Art) {
        const cmp = verifyPairedModelComparison(m4Art, m6Art);
        trainingJob.paired_m4_m6_verification = {
          verified: cmp.verified,
          m4_model_id: m4Art.model_id,
          m6_model_id: m6Art.model_id,
          identical_train_ids: cmp.checks.identical_train_ids,
          identical_val_ids: cmp.checks.identical_val_ids,
          identical_test_ids: cmp.checks.identical_test_ids,
          shared_sample_count: cmp.verified
            ? m4Art.training_sample_ids.length +
              m4Art.validation_sample_ids.length +
              m4Art.test_sample_ids.length
            : 0,
          common_cohort_fingerprint: cmp.common_cohort_fingerprint,
          identical_config_and_policies:
            cmp.checks.identical_config_and_embedding &&
            cmp.checks.identical_lambda &&
            cmp.checks.identical_policies_and_alpha_grid,
          comparative_conclusions_allowed: cmp.comparative_conclusions_allowed,
          blocking_reasons: cmp.blocking_reasons,
        };
      }

      trainingJob.progress.current_model = null;
      trainingJob.finished_at = new Date().toISOString();
      trainingJob.updated_at = trainingJob.finished_at;

      if (trainingJob.trained_model_ids.length === 0) {
        trainingJob.status = 'FAILED';
        trainingJob.error =
          trainingJob.blocked_models.map((b) => `${b.model_id}: ${b.reason}`).join(' | ') ||
          'No models succeeded.';
      } else {
        trainingJob.status = 'COMPLETED';
      }

      writeFileAtomic(
        resolveTrainingJobPath(trainingJobId, trainingJobsDir),
        JSON.stringify(trainingJob, null, 2)
      );
    } catch (fatalErr: any) {
      trainingJob.status = 'FAILED';
      trainingJob.error = fatalErr?.message || 'Training job failed unexpectedly.';
      trainingJob.finished_at = new Date().toISOString();
      trainingJob.updated_at = trainingJob.finished_at;
      writeFileAtomic(
        resolveTrainingJobPath(trainingJobId, trainingJobsDir),
        JSON.stringify(trainingJob, null, 2)
      );
    } finally {
      activeTrainingPromises.delete(trainingJobId);
    }
  })();

  activeTrainingPromises.set(trainingJobId, runPromise);
  return { training_job: trainingJob, reused_existing_job: false };
}

export async function waitForTrainingJob(
  trainingJobId: string,
  timeoutMs: number = 15000
): Promise<TrainingJobRecord> {
  const p = activeTrainingPromises.get(trainingJobId);
  if (p) {
    await Promise.race([
      p,
      new Promise<void>((resolve) => setTimeout(resolve, timeoutMs)),
    ]);
  }
  const job = inMemoryTrainingJobs.get(trainingJobId);
  if (!job) {
    throw new Error(`Training job "${trainingJobId}" not found.`);
  }
  return job;
}

export function getTrainingJob(trainingJobId: string): TrainingJobRecord | null {
  return inMemoryTrainingJobs.get(trainingJobId) || null;
}

export function listTrainingJobs(): TrainingJobRecord[] {
  return Array.from(inMemoryTrainingJobs.values()).sort((a, b) =>
    b.created_at.localeCompare(a.created_at)
  );
}

export function listTrainedModels(): TrainedModelArtifact[] {
  return Array.from(inMemoryModels.values()).sort((a, b) =>
    b.training_timestamp.localeCompare(a.training_timestamp)
  );
}

export function loadTrainedModelArtifact(
  modelId: string,
  modelsDir: string = DEFAULT_MODELS_DIR
): TrainedModelArtifact | null {
  const cached = inMemoryModels.get(modelId);
  if (cached) {
    if (!verifyModelArtifactIntegrity(cached)) {
      throw new Error(`Model artifact integrity check failed for "${modelId}".`);
    }
    return cached;
  }

  try {
    const filePath = resolveModelPath(modelId, modelsDir);
    if (!fs.existsSync(filePath)) return null;
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8')) as TrainedModelArtifact;
    if (!verifyModelArtifactIntegrity(parsed)) {
      throw new Error(`Disk model artifact fingerprint mismatch for "${modelId}".`);
    }
    inMemoryModels.set(parsed.model_id, parsed);
    return parsed;
  } catch (err) {
    if (err instanceof Error && /integrity|fingerprint/i.test(err.message)) {
      throw err;
    }
    return null;
  }
}

/**
 * Evaluates a trained model artifact ONCE on its recorded held-out test sample IDs
 * without updating coefficients, preprocessor statistics, alpha, threshold, or calibration.
 */
export function evaluateModelOnTestPartition(
  modelId: string,
  options?: {
    featuresDir?: string;
    modelsDir?: string;
    recordsOverride?: PersistedFeatureRecord[];
  }
): TrainedModelArtifact {
  const modelsDir = options?.modelsDir || DEFAULT_MODELS_DIR;
  const artifact = loadTrainedModelArtifact(modelId, modelsDir);
  if (!artifact) {
    const err = new Error(`Trained model "${modelId}" not found.`);
    (err as any).statusCode = 404;
    (err as any).code = 'MODEL_NOT_FOUND';
    throw err;
  }

  const splitPlan = getDataset(artifact.dataset_id)?.splitPlan;
  if (splitPlan?.test_partition_locked || artifact.split_test_partition_locked) {
    throw Object.assign(
      new Error(
        `Held-out test partition is locked for model "${modelId}" (${artifact.relational_version_id || 'locked_evaluation'}). Locked test evaluation cannot be executed until the final locked evaluation phase.`
      ),
      { statusCode: 403, code: 'TEST_PARTITION_LOCKED' }
    );
  }
  if (artifact.development_only_test_locked) {
    throw Object.assign(
      new Error(
        `Held-out test partition is locked for model "${modelId}" (${artifact.relational_version_id || 'development_only'}). Locked test evaluation cannot be executed during development-only evaluation.`
      ),
      { statusCode: 403, code: 'TEST_PARTITION_LOCKED_DEVELOPMENT_ONLY' }
    );
  }

  const allRecords =
    options?.recordsOverride ||
    loadJobFeatureRecords(
      artifact.extraction_job_id,
      options?.featuresDir || DEFAULT_FEATURES_DIR
    );
  const testIdSet = new Set(artifact.test_sample_ids);
  const testRecords = allRecords.filter((r) => testIdSet.has(r.sample_id));

  if (testRecords.length === 0) {
    throw Object.assign(
      new Error(`No test records found for model "${modelId}" (expected ${artifact.test_sample_ids.length}).`),
      { statusCode: 400, code: 'NO_TEST_RECORDS' }
    );
  }

  const baseModelId = getModelSpec(artifact.experimental_model_id).wraps_base_model || artifact.experimental_model_id;
  const yTest: number[] = [];
  const rawProbs: number[] = [];
  const calProbs: number[] = [];

  for (const r of testRecords) {
    if (r.split_assignment !== 'test') {
      throw new Error(`LEAKAGE_VIOLATION: Record "${r.sample_id}" has split "${r.split_assignment}", expected "test".`);
    }
    const tx = transformRecordWithPreprocessor(r, baseModelId, artifact.preprocessing);
    if (!tx.valid || (r.target_label !== 0 && r.target_label !== 1)) continue;
    const pred = predictProbability(tx.scaled_values, artifact.coefficients, artifact.intercept);
    yTest.push(r.target_label);
    rawProbs.push(pred.probability);
    if (artifact.calibration.status === 'AVAILABLE') {
      calProbs.push(applyPlattCalibration(pred.logit, artifact.calibration) ?? pred.probability);
    }
  }

  const rawMetrics = evaluateBinaryPredictions({
    splitName: 'test',
    probabilitySource: 'raw_sigmoid',
    yTrue: yTest,
    probs: rawProbs,
    threshold: artifact.threshold.selected_threshold,
  });

  const calibratedMetrics =
    artifact.calibration.status === 'AVAILABLE' && calProbs.length === yTest.length
      ? evaluateBinaryPredictions({
          splitName: 'test',
          probabilitySource: 'platt_calibrated',
          yTrue: yTest,
          probs: calProbs,
          threshold: artifact.threshold.selected_threshold,
        })
      : null;

  const updated: TrainedModelArtifact = {
    ...artifact,
    test_evaluation_separated: {
      evaluated: true,
      evaluation_timestamp: new Date().toISOString(),
      raw_metrics: rawMetrics,
      calibrated_metrics: calibratedMetrics,
      warning:
        'Evaluated post-hoc strictly once parameters, scaling, alpha, calibration, and threshold were frozen.',
    },
  };

  inMemoryModels.set(updated.model_id, updated);
  writeFileAtomic(resolveModelPath(updated.model_id, modelsDir), JSON.stringify(updated, null, 2));
  return updated;
}

export function recoverTrainingStateFromDisk(
  modelsDir: string = DEFAULT_MODELS_DIR,
  trainingJobsDir: string = DEFAULT_TRAINING_JOBS_DIR
): { models_loaded: number; jobs_loaded: number } {
  let modelsLoaded = 0;
  let jobsLoaded = 0;

  const resolvedModels = path.resolve(modelsDir);
  if (fs.existsSync(resolvedModels)) {
    for (const file of fs.readdirSync(resolvedModels)) {
      if (!file.endsWith('.json') || file.includes('.tmp.')) continue;
      const full = path.resolve(resolvedModels, file);
      if (!full.startsWith(resolvedModels + path.sep)) continue;
      try {
        const parsed = JSON.parse(fs.readFileSync(full, 'utf8')) as TrainedModelArtifact;
        if (parsed?.model_id && verifyModelArtifactIntegrity(parsed)) {
          inMemoryModels.set(parsed.model_id, parsed);
          modelsLoaded++;
        }
      } catch {
        // skip corrupted artifact
      }
    }
  }

  const resolvedJobs = path.resolve(trainingJobsDir);
  if (fs.existsSync(resolvedJobs)) {
    for (const file of fs.readdirSync(resolvedJobs)) {
      if (!file.endsWith('.json') || file.includes('.tmp.')) continue;
      const full = path.resolve(resolvedJobs, file);
      if (!full.startsWith(resolvedJobs + path.sep)) continue;
      try {
        const parsed = JSON.parse(fs.readFileSync(full, 'utf8')) as TrainingJobRecord;
        if (parsed?.training_job_id) {
          if (parsed.status === 'RUNNING' || parsed.status === 'QUEUED') {
            parsed.status = 'FAILED';
            parsed.error = 'Server restarted while training job was active.';
          }
          inMemoryTrainingJobs.set(parsed.training_job_id, parsed);
          jobsLoaded++;
        }
      } catch {
        // skip corrupted job file
      }
    }
  }

  return { models_loaded: modelsLoaded, jobs_loaded: jobsLoaded };
}

export function resetTrainingStateForTests(): void {
  inMemoryModels.clear();
  inMemoryTrainingJobs.clear();
  activeTrainingPromises.clear();
}

recoverTrainingStateFromDisk();
