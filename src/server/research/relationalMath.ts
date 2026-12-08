/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3B Versioned Relational Mathematics Engine & Unified Feature Registry
 *
 * Preserves R-V1 verbatim for complete historical reproducibility while introducing:
 * - R-V2 (Candidate B): Soft bounded magnitude mismatch d2 = |a-b| / (1 + |a-b|) + D1
 * - R-V3 (Candidate C & D): Weighted directional conflict D2 = max(0,-dU_S*dU_T)/(1+max(0,-dU_S*dU_T))
 * - R-V4: Lagged cross-signal Pearson associations (lag 0, +1, -1) with n>=5 & non-zero variance guards
 * - R-V5: Leakage-free Training-Reference Median/MAD normalization fitted strictly on split="train"
 * - Training-Only Redundancy & Zero-Variance Pruning (removes R_directional_conflict_rate duplicate on ST binary conflict)
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  DEFAULT_RELATIONAL_LAMBDA,
  EPSILON,
  extractSampleFeatures,
  FeatureConfigurationId,
  FeatureExtractionOutput,
  mad,
  MarginalFeaturesB,
  median,
  NormalizationResult,
  NormalizationStatusReport,
  quantile,
  RelationalFeaturesR,
  relativeDistance,
  robustNormalizeDetailed,
  UnitRelationalDynamics,
} from '../features.ts';
import type { UnitSignals } from '../types.ts';
import { sanitizePathSegment } from './embeddingCache.ts';
import {
  PersistedFeatureRecord,
  SCT_B_COLUMNS,
  SCT_R_COLUMNS,
  ST_B_COLUMNS,
  ST_R_COLUMNS,
} from './featureStore.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DEFAULT_NORM_ARTIFACTS_DIR = path.resolve(
  __dirname,
  '../../../data/research/norm_artifacts'
);

export type RelationalVersionId =
  | 'rv1'
  | 'rv2_cand_b'
  | 'rv3_cand_c'
  | 'rv3_cand_d'
  | 'rv4_assoc'
  | 'rv5_train_ref';

export type MismatchFormulaId = 'd1_relative' | 'd2_soft_bounded';
export type ConflictFormulaId = 'd1_binary' | 'd2_weighted_product';
export type NormalizationScopeId = 'within_response_mad' | 'training_reference_mad';
export type TrainingPoolingPolicy = 'pooled_observations';

export interface RelationalVersionSpec {
  version_id: RelationalVersionId;
  short_code: string;
  label: string;
  description: string;
  mismatch_formula: MismatchFormulaId;
  mismatch_equation: string;
  conflict_formula: ConflictFormulaId;
  conflict_equation: string;
  composite_equation: string;
  normalization_scope: NormalizationScopeId;
  includes_association_features: boolean;
  prune_binary_conflict_duplicate_st: boolean;
  default_lambda: number;
  is_baseline: boolean;
}

export const RELATIONAL_VERSION_REGISTRY: Record<RelationalVersionId, RelationalVersionSpec> = {
  rv1: {
    version_id: 'rv1',
    short_code: 'R-V1 (Cand A)',
    label: 'R-V1 Original Phase 6.1–6.3A Baseline',
    description:
      'Within-response Median/MAD normalization, relative distance d1, binary directional conflict D1, composite R1 = d1 + λ·D1. Retains legacy schema verbatim.',
    mismatch_formula: 'd1_relative',
    mismatch_equation: 'd1(a,b) = |a - b| / (|a| + |b| + ε) in [0, 1]',
    conflict_formula: 'd1_binary',
    conflict_equation: 'D1_t = I(ΔU_S · ΔU_T < 0) in {0, 1}',
    composite_equation: 'R1_t = d1_t + λ · D1_t (λ = 1.0)',
    normalization_scope: 'within_response_mad',
    includes_association_features: false,
    prune_binary_conflict_duplicate_st: false,
    default_lambda: DEFAULT_RELATIONAL_LAMBDA,
    is_baseline: true,
  },
  rv2_cand_b: {
    version_id: 'rv2_cand_b',
    short_code: 'R-V2 (Cand B)',
    label: 'R-V2 Soft Magnitude Mismatch + Binary Conflict',
    description:
      'Replaces scale-canceling ratio d1 with bounded soft mismatch d2 = |a-b|/(1+|a-b|) while preserving D1; prunes ST exact duplicate R_directional_conflict_rate.',
    mismatch_formula: 'd2_soft_bounded',
    mismatch_equation: 'd2(a,b) = |a - b| / (1 + |a - b|) in [0, 1)',
    conflict_formula: 'd1_binary',
    conflict_equation: 'D1_t = I(ΔU_S · ΔU_T < 0) in {0, 1}',
    composite_equation: 'R2_t = d2_t + λ · D1_t (λ = 1.0)',
    normalization_scope: 'within_response_mad',
    includes_association_features: false,
    prune_binary_conflict_duplicate_st: true,
    default_lambda: DEFAULT_RELATIONAL_LAMBDA,
    is_baseline: false,
  },
  rv3_cand_c: {
    version_id: 'rv3_cand_c',
    short_code: 'R-V3 (Cand C)',
    label: 'R-V3 Original Mismatch + Weighted Directional Conflict',
    description:
      'Combines legacy d1 mismatch with continuous magnitude-weighted directional conflict D2 = q_t / (1 + q_t) where q_t = max(0, -ΔU_S·ΔU_T).',
    mismatch_formula: 'd1_relative',
    mismatch_equation: 'd1(a,b) = |a - b| / (|a| + |b| + ε) in [0, 1]',
    conflict_formula: 'd2_weighted_product',
    conflict_equation: 'D2_t = q_t / (1 + q_t), q_t = max(0, -ΔU_S · ΔU_T) in [0, 1)',
    composite_equation: 'R_t = d1_t + λ · D2_t (λ = 1.0)',
    normalization_scope: 'within_response_mad',
    includes_association_features: false,
    prune_binary_conflict_duplicate_st: false,
    default_lambda: DEFAULT_RELATIONAL_LAMBDA,
    is_baseline: false,
  },
  rv3_cand_d: {
    version_id: 'rv3_cand_d',
    short_code: 'R-V3 (Cand D)',
    label: 'R-V3 Soft Mismatch d2 + Weighted Directional Conflict D2',
    description:
      'Combines soft bounded mismatch d2 and magnitude-weighted directional conflict D2 into smooth R2_t = d2_t + λ·D2_t.',
    mismatch_formula: 'd2_soft_bounded',
    mismatch_equation: 'd2(a,b) = |a - b| / (1 + |a - b|) in [0, 1)',
    conflict_formula: 'd2_weighted_product',
    conflict_equation: 'D2_t = q_t / (1 + q_t), q_t = max(0, -ΔU_S · ΔU_T) in [0, 1)',
    composite_equation: 'R2_t = d2_t + λ · D2_t (λ = 1.0)',
    normalization_scope: 'within_response_mad',
    includes_association_features: false,
    prune_binary_conflict_duplicate_st: false,
    default_lambda: DEFAULT_RELATIONAL_LAMBDA,
    is_baseline: false,
  },
  rv4_assoc: {
    version_id: 'rv4_assoc',
    short_code: 'R-V4 (+Corr)',
    label: 'R-V4 Candidate D + Cross-Signal Lagged Correlations (0, +1, -1)',
    description:
      'Extends Candidate D with within-response Pearson correlations corr(U_S, U_T) at lags 0, +1, -1 (requires >= 5 overlapping finite pairs and non-zero variance).',
    mismatch_formula: 'd2_soft_bounded',
    mismatch_equation: 'd2(a,b) = |a - b| / (1 + |a - b|) in [0, 1)',
    conflict_formula: 'd2_weighted_product',
    conflict_equation: 'D2_t = q_t / (1 + q_t), q_t = max(0, -ΔU_S · ΔU_T) in [0, 1)',
    composite_equation: 'R2_t = d2_t + λ · D2_t + lagged associations',
    normalization_scope: 'within_response_mad',
    includes_association_features: true,
    prune_binary_conflict_duplicate_st: false,
    default_lambda: DEFAULT_RELATIONAL_LAMBDA,
    is_baseline: false,
  },
  rv5_train_ref: {
    version_id: 'rv5_train_ref',
    short_code: 'R-V5 (TrainRef)',
    label: 'R-V5 Training-Reference Median/MAD Normalization + Cand D + Corr',
    description:
      'Normalizes unit trajectories against training-split pooled Median/MAD parameters (eliminating 2-point short-response ±0.6745 collapse) without any validation/test or label leakage.',
    mismatch_formula: 'd2_soft_bounded',
    mismatch_equation: 'd2(a,b) = |a - b| / (1 + |a - b|) in [0, 1)',
    conflict_formula: 'd2_weighted_product',
    conflict_equation: 'D2_t = q_t / (1 + q_t), q_t = max(0, -ΔU_S · ΔU_T) in [0, 1)',
    composite_equation: 'R2_t = d2_t + λ · D2_t (training-reference U_S, U_T)',
    normalization_scope: 'training_reference_mad',
    includes_association_features: true,
    prune_binary_conflict_duplicate_st: false,
    default_lambda: DEFAULT_RELATIONAL_LAMBDA,
    is_baseline: false,
  },
};

export function isValidRelationalVersionId(raw: unknown): raw is RelationalVersionId {
  return typeof raw === 'string' && raw in RELATIONAL_VERSION_REGISTRY;
}

export function getRelationalVersionSpec(versionId: RelationalVersionId): RelationalVersionSpec {
  const spec = RELATIONAL_VERSION_REGISTRY[versionId];
  if (!spec) {
    throw new Error(`Unknown relational version ID "${String(versionId)}".`);
  }
  return spec;
}

// ==========================================
// Bounded Relational Math Building Blocks
// ==========================================

/** Soft bounded magnitude mismatch: d2(a, b) = |a - b| / (1 + |a - b|) in [0, 1). */
export function softBoundedDistance(a: number, b: number): number {
  const diff = Math.abs(a - b);
  return diff / (1.0 + diff);
}

/** Weighted directional conflict: q = max(0, -dU_a * dU_b), D2 = q / (1 + q) in [0, 1). */
export function weightedDirectionalConflict(deltaA: number, deltaB: number): number {
  const prod = deltaA * deltaB;
  if (prod >= 0) return 0.0;
  const q = -prod;
  return q / (1.0 + q);
}

export const MIN_ASSOCIATION_PAIRS = 5;
export const MIN_ASSOCIATION_VARIANCE = 1e-12;

export interface LagCorrelationResult {
  r: number | null;
  pair_count: number;
  status: 'VALID' | 'INSUFFICIENT_PAIRS' | 'DEGENERATE_ZERO_VARIANCE';
  reason: string;
}

export function computeStrictLaggedPearson(
  seriesX: (number | null | undefined)[],
  seriesY: (number | null | undefined)[],
  lagYRelativeToX: 0 | 1 | -1
): LagCorrelationResult {
  const xs: number[] = [];
  const ys: number[] = [];

  for (let t = 0; t < seriesX.length; t++) {
    const j = t + lagYRelativeToX;
    if (j < 0 || j >= seriesY.length) continue;
    const x = seriesX[t];
    const y = seriesY[j];
    if (typeof x === 'number' && Number.isFinite(x) && typeof y === 'number' && Number.isFinite(y)) {
      xs.push(x);
      ys.push(y);
    }
  }

  const n = xs.length;
  if (n < MIN_ASSOCIATION_PAIRS) {
    return {
      r: null,
      pair_count: n,
      status: 'INSUFFICIENT_PAIRS',
      reason: `Only ${n} valid overlapping pair(s) (minimum ${MIN_ASSOCIATION_PAIRS} required for lag ${lagYRelativeToX}).`,
    };
  }

  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let ssX = 0;
  let ssY = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    ssX += dx * dx;
    ssY += dy * dy;
  }

  const varX = ssX / n;
  const varY = ssY / n;
  if (varX <= MIN_ASSOCIATION_VARIANCE || varY <= MIN_ASSOCIATION_VARIANCE) {
    return {
      r: null,
      pair_count: n,
      status: 'DEGENERATE_ZERO_VARIANCE',
      reason: `Zero or near-zero variance across ${n} pairs at lag ${lagYRelativeToX} (varX=${varX.toExponential(2)}, varY=${varY.toExponential(2)}).`,
    };
  }

  const denom = Math.sqrt(ssX * ssY);
  if (denom <= 1e-12) {
    return {
      r: null,
      pair_count: n,
      status: 'DEGENERATE_ZERO_VARIANCE',
      reason: 'Degenerate correlation denominator.',
    };
  }

  const r = Math.max(-1, Math.min(1, num / denom));
  return {
    r: parseFloat(r.toFixed(6)),
    pair_count: n,
    status: 'VALID',
    reason: `Valid Pearson correlation across ${n} finite overlapping pairs.`,
  };
}

// ==========================================
// R-V5 Training-Reference Normalization Artifact
// ==========================================

export interface TrainingReferenceSignalParams {
  signal_name: 'semantic' | 'structural' | 'confidence';
  status: 'VALID' | 'MISSING_SOURCE' | 'DEGENERATE_SCALE_ZERO_MAD' | 'INSUFFICIENT_OBSERVATIONS';
  status_reason: string;
  median: number | null;
  mad: number | null;
  scale: number | null; // 1.4826 * mad
  observation_count: number;
  contributing_sample_count: number;
}

export interface TrainingReferenceNormalizationArtifact {
  schema_version: 'phase6.3b-train-ref-norm-v1';
  artifact_id: string;
  config_id: FeatureConfigurationId;
  pooling_policy: TrainingPoolingPolicy;
  fitted_on_split: 'train';
  training_sample_count: number;
  training_group_count: number;
  training_sample_ids: string[];
  training_group_ids: string[];
  signals: {
    semantic: TrainingReferenceSignalParams;
    structural: TrainingReferenceSignalParams;
    confidence: TrainingReferenceSignalParams;
  };
  fitted_fingerprint: string;
  fitted_at: string;
}

function fitSignalRefParams(
  signalName: 'semantic' | 'structural' | 'confidence',
  pooledValues: number[],
  contributingSamples: number
): TrainingReferenceSignalParams {
  if (pooledValues.length === 0) {
    return {
      signal_name: signalName,
      status: 'MISSING_SOURCE',
      status_reason: `Zero valid ${signalName} observations across training records.`,
      median: null,
      mad: null,
      scale: null,
      observation_count: 0,
      contributing_sample_count: 0,
    };
  }
  if (pooledValues.length < 2) {
    return {
      signal_name: signalName,
      status: 'INSUFFICIENT_OBSERVATIONS',
      status_reason: `Only ${pooledValues.length} training observation(s) available for ${signalName}.`,
      median: pooledValues[0],
      mad: 0,
      scale: 0,
      observation_count: pooledValues.length,
      contributing_sample_count: contributingSamples,
    };
  }

  const med = median(pooledValues);
  const m = mad(pooledValues);
  if (m <= EPSILON) {
    return {
      signal_name: signalName,
      status: 'DEGENERATE_SCALE_ZERO_MAD',
      status_reason: `Training-reference MAD for ${signalName} is zero/degenerate (${m.toExponential(2)}).`,
      median: parseFloat(med.toFixed(6)),
      mad: parseFloat(m.toFixed(6)),
      scale: 0,
      observation_count: pooledValues.length,
      contributing_sample_count: contributingSamples,
    };
  }

  const scale = 1.4826 * m;
  return {
    signal_name: signalName,
    status: 'VALID',
    status_reason: `Fitted strictly on ${pooledValues.length} pooled training observations from ${contributingSamples} training sample(s).`,
    median: parseFloat(med.toFixed(6)),
    mad: parseFloat(m.toFixed(6)),
    scale: parseFloat(scale.toFixed(6)),
    observation_count: pooledValues.length,
    contributing_sample_count: contributingSamples,
  };
}

/**
 * Fits training-reference Median & MAD normalization parameters STRICTLY on records
 * where split_assignment === 'train'. Never reads target_label, validation, or test data.
 */
export function fitTrainingReferenceNormalizer(
  trainRecords: Pick<PersistedFeatureRecord, 'sample_id' | 'group_id' | 'split_assignment' | 'units'>[],
  configId: FeatureConfigurationId,
  poolingPolicy: TrainingPoolingPolicy = 'pooled_observations'
): TrainingReferenceNormalizationArtifact {
  if (trainRecords.length === 0) {
    throw new Error('Cannot fit training-reference normalizer on 0 training records.');
  }

  const nonTrain = trainRecords.find((r) => r.split_assignment !== 'train');
  if (nonTrain) {
    throw new Error(
      `LEAKAGE_VIOLATION: Training-reference normalizer received non-train sample "${nonTrain.sample_id}" (split="${nonTrain.split_assignment}").`
    );
  }

  const semVals: number[] = [];
  const structVals: number[] = [];
  const confVals: number[] = [];
  let semSamples = 0;
  let structSamples = 0;
  let confSamples = 0;

  for (const rec of trainRecords) {
    let hasSem = false;
    let hasStruct = false;
    let hasConf = false;

    for (let t = 0; t < rec.units.length; t++) {
      const u = rec.units[t];
      // Strictly preserve boundary t=0 S_0 = null (even if an unexpected non-null were passed, only t >= 1 represents displacement)
      if (t >= 1 && u.semantic && typeof u.semantic.displacement === 'number' && Number.isFinite(u.semantic.displacement)) {
        semVals.push(u.semantic.displacement);
        hasSem = true;
      }
      if (
        u.structural &&
        typeof u.structural.raw_metric_composite === 'number' &&
        Number.isFinite(u.structural.raw_metric_composite)
      ) {
        structVals.push(u.structural.raw_metric_composite);
        hasStruct = true;
      }
      if (
        configId === 'sct' &&
        u.confidence?.confidence_available &&
        typeof u.confidence.confidence_score === 'number' &&
        Number.isFinite(u.confidence.confidence_score)
      ) {
        confVals.push(u.confidence.confidence_score);
        hasConf = true;
      }
    }

    if (hasSem) semSamples++;
    if (hasStruct) structSamples++;
    if (hasConf) confSamples++;
  }

  const trainIds = trainRecords.map((r) => r.sample_id).sort();
  const groupIds = Array.from(new Set(trainRecords.map((r) => r.group_id))).sort();

  const signals = {
    semantic: fitSignalRefParams('semantic', semVals, semSamples),
    structural: fitSignalRefParams('structural', structVals, structSamples),
    confidence: fitSignalRefParams('confidence', confVals, confSamples),
  };

  const fingerprint = crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        schema_version: 'phase6.3b-train-ref-norm-v1',
        config_id: configId,
        pooling_policy: poolingPolicy,
        training_sample_ids: trainIds,
        signals: {
          semantic: { median: signals.semantic.median, scale: signals.semantic.scale },
          structural: { median: signals.structural.median, scale: signals.structural.scale },
          confidence: { median: signals.confidence.median, scale: signals.confidence.scale },
        },
      })
    )
    .digest('hex');

  return {
    schema_version: 'phase6.3b-train-ref-norm-v1',
    artifact_id: `norm_rv5_${configId}_${fingerprint.slice(0, 10)}`,
    config_id: configId,
    pooling_policy: poolingPolicy,
    fitted_on_split: 'train',
    training_sample_count: trainIds.length,
    training_group_count: groupIds.length,
    training_sample_ids: trainIds,
    training_group_ids: groupIds,
    signals,
    fitted_fingerprint: fingerprint,
    fitted_at: new Date().toISOString(),
  };
}

export function saveTrainingReferenceArtifact(
  artifact: TrainingReferenceNormalizationArtifact,
  baseDir: string = DEFAULT_NORM_ARTIFACTS_DIR
): string {
  const resolvedBase = path.resolve(baseDir);
  const target = path.resolve(resolvedBase, `${sanitizePathSegment(artifact.artifact_id)}.json`);
  if (!target.startsWith(resolvedBase + path.sep)) {
    throw new Error('Path traversal rejected in norm artifact write.');
  }
  fs.mkdirSync(resolvedBase, { recursive: true });
  const tmp = `${target}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmp, JSON.stringify(artifact, null, 2), 'utf8');
  fs.renameSync(tmp, target);
  return target;
}

export function loadTrainingReferenceArtifact(
  artifactId: string,
  baseDir: string = DEFAULT_NORM_ARTIFACTS_DIR
): TrainingReferenceNormalizationArtifact | null {
  try {
    const resolvedBase = path.resolve(baseDir);
    const target = path.resolve(resolvedBase, `${sanitizePathSegment(artifactId)}.json`);
    if (!target.startsWith(resolvedBase + path.sep) || !fs.existsSync(target)) return null;
    return JSON.parse(fs.readFileSync(target, 'utf8')) as TrainingReferenceNormalizationArtifact;
  } catch {
    return null;
  }
}

function applyRefNormalizationToSeries(
  rawValues: (number | null)[],
  refParams: TrainingReferenceSignalParams
): NormalizationResult {
  const validCount = rawValues.filter((v): v is number => typeof v === 'number' && Number.isFinite(v)).length;
  if (validCount === 0) {
    return {
      values: rawValues.map(() => null),
      status: 'MISSING_SOURCE',
      status_reason: `No finite ${refParams.signal_name} observations in response.`,
      valid_count: 0,
      median: refParams.median,
      mad: refParams.mad,
    };
  }
  if (refParams.status !== 'VALID' || refParams.median === null || refParams.scale === null || refParams.scale <= EPSILON) {
    return {
      values: rawValues.map(() => null),
      status: refParams.status === 'MISSING_SOURCE' ? 'MISSING_SOURCE' : 'DEGENERATE_SCALE_ZERO_MAD',
      status_reason: refParams.status_reason,
      valid_count: validCount,
      median: refParams.median,
      mad: refParams.mad,
    };
  }

  const denom = refParams.scale + EPSILON;
  return {
    values: rawValues.map((x) => (x === null ? null : (x - refParams.median!) / denom)),
    status: 'VALID',
    status_reason: `Training-reference normalized (med=${refParams.median}, 1.4826*MAD=${refParams.scale}).`,
    valid_count: validCount,
    median: refParams.median,
    mad: refParams.mad,
  };
}

// ==========================================
// Unified Versioned Predictor Schemas & Pruning
// ==========================================

export const RV4_ASSOCIATION_COLUMNS = [
  'R_corr_lag0',
  'R_corr_lag_plus1',
  'R_corr_lag_minus1',
] as const;

export interface VersionedPredictorColumns {
  version_id: RelationalVersionId;
  config_id: FeatureConfigurationId;
  b_columns: string[];
  r_columns: string[];
  removed_static_columns: Array<{ column: string; reason: string }>;
  all_predictors: string[];
}

export function getVersionedPredictorColumns(
  configId: FeatureConfigurationId,
  versionId: RelationalVersionId
): VersionedPredictorColumns {
  const spec = getRelationalVersionSpec(versionId);
  const bCols = configId === 'sct' ? [...SCT_B_COLUMNS] : [...ST_B_COLUMNS];
  const baseRCols: string[] = configId === 'sct' ? [...SCT_R_COLUMNS] : [...ST_R_COLUMNS];
  const removed: Array<{ column: string; reason: string }> = [];

  let rCols = [...baseRCols];
  // Remove mathematical exact duplicate on ST binary directional conflict
  if (spec.prune_binary_conflict_duplicate_st && configId === 'st') {
    rCols = rCols.filter((c) => c !== 'R_directional_conflict_rate');
    removed.push({
      column: 'R_directional_conflict_rate',
      reason:
        'Proven exact mathematical duplicate of R_directional_conflict_mean under binary {0,1} ST directional conflict.',
    });
  }

  if (spec.includes_association_features) {
    for (const c of RV4_ASSOCIATION_COLUMNS) {
      rCols.push(c);
    }
  }

  return {
    version_id: versionId,
    config_id: configId,
    b_columns: bCols,
    r_columns: rCols,
    removed_static_columns: removed,
    all_predictors: [...bCols, ...rCols],
  };
}

export interface FeaturePruningArtifact {
  schema_version: 'phase6.3b-pruning-v1';
  version_id: RelationalVersionId;
  config_id: FeatureConfigurationId;
  fitted_on_split: 'train';
  fitted_on_sample_count: number;
  initial_columns: string[];
  retained_columns: string[];
  removed_columns: Array<{
    column: string;
    category: 'static_mathematical_duplicate' | 'training_zero_variance' | 'training_empirical_duplicate';
    reason: string;
    reference_column?: string;
    abs_pearson_r?: number;
  }>;
  schema_fingerprint: string;
}

/**
 * Inspects ONLY training split records to detect zero-variance or exact duplicate columns
 * (|r| >= 0.999999 on training records). Never inspects validation or test splits.
 */
export function fitTrainingFeaturePruningPolicy(
  trainRecords: Array<Pick<PersistedFeatureRecord, 'sample_id' | 'split_assignment' | 'predictors_B' | 'predictors_R'>>,
  versionId: RelationalVersionId,
  configId: FeatureConfigurationId
): FeaturePruningArtifact {
  const nonTrain = trainRecords.find((r) => r.split_assignment !== 'train');
  if (nonTrain) {
    throw new Error(
      `LEAKAGE_VIOLATION: Feature pruning attempted on non-train record "${nonTrain.sample_id}" (split="${nonTrain.split_assignment}").`
    );
  }

  const schema = getVersionedPredictorColumns(configId, versionId);
  const removedColumns: FeaturePruningArtifact['removed_columns'] = schema.removed_static_columns.map(
    (s) => ({
      column: s.column,
      category: 'static_mathematical_duplicate',
      reason: s.reason,
      reference_column: 'R_directional_conflict_mean',
    })
  );

  // R-V1 preserves legacy columns verbatim without dynamic dropping unless caller explicitly requests pruning elsewhere
  const candidates = [...schema.all_predictors];
  if (versionId === 'rv1' || trainRecords.length < 2) {
    const fp = crypto
      .createHash('sha256')
      .update(JSON.stringify({ versionId, configId, retained: candidates }))
      .digest('hex');
    return {
      schema_version: 'phase6.3b-pruning-v1',
      version_id: versionId,
      config_id: configId,
      fitted_on_split: 'train',
      fitted_on_sample_count: trainRecords.length,
      initial_columns: candidates,
      retained_columns: candidates,
      removed_columns: removedColumns,
      schema_fingerprint: fp,
    };
  }

  const colVals = new Map<string, number[]>();
  const retained: string[] = [];

  for (const col of candidates) {
    const vals: number[] = [];
    for (const r of trainRecords) {
      const v = col.startsWith('B_') ? r.predictors_B[col] : r.predictors_R[col];
      if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
    }

    if (vals.length < 2) {
      retained.push(col);
      colVals.set(col, vals);
      continue;
    }

    const m = vals.reduce((a, b) => a + b, 0) / vals.length;
    const varVal = vals.reduce((acc, x) => acc + (x - m) * (x - m), 0) / vals.length;
    if (varVal <= 1e-12) {
      removedColumns.push({
        column: col,
        category: 'training_zero_variance',
        reason: `Zero variance on training split (var=${varVal.toExponential(2)}, n=${vals.length}).`,
      });
      continue;
    }

    // Check exact collinearity duplicate (|r| >= 0.999999) against previously retained training columns
    let dupRef: { col: string; absR: number } | null = null;
    for (const prevCol of retained) {
      const prevVals = trainRecords.map((r) =>
        prevCol.startsWith('B_') ? r.predictors_B[prevCol] : r.predictors_R[prevCol]
      );
      const currVals = trainRecords.map((r) =>
        col.startsWith('B_') ? r.predictors_B[col] : r.predictors_R[col]
      );
      const pairsX: number[] = [];
      const pairsY: number[] = [];
      for (let i = 0; i < trainRecords.length; i++) {
        const px = prevVals[i];
        const cx = currVals[i];
        if (
          typeof px === 'number' &&
          Number.isFinite(px) &&
          typeof cx === 'number' &&
          Number.isFinite(cx)
        ) {
          pairsX.push(px);
          pairsY.push(cx);
        }
      }
      if (pairsX.length >= 3) {
        const mx = pairsX.reduce((a, b) => a + b, 0) / pairsX.length;
        const my = pairsY.reduce((a, b) => a + b, 0) / pairsY.length;
        let num = 0;
        let sx = 0;
        let sy = 0;
        for (let i = 0; i < pairsX.length; i++) {
          const dx = pairsX[i] - mx;
          const dy = pairsY[i] - my;
          num += dx * dy;
          sx += dx * dx;
          sy += dy * dy;
        }
        const den = Math.sqrt(sx * sy);
        if (den > 1e-12) {
          const absR = Math.abs(num / den);
          if (absR >= 0.999999) {
            dupRef = { col: prevCol, absR };
            break;
          }
        }
      }
    }

    if (dupRef) {
      removedColumns.push({
        column: col,
        category: 'training_empirical_duplicate',
        reason: `Exact training linear duplicate of "${dupRef.col}" (|r|=${dupRef.absR.toFixed(6)}).`,
        reference_column: dupRef.col,
        abs_pearson_r: parseFloat(dupRef.absR.toFixed(6)),
      });
      continue;
    }

    retained.push(col);
    colVals.set(col, vals);
  }

  const fp = crypto
    .createHash('sha256')
    .update(JSON.stringify({ versionId, configId, retained }))
    .digest('hex');

  return {
    schema_version: 'phase6.3b-pruning-v1',
    version_id: versionId,
    config_id: configId,
    fitted_on_split: 'train',
    fitted_on_sample_count: trainRecords.length,
    initial_columns: candidates,
    retained_columns: retained,
    removed_columns: removedColumns,
    schema_fingerprint: fp,
  };
}

// ==========================================
// Versioned Feature Extraction & Re-computation
// ==========================================

export interface ExtendedRelationalFeaturesR extends RelationalFeaturesR {
  relational_version_id: RelationalVersionId;
  R_corr_lag0?: number | null;
  R_corr_lag_plus1?: number | null;
  R_corr_lag_minus1?: number | null;
  corr_lag0_pairs?: number;
  corr_lag_plus1_pairs?: number;
  corr_lag_minus1_pairs?: number;
  corr_lag0_status?: string;
  corr_lag_plus1_status?: string;
  corr_lag_minus1_status?: string;
}

export interface VersionedFeatureOutput extends FeatureExtractionOutput {
  relational_version_id: RelationalVersionId;
  training_reference_artifact_id?: string | null;
  R: ExtendedRelationalFeaturesR;
}

function meanNum(arr: number[]): number {
  return arr.length === 0 ? 0 : arr.reduce((a, b) => a + b, 0) / arr.length;
}

function stdPop(arr: number[]): number {
  if (arr.length <= 1) return 0;
  const m = meanNum(arr);
  return Math.sqrt(arr.reduce((acc, x) => acc + (x - m) * (x - m), 0) / arr.length);
}

/**
 * Computes versioned feature output strictly from UnitSignals (0 external LLM/embedding calls).
 * When versionId === 'rv1', delegates directly to legacy extractSampleFeatures so R-V1 stays bit-identical.
 */
export function extractVersionedSampleFeatures(
  sampleId: string,
  units: UnitSignals[],
  options: {
    version_id: RelationalVersionId;
    preferred_config?: FeatureConfigurationId;
    lambda?: number;
    training_reference?: TrainingReferenceNormalizationArtifact | null;
  }
): VersionedFeatureOutput {
  const spec = getRelationalVersionSpec(options.version_id);
  const lambda =
    typeof options.lambda === 'number' && Number.isFinite(options.lambda) && options.lambda >= 0
      ? options.lambda
      : spec.default_lambda;

  if (options.version_id === 'rv1') {
    const legacy = extractSampleFeatures(sampleId, units, {
      preferred_config: options.preferred_config,
      lambda,
    });
    return {
      ...legacy,
      relational_version_id: 'rv1',
      R: {
        ...legacy.R,
        relational_version_id: 'rv1',
      },
    };
  }

  // Zero-unit safeguard
  if (units.length === 0) {
    const legacyEmpty = extractSampleFeatures(sampleId, units, {
      preferred_config: options.preferred_config,
      lambda,
    });
    return {
      ...legacyEmpty,
      relational_version_id: options.version_id,
      R: {
        ...legacyEmpty.R,
        relational_version_id: options.version_id,
        ...(spec.includes_association_features
          ? {
              R_corr_lag0: null,
              R_corr_lag_plus1: null,
              R_corr_lag_minus1: null,
              corr_lag0_pairs: 0,
              corr_lag_plus1_pairs: 0,
              corr_lag_minus1_pairs: 0,
            }
          : {}),
      },
    };
  }

  if (spec.normalization_scope === 'training_reference_mad' && !options.training_reference) {
    throw new Error(
      `Relational version "${options.version_id}" requires a fitted TrainingReferenceNormalizationArtifact.`
    );
  }

  // Raw arrays
  const rawS: (number | null)[] = units.map((u, idx) =>
    idx >= 1 && u.semantic && u.semantic.displacement !== null && u.semantic.displacement !== undefined
      ? u.semantic.displacement
      : null
  );
  const validS = rawS.filter((s): s is number => typeof s === 'number' && Number.isFinite(s));

  const hasConfidence = units.some(
    (u) =>
      u.confidence?.confidence_available &&
      typeof u.confidence?.confidence_score === 'number' &&
      Number.isFinite(u.confidence.confidence_score)
  );
  const rawC: (number | null)[] = units.map((u) =>
    hasConfidence &&
    u.confidence?.confidence_available &&
    u.confidence.confidence_score !== null &&
    u.confidence.confidence_score !== undefined
      ? u.confidence.confidence_score
      : null
  );
  const validC = rawC.filter((c): c is number => typeof c === 'number' && Number.isFinite(c));

  const rawT: (number | null)[] = units.map((u) =>
    u.structural &&
    u.structural.raw_metric_composite !== null &&
    u.structural.raw_metric_composite !== undefined
      ? u.structural.raw_metric_composite
      : null
  );
  const validT = rawT.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));

  let configId: FeatureConfigurationId = hasConfidence ? 'sct' : 'st';
  if (options.preferred_config === 'sct' && !hasConfidence) configId = 'st';
  else if (options.preferred_config === 'st') configId = 'st';

  const B: MarginalFeaturesB = {
    B_semantic_mean: validS.length > 0 ? parseFloat(meanNum(validS).toFixed(4)) : null,
    B_semantic_std:
      validS.length > 1 ? parseFloat(stdPop(validS).toFixed(4)) : validS.length === 1 ? 0.0 : null,
    B_semantic_q90: validS.length > 0 ? parseFloat(quantile(validS, 0.9).toFixed(4)) : null,
    B_semantic_min: validS.length > 0 ? parseFloat(Math.min(...validS).toFixed(4)) : null,
    B_semantic_max: validS.length > 0 ? parseFloat(Math.max(...validS).toFixed(4)) : null,
    valid_semantic_transitions: validS.length,

    B_confidence_mean: validC.length > 0 ? parseFloat(meanNum(validC).toFixed(4)) : null,
    B_confidence_std:
      validC.length > 1 ? parseFloat(stdPop(validC).toFixed(4)) : validC.length === 1 ? 0.0 : null,
    B_confidence_q90: validC.length > 0 ? parseFloat(quantile(validC, 0.9).toFixed(4)) : null,
    B_confidence_min: validC.length > 0 ? parseFloat(Math.min(...validC).toFixed(4)) : null,
    B_confidence_max: validC.length > 0 ? parseFloat(Math.max(...validC).toFixed(4)) : null,
    B_confidence_low_unit_rate:
      validC.length > 0
        ? parseFloat((validC.filter((c) => c < quantile(validC, 0.2)).length / validC.length).toFixed(4))
        : null,
    valid_confidence_units: validC.length,

    B_structural_mean: validT.length > 0 ? parseFloat(meanNum(validT).toFixed(4)) : null,
    B_structural_std:
      validT.length > 1 ? parseFloat(stdPop(validT).toFixed(4)) : validT.length === 1 ? 0.0 : null,
    B_structural_q90: validT.length > 0 ? parseFloat(quantile(validT, 0.9).toFixed(4)) : null,
    B_structural_min: validT.length > 0 ? parseFloat(Math.min(...validT).toFixed(4)) : null,
    B_structural_max: validT.length > 0 ? parseFloat(Math.max(...validT).toFixed(4)) : null,
    valid_structural_units: validT.length,
  };

  // Normalization: within-response MAD vs training-reference MAD
  let normS: NormalizationResult;
  let normT: NormalizationResult;
  let normC: NormalizationResult;

  if (spec.normalization_scope === 'training_reference_mad' && options.training_reference) {
    const ref = options.training_reference;
    normS = applyRefNormalizationToSeries(rawS, ref.signals.semantic);
    normT = applyRefNormalizationToSeries(rawT, ref.signals.structural);
    normC = hasConfidence
      ? applyRefNormalizationToSeries(rawC, ref.signals.confidence)
      : {
          values: units.map(() => null),
          status: 'MISSING_SOURCE',
          status_reason: 'Confidence unavailable.',
          valid_count: 0,
          median: null,
          mad: null,
        };
  } else {
    normS = robustNormalizeDetailed(rawS);
    normT = robustNormalizeDetailed(rawT);
    normC = hasConfidence
      ? robustNormalizeDetailed(rawC)
      : {
          values: units.map(() => null),
          status: 'MISSING_SOURCE',
          status_reason: 'Confidence unavailable.',
          valid_count: 0,
          median: null,
          mad: null,
        };
  }

  const normalizationStatus: NormalizationStatusReport = {
    semantic: {
      signal_name: 'semantic',
      status: normS.status,
      status_reason: normS.status_reason,
      valid_source_count: normS.valid_count,
      median: normS.median,
      mad: normS.mad,
    },
    confidence: {
      signal_name: 'confidence',
      status: normC.status,
      status_reason: normC.status_reason,
      valid_source_count: normC.valid_count,
      median: normC.median,
      mad: normC.mad,
    },
    structural: {
      signal_name: 'structural',
      status: normT.status,
      status_reason: normT.status_reason,
      valid_source_count: normT.valid_count,
      median: normT.median,
      mad: normT.mad,
    },
  };

  const U_S = normS.values;
  const U_C = normC.values;
  const U_T = normT.values;

  const distFn =
    spec.mismatch_formula === 'd2_soft_bounded' ? softBoundedDistance : relativeDistance;

  const unitDynamics: UnitRelationalDynamics[] = [];
  const validMismatches: number[] = [];

  for (let t = 0; t < units.length; t++) {
    const s = U_S[t];
    const c = U_C[t];
    const tr = U_T[t];

    let mVal: number | null = null;
    let contributingSignals = 'none';
    let mismatchUnitStatus = 'VALID';

    if (t === 0 && rawS[0] === null) {
      mismatchUnitStatus = 'BOUNDARY_UNIT_T0';
    } else if (configId === 'sct') {
      if (s !== null && c !== null && tr !== null) {
        const dSC = distFn(s, c);
        const dCT = distFn(c, tr);
        const dTS = distFn(tr, s);
        mVal = parseFloat(((dSC + dCT + dTS) / 3.0).toFixed(4));
        contributingSignals = 'S-C-T';
        validMismatches.push(mVal);
      } else {
        mismatchUnitStatus = 'INSUFFICIENT_NORMALIZATION';
      }
    } else {
      if (s !== null && tr !== null) {
        mVal = parseFloat(distFn(s, tr).toFixed(4));
        contributingSignals = 'S-T';
        validMismatches.push(mVal);
      } else {
        mismatchUnitStatus = 'INSUFFICIENT_NORMALIZATION';
      }
    }

    unitDynamics.push({
      unit_index: units[t].unit_index,
      raw_semantic: rawS[t],
      raw_confidence: rawC[t],
      raw_structural: rawT[t],
      U_semantic: s !== null ? parseFloat(s.toFixed(4)) : null,
      U_confidence: c !== null ? parseFloat(c.toFixed(4)) : null,
      U_structural: tr !== null ? parseFloat(tr.toFixed(4)) : null,
      U_semantic_status: normS.status,
      U_confidence_status: normC.status,
      U_structural_status: normT.status,
      R_mismatch: mVal,
      R_mismatch_status: mVal !== null ? 'VALID' : mismatchUnitStatus,
      R_directional_conflict: null,
      R_composite: null,
      R_composite_status: 'PENDING',
      is_high_conf_conflict: null,
      contributing_signals: contributingSignals,
    });
  }

  // Directional Conflict (Binary D1 vs Weighted D2)
  const validConflicts: number[] = [];
  const evaluableTransitions = Math.max(0, units.length - 1);

  if (units.length >= 3) {
    for (let t = 1; t < units.length; t++) {
      const s_curr = U_S[t];
      const s_prev = U_S[t - 1];
      const t_curr = U_T[t];
      const t_prev = U_T[t - 1];

      if (configId === 'sct') {
        const c_curr = U_C[t];
        const c_prev = U_C[t - 1];
        if (
          s_curr !== null &&
          s_prev !== null &&
          c_curr !== null &&
          c_prev !== null &&
          t_curr !== null &&
          t_prev !== null
        ) {
          const ds = s_curr - s_prev;
          const dc = c_curr - c_prev;
          const dt = t_curr - t_prev;
          let conflictScore: number;
          if (spec.conflict_formula === 'd2_weighted_product') {
            conflictScore =
              (weightedDirectionalConflict(ds, dc) +
                weightedDirectionalConflict(dc, dt) +
                weightedDirectionalConflict(dt, ds)) /
              3.0;
          } else {
            let cCount = 0;
            if (ds * dc < 0) cCount++;
            if (dc * dt < 0) cCount++;
            if (dt * ds < 0) cCount++;
            conflictScore = cCount / 3.0;
          }
          const rounded = parseFloat(conflictScore.toFixed(4));
          validConflicts.push(rounded);
          unitDynamics[t].R_directional_conflict = rounded;
        }
      } else {
        if (s_curr !== null && s_prev !== null && t_curr !== null && t_prev !== null) {
          const ds = s_curr - s_prev;
          const dt = t_curr - t_prev;
          const rawConflict =
            spec.conflict_formula === 'd2_weighted_product'
              ? weightedDirectionalConflict(ds, dt)
              : ds * dt < 0
              ? 1.0
              : 0.0;
          const rounded = parseFloat(rawConflict.toFixed(4));
          validConflicts.push(rounded);
          unitDynamics[t].R_directional_conflict = rounded;
        }
      }
    }
  }

  // Composite R_t = d_t + lambda * D_t
  const validComposites: number[] = [];
  for (let t = 0; t < units.length; t++) {
    const ud = unitDynamics[t];
    if (t === 0 && ud.R_mismatch === null) {
      ud.R_composite = null;
      ud.R_composite_status = 'BOUNDARY_UNIT_T0';
    } else if (ud.R_mismatch !== null && ud.R_directional_conflict !== null) {
      const comp = parseFloat((ud.R_mismatch + lambda * ud.R_directional_conflict).toFixed(4));
      ud.R_composite = comp;
      ud.R_composite_status = 'VALID';
      validComposites.push(comp);
    } else if (ud.R_mismatch !== null && ud.R_directional_conflict === null) {
      ud.R_composite = null;
      ud.R_composite_status =
        t === 1 ? 'BOUNDARY_NO_PRIOR_TRANSITION' : 'INSUFFICIENT_DIRECTIONAL_TRANSITION';
    } else {
      ud.R_composite = null;
      ud.R_composite_status = 'INSUFFICIENT_MISMATCH_OBSERVATION';
    }
  }

  // High-confidence conflict rate for SCT
  let highConflictRate: number | null = null;
  let validHighConfUnits = 0;
  let highConfStatus: 'VALID' | 'CONFIDENCE_UNAVAILABLE' | 'INSUFFICIENT_NORMALIZATION' =
    'CONFIDENCE_UNAVAILABLE';
  let highConfStatusReason = 'Confidence signal is unavailable.';

  if (configId === 'sct' && hasConfidence && validC.length > 0) {
    if (normS.status !== 'VALID' || normC.status !== 'VALID' || normT.status !== 'VALID') {
      highConfStatus = 'INSUFFICIENT_NORMALIZATION';
      highConfStatusReason = 'High-confidence conflict requires valid S, C, T normalization.';
    } else {
      const cQ75 = quantile(validC, 0.75);
      const sQ50 = validS.length > 0 ? quantile(validS, 0.5) : 0;
      const tQ50 = quantile(validT, 0.5);
      let hcCount = 0;
      for (let t = 0; t < units.length; t++) {
        const cVal = rawC[t];
        const sVal = rawS[t];
        const tVal = rawT[t];
        if (cVal !== null && sVal !== null && tVal !== null) {
          validHighConfUnits++;
          const isHC = cVal >= cQ75 && (sVal <= sQ50 || tVal <= tQ50);
          unitDynamics[t].is_high_conf_conflict = isHC;
          if (isHC) hcCount++;
        }
      }
      if (validHighConfUnits > 0) {
        highConflictRate = parseFloat((hcCount / validHighConfUnits).toFixed(4));
        highConfStatus = 'VALID';
        highConfStatusReason = `Evaluated across ${validHighConfUnits} units.`;
      }
    }
  }

  // R-V4 Lagged Pearson Associations
  let lagFields: Partial<ExtendedRelationalFeaturesR> = {};
  if (spec.includes_association_features) {
    const lag0 = computeStrictLaggedPearson(U_S, U_T, 0);
    const lagPlus1 = computeStrictLaggedPearson(U_S, U_T, 1);
    const lagMinus1 = computeStrictLaggedPearson(U_S, U_T, -1);
    lagFields = {
      R_corr_lag0: lag0.r,
      R_corr_lag_plus1: lagPlus1.r,
      R_corr_lag_minus1: lagMinus1.r,
      corr_lag0_pairs: lag0.pair_count,
      corr_lag_plus1_pairs: lagPlus1.pair_count,
      corr_lag_minus1_pairs: lagMinus1.pair_count,
      corr_lag0_status: lag0.status,
      corr_lag_plus1_status: lagPlus1.status,
      corr_lag_minus1_status: lagMinus1.status,
    };
  }

  const mismatchStatus =
    validMismatches.length > 0 ? 'VALID' : ('INSUFFICIENT_VALID_PAIRS' as const);
  const conflictStatus =
    validConflicts.length > 0 ? 'VALID' : ('INSUFFICIENT_VALID_TRANSITIONS' as const);
  const compositeStatus =
    validComposites.length > 0 ? 'VALID' : ('INSUFFICIENT_VALID_COMPOSITES' as const);

  const R: ExtendedRelationalFeaturesR = {
    relational_version_id: options.version_id,
    R_mismatch_mean: validMismatches.length > 0 ? parseFloat(meanNum(validMismatches).toFixed(4)) : null,
    R_mismatch_median: validMismatches.length > 0 ? parseFloat(median(validMismatches).toFixed(4)) : null,
    R_mismatch_q90:
      validMismatches.length > 0 ? parseFloat(quantile(validMismatches, 0.9).toFixed(4)) : null,
    R_mismatch_max: validMismatches.length > 0 ? parseFloat(Math.max(...validMismatches).toFixed(4)) : null,
    valid_mismatch_units: validMismatches.length,
    total_evaluable_units: units.length,
    mismatch_status: mismatchStatus,
    mismatch_status_reason:
      mismatchStatus === 'VALID'
        ? `${spec.short_code} mismatch across ${validMismatches.length}/${units.length} units.`
        : 'Insufficient valid normalized pairs.',

    R_directional_conflict_mean:
      validConflicts.length > 0 ? parseFloat(meanNum(validConflicts).toFixed(4)) : null,
    R_directional_conflict_q90:
      validConflicts.length > 0 ? parseFloat(quantile(validConflicts, 0.9).toFixed(4)) : null,
    R_directional_conflict_rate:
      validConflicts.length > 0
        ? parseFloat((validConflicts.filter((c) => c > 0).length / validConflicts.length).toFixed(4))
        : null,
    valid_conflict_transitions: validConflicts.length,
    total_evaluable_transitions: evaluableTransitions,
    conflict_status: conflictStatus,
    conflict_status_reason:
      conflictStatus === 'VALID'
        ? `${spec.short_code} conflict across ${validConflicts.length}/${evaluableTransitions} transitions.`
        : 'Insufficient consecutive transitions.',

    lambda,
    R_composite_mean: validComposites.length > 0 ? parseFloat(meanNum(validComposites).toFixed(4)) : null,
    R_composite_median: validComposites.length > 0 ? parseFloat(median(validComposites).toFixed(4)) : null,
    R_composite_q90:
      validComposites.length > 0 ? parseFloat(quantile(validComposites, 0.9).toFixed(4)) : null,
    R_composite_max: validComposites.length > 0 ? parseFloat(Math.max(...validComposites).toFixed(4)) : null,
    valid_composite_units: validComposites.length,
    composite_status: compositeStatus,
    composite_status_reason:
      compositeStatus === 'VALID'
        ? `${spec.short_code} composite across ${validComposites.length}/${units.length} units.`
        : 'Insufficient valid composite units.',

    R_high_conflict_rate: highConflictRate,
    valid_high_conflict_units: validHighConfUnits,
    high_conflict_status: highConfStatus,
    high_conflict_status_reason: highConfStatusReason,

    relational_available: validMismatches.length > 0 || validConflicts.length > 0,
    relational_status_reason:
      validMismatches.length > 0 || validConflicts.length > 0
        ? `${spec.short_code} relational features computed from cached units.`
        : 'Insufficient valid normalized observations.',
    ...lagFields,
  };

  return {
    sample_id: sampleId,
    schema_version: '1.3.0',
    relational_version_id: options.version_id,
    training_reference_artifact_id: options.training_reference?.artifact_id || null,
    config_id: configId,
    config_description: `${spec.label} (${configId.toUpperCase()})`,
    relational_lambda: lambda,
    unit_count: units.length,
    confidence_available: hasConfidence,
    confidence_unavailable_reason: hasConfidence ? null : 'Token log-probabilities unavailable.',
    normalization_status: normalizationStatus,
    B,
    R,
    unit_dynamics: unitDynamics,
    warnings: [],
  };
}

/**
 * Projects a persisted feature record deterministically into a chosen relational version
 * strictly using stored `record.units` (0 LLM calls, 0 embedding API calls).
 */
export function recomputePersistedRecordWithVersion(
  record: PersistedFeatureRecord,
  versionId: RelationalVersionId,
  options?: {
    training_reference?: TrainingReferenceNormalizationArtifact | null;
    lambda?: number;
  }
): PersistedFeatureRecord {
  if (versionId === 'rv1') {
    return record;
  }

  const featuresOut = extractVersionedSampleFeatures(record.sample_id, record.units, {
    version_id: versionId,
    preferred_config: record.feature_config_id,
    lambda: options?.lambda ?? record.relational_lambda,
    training_reference: options?.training_reference,
  });

  const schema = getVersionedPredictorColumns(record.feature_config_id, versionId);
  const predictors_B: Record<string, number | null> = {};
  const predictors_R: Record<string, number | null> = {};
  const missing_value_mask: Record<string, boolean> = {};

  for (const col of schema.b_columns) {
    const raw = (featuresOut.B as unknown as Record<string, unknown>)[col];
    const numVal = typeof raw === 'number' && Number.isFinite(raw) ? raw : null;
    predictors_B[col] = numVal;
    missing_value_mask[col] = numVal === null;
  }
  for (const col of schema.r_columns) {
    const raw = (featuresOut.R as unknown as Record<string, unknown>)[col];
    const numVal = typeof raw === 'number' && Number.isFinite(raw) ? raw : null;
    predictors_R[col] = numVal;
    missing_value_mask[col] = numVal === null;
  }

  // Check completeness of core B & R (note R_corr_lag* are additive associations; composite/mismatch/conflict define core ST/SCT eligibility,
  // while R-V4 requires association eligibility separately or preserves null honestly if length < 6 units).
  const coreBCols = schema.b_columns;
  const coreRCols = schema.r_columns.filter((c) => !c.startsWith('R_corr_'));
  const hasValidLabel = record.target_label === 0 || record.target_label === 1;
  const allCoreB = coreBCols.every(
    (c) => typeof predictors_B[c] === 'number' && Number.isFinite(predictors_B[c] as number)
  );
  const allCoreR = coreRCols.every(
    (c) => typeof predictors_R[c] === 'number' && Number.isFinite(predictors_R[c] as number)
  );

  const st_eligible =
    hasValidLabel && allCoreB && allCoreR && (record.feature_config_id === 'st' || ST_R_COLUMNS.length > 0);
  const sct_eligible =
    hasValidLabel && record.feature_config_id === 'sct' && featuresOut.confidence_available && allCoreB && allCoreR;
  const active_config_eligible = record.feature_config_id === 'sct' ? sct_eligible : st_eligible;

  let exclusion_reason: string | null = null;
  if (!hasValidLabel) exclusion_reason = 'MISSING_OR_AMBIGUOUS_LABEL';
  else if (!active_config_eligible) {
    if (featuresOut.unit_count <= 1) exclusion_reason = 'INSUFFICIENT_UNITS_SINGLE_OR_EMPTY';
    else if (featuresOut.unit_count === 2) exclusion_reason = 'INSUFFICIENT_TRANSITIONS_TWO_UNITS';
    else if (featuresOut.normalization_status.semantic.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      exclusion_reason = 'DEGENERATE_SEMANTIC_MAD_ZERO';
    } else if (featuresOut.normalization_status.structural.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      exclusion_reason = 'DEGENERATE_STRUCTURAL_MAD_ZERO';
    } else {
      exclusion_reason = featuresOut.R.composite_status || 'INCOMPLETE_PREDICTOR_VECTOR';
    }
  }

  return {
    ...record,
    eligibility: {
      st_eligible,
      sct_eligible,
      active_config_eligible,
      exclusion_reason,
    },
    missing_value_mask,
    predictors_B,
    predictors_R,
    features: featuresOut,
  };
}
