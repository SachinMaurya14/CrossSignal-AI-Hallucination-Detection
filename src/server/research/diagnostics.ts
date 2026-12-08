/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3A Mathematical Feature Diagnostics Engine
 * Operates strictly on persisted batch feature records (zero LLM / embedding API calls)
 * to inspect distributions, missingness, near-constant predictors, correlation structure,
 * relative mismatch saturation (R_mismatch -> 1, R_composite -> 2), and short-response
 * Median/MAD scale-normalization collapse.
 */

import type { FeatureConfigurationId } from '../features.ts';
import { PersistedFeatureRecord } from './featureStore.ts';
import type { BatchJobRecord } from './jobRunner.ts';
import {
  FeaturePruningArtifact,
  fitTrainingFeaturePruningPolicy,
  fitTrainingReferenceNormalizer,
  getRelationalVersionSpec,
  getVersionedPredictorColumns,
  recomputePersistedRecordWithVersion,
  RelationalVersionId,
  RelationalVersionSpec,
  TrainingReferenceNormalizationArtifact,
} from './relationalMath.ts';

export interface DescriptiveFeatureStats {
  count: number;
  missing_count: number;
  missing_pct: number;
  mean: number | null;
  variance: number | null;
  std: number | null;
  min: number | null;
  q10: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
  q90: number | null;
  max: number | null;
  iqr: number | null;
  unique_count: number;
  dominant_value: number | null;
  dominant_value_fraction: number | null;
  near_constant: boolean;
  near_constant_reason: string | null;
}

export interface FeatureDiagnosticEntry {
  feature_name: string;
  group: 'marginal_B' | 'relational_R';
  overall: DescriptiveFeatureStats;
  corr_with_label: number | null;
  corr_with_word_count: number | null;
  corr_with_sentence_count: number | null;
  by_label: {
    h0: DescriptiveFeatureStats;
    h1: DescriptiveFeatureStats;
    mean_diff_h1_minus_h0: number | null;
    median_diff_h1_minus_h0: number | null;
  };
  by_sentence_bucket: Record<string, DescriptiveFeatureStats>;
}

export interface SentenceCountHistogramBin {
  bucket_label: string;
  total_records: number;
  eligible_records: number;
  ineligible_records: number;
  h1_count: number;
  h0_count: number;
  semantic_zero_mad_count: number;
  structural_zero_mad_count: number;
  confidence_zero_mad_count: number;
}

export interface ShortResponseDiversityRow {
  bucket_label: string;
  sample_count: number;
  eligible_count: number;
  h1_count: number;
  h0_count: number;
  r_mismatch_median_unique_count: number;
  r_mismatch_median_near_1_pct: number | null;
  r_directional_conflict_rate_unique_count: number;
  r_composite_median_unique_count: number;
  r_composite_median_near_2_pct: number | null;
  r_mismatch_median_std: number | null;
  r_composite_median_std: number | null;
  exactly_pm_one_u_s_fraction: number | null;
}

export interface SaturationMetricSummary {
  feature_name: string;
  valid_count: number;
  mean: number | null;
  median: number | null;
  threshold_low_label: string;
  threshold_low_count: number;
  threshold_low_pct: number | null;
  threshold_mid_label: string;
  threshold_mid_count: number;
  threshold_mid_pct: number | null;
  threshold_high_label: string;
  threshold_high_count: number;
  threshold_high_pct: number | null;
}

export interface FeatureCorrelationPair {
  feature_a: string;
  feature_b: string;
  pearson_r: number;
  abs_r: number;
  pair_count: number;
}

export interface VersionComparisonMetricRow {
  feature_name: string;
  rv1_count: number;
  candidate_count: number;
  rv1_mean: number | null;
  candidate_mean: number | null;
  rv1_std: number | null;
  candidate_std: number | null;
  rv1_unique_count: number;
  candidate_unique_count: number;
  rv1_near_bound_pct: number | null;
  candidate_near_bound_pct: number | null;
  rv1_corr_with_label: number | null;
  candidate_corr_with_label: number | null;
}

export interface FeatureDiagnosticsReport {
  diagnostics_schema_version: string;
  generated_at: string;
  job_id: string;
  dataset_id: string;
  dataset_name: string;
  feature_config_id: FeatureConfigurationId;
  relational_version: RelationalVersionSpec;
  relational_lambda: number;
  embedding_model: string;
  eligible_only_filter: boolean;
  cohort_summary: {
    total_persisted_records: number;
    analyzed_records: number;
    eligible_records: number;
    ineligible_records: number;
    exclusion_reasons: Record<string, number>;
    label_counts: { h1: number; h0: number; unknown: number };
    split_counts: { train: number; validation: number; test: number; unassigned: number };
    word_count_stats: DescriptiveFeatureStats;
    sentence_count_stats: DescriptiveFeatureStats;
  };
  normalization_diagnostics: {
    semantic: Record<string, number>;
    structural: Record<string, number>;
    confidence: Record<string, number>;
  };
  training_reference_info: TrainingReferenceNormalizationArtifact | null;
  pruning_report: FeaturePruningArtifact | null;
  baseline_comparison_rv1: {
    compared_against_version: 'rv1';
    matched_eligible_count: number;
    unit_opp_sign_saturation_pct_rv1: number | null;
    unit_opp_sign_saturation_pct_candidate: number | null;
    unit_r_val_ge_0_95_pct_rv1: number | null;
    unit_r_val_ge_0_95_pct_candidate: number | null;
    three_unit_pm_one_count_rv1: number;
    three_unit_pm_one_count_candidate: number;
    feature_comparisons: VersionComparisonMetricRow[];
  } | null;
  sentence_count_histogram: SentenceCountHistogramBin[];
  features: FeatureDiagnosticEntry[];
  near_constant_features: Array<{
    feature_name: string;
    group: 'marginal_B' | 'relational_R';
    reason: string;
    std: number | null;
    unique_count: number;
    dominant_value_fraction: number | null;
  }>;
  top_label_correlations: Array<{
    feature_name: string;
    group: 'marginal_B' | 'relational_R';
    corr_with_label: number;
    abs_corr: number;
  }>;
  saturation_analysis: {
    summary_level_mismatch: SaturationMetricSummary[];
    summary_level_composite: SaturationMetricSummary[];
    unit_level_transitions: {
      total_valid_st_transitions: number;
      opposite_sign_u_s_u_t_count: number;
      opposite_sign_u_s_u_t_pct: number | null;
      opposite_sign_with_r_value_ge_0_99_count: number;
      opposite_sign_with_r_value_ge_0_99_pct: number | null;
      same_sign_r_value_mean: number | null;
      opposite_sign_r_value_mean: number | null;
      unit_r_value_ge_0_90_pct: number | null;
      unit_r_value_ge_0_95_pct: number | null;
      unit_r_value_ge_0_99_pct: number | null;
      unit_directional_conflict_rate_pct: number | null;
      unit_r_composite_ge_1_90_pct: number | null;
      unit_r_composite_ge_1_95_pct: number | null;
      unit_r_composite_ge_1_99_pct: number | null;
    };
  };
  short_response_analysis: {
    sentence_buckets: ShortResponseDiversityRow[];
    three_unit_two_transition_degenerate_count: number;
    three_unit_exact_pm_one_u_s_count: number;
  };
  correlation_matrix: {
    feature_names: string[];
    values: (number | null)[][];
    pair_counts: number[][];
  };
  high_collinearity_pairs: FeatureCorrelationPair[];
  empirical_findings_summary: string[];
}

const SENTENCE_BUCKETS = ['1-2 units', '3 units', '4 units', '5-6 units', '7+ units'] as const;

function getSentenceBucket(unitCount: number): string {
  if (unitCount <= 2) return '1-2 units';
  if (unitCount === 3) return '3 units';
  if (unitCount === 4) return '4 units';
  if (unitCount <= 6) return '5-6 units';
  return '7+ units';
}

function getRecordWordCount(rec: PersistedFeatureRecord): number {
  const structSum = rec.units.reduce((acc, u) => acc + (u.structural?.word_count ?? 0), 0);
  if (structSum > 0) return structSum;
  return rec.units.reduce((acc, u) => acc + (u.text.match(/\b\w+\b/g) || []).length, 0);
}

function getFeatureValue(rec: PersistedFeatureRecord, col: string): number | null {
  const raw = col.startsWith('B_') ? rec.predictors_B[col] : rec.predictors_R[col];
  return typeof raw === 'number' && Number.isFinite(raw) ? raw : null;
}

function roundNum(val: number | null, digits: number = 6): number | null {
  if (val === null || !Number.isFinite(val)) return null;
  return parseFloat(val.toFixed(digits));
}

export function quantileSorted(sorted: number[], p: number): number | null {
  if (sorted.length === 0) return null;
  if (sorted.length === 1) return sorted[0];
  const idx = p * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export function computeDescriptiveStats(
  rawValues: (number | null | undefined)[],
  totalExpectedCount: number = rawValues.length
): DescriptiveFeatureStats {
  const valid: number[] = [];
  for (const v of rawValues) {
    if (typeof v === 'number' && Number.isFinite(v)) valid.push(v);
  }

  const missingCount = Math.max(0, totalExpectedCount - valid.length);
  const missingPct =
    totalExpectedCount > 0
      ? parseFloat(((missingCount / totalExpectedCount) * 100).toFixed(2))
      : 0;

  if (valid.length === 0) {
    return {
      count: 0,
      missing_count: missingCount,
      missing_pct: missingPct,
      mean: null,
      variance: null,
      std: null,
      min: null,
      q10: null,
      q25: null,
      median: null,
      q75: null,
      q90: null,
      max: null,
      iqr: null,
      unique_count: 0,
      dominant_value: null,
      dominant_value_fraction: null,
      near_constant: true,
      near_constant_reason: 'All values missing',
    };
  }

  const sorted = [...valid].sort((a, b) => a - b);
  const sum = valid.reduce((a, b) => a + b, 0);
  const mean = sum / valid.length;
  const ss = valid.reduce((acc, v) => acc + Math.pow(v - mean, 2), 0);
  const variance = valid.length > 1 ? ss / (valid.length - 1) : 0;
  const std = Math.sqrt(variance);

  const q10 = quantileSorted(sorted, 0.1)!;
  const q25 = quantileSorted(sorted, 0.25)!;
  const median = quantileSorted(sorted, 0.5)!;
  const q75 = quantileSorted(sorted, 0.75)!;
  const q90 = quantileSorted(sorted, 0.9)!;

  const freqMap = new Map<string, { val: number; count: number }>();
  for (const v of valid) {
    const key = v.toFixed(7);
    const existing = freqMap.get(key);
    if (existing) existing.count++;
    else freqMap.set(key, { val: v, count: 1 });
  }

  let domVal: number | null = null;
  let domCount = 0;
  for (const entry of freqMap.values()) {
    if (entry.count > domCount) {
      domCount = entry.count;
      domVal = entry.val;
    }
  }
  const domFrac = domCount / valid.length;
  const uniqueCount = freqMap.size;

  let nearConstantReason: string | null = null;
  if (valid.length >= 2) {
    if (uniqueCount <= 1 || std < 1e-8) {
      nearConstantReason = 'Zero variance (single unique value)';
    } else if (std < 1e-3) {
      nearConstantReason = `Extremely low std (${std.toExponential(2)})`;
    } else if (uniqueCount <= 3 && valid.length >= 15) {
      nearConstantReason = `Discrete low-cardinality support (${uniqueCount} unique values over n=${valid.length})`;
    } else if (domFrac >= 0.85 && valid.length >= 10) {
      nearConstantReason = `Mode concentration (${(domFrac * 100).toFixed(1)}% equal to ${domVal?.toFixed(4)})`;
    }
  }

  return {
    count: valid.length,
    missing_count: missingCount,
    missing_pct: missingPct,
    mean: roundNum(mean, 6),
    variance: roundNum(variance, 6),
    std: roundNum(std, 6),
    min: roundNum(sorted[0], 6),
    q10: roundNum(q10, 6),
    q25: roundNum(q25, 6),
    median: roundNum(median, 6),
    q75: roundNum(q75, 6),
    q90: roundNum(q90, 6),
    max: roundNum(sorted[sorted.length - 1], 6),
    iqr: roundNum(q75 - q25, 6),
    unique_count: uniqueCount,
    dominant_value: roundNum(domVal, 6),
    dominant_value_fraction: roundNum(domFrac, 4),
    near_constant: nearConstantReason !== null,
    near_constant_reason: nearConstantReason,
  };
}

export function computePearsonCorrelation(
  xs: (number | null | undefined)[],
  ys: (number | null | undefined)[]
): { r: number | null; n: number } {
  const pairedX: number[] = [];
  const pairedY: number[] = [];
  const len = Math.min(xs.length, ys.length);
  for (let i = 0; i < len; i++) {
    const x = xs[i];
    const y = ys[i];
    if (typeof x === 'number' && Number.isFinite(x) && typeof y === 'number' && Number.isFinite(y)) {
      pairedX.push(x);
      pairedY.push(y);
    }
  }

  const n = pairedX.length;
  if (n < 3) return { r: null, n };

  const meanX = pairedX.reduce((a, b) => a + b, 0) / n;
  const meanY = pairedY.reduce((a, b) => a + b, 0) / n;

  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = pairedX[i] - meanX;
    const dy = pairedY[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }

  const denom = Math.sqrt(denX * denY);
  if (denom <= 1e-12) return { r: null, n };
  return { r: roundNum(Math.max(-1, Math.min(1, num / denom)), 6), n };
}

function summarizeSaturationMetric(
  records: PersistedFeatureRecord[],
  featureName: string,
  thresholds: [number, number, number]
): SaturationMetricSummary {
  const vals: number[] = [];
  for (const r of records) {
    const v = getFeatureValue(r, featureName);
    if (v !== null) vals.push(v);
  }
  const n = vals.length;
  const sorted = [...vals].sort((a, b) => a - b);
  const c0 = vals.filter((v) => v >= thresholds[0]).length;
  const c1 = vals.filter((v) => v >= thresholds[1]).length;
  const c2 = vals.filter((v) => v >= thresholds[2]).length;

  return {
    feature_name: featureName,
    valid_count: n,
    mean: n > 0 ? roundNum(vals.reduce((a, b) => a + b, 0) / n, 4) : null,
    median: n > 0 ? roundNum(quantileSorted(sorted, 0.5), 4) : null,
    threshold_low_label: `>= ${thresholds[0]}`,
    threshold_low_count: c0,
    threshold_low_pct: n > 0 ? roundNum((c0 / n) * 100, 2) : null,
    threshold_mid_label: `>= ${thresholds[1]}`,
    threshold_mid_count: c1,
    threshold_mid_pct: n > 0 ? roundNum((c1 / n) * 100, 2) : null,
    threshold_high_label: `>= ${thresholds[2]}`,
    threshold_high_count: c2,
    threshold_high_pct: n > 0 ? roundNum((c2 / n) * 100, 2) : null,
  };
}

export function computeFeatureDiagnostics(params: {
  records: PersistedFeatureRecord[];
  job?: Pick<
    BatchJobRecord,
    'job_id' | 'dataset_id' | 'dataset_name' | 'feature_config_id' | 'relational_lambda' | 'embedding_model'
  >;
  eligibleOnly?: boolean;
  versionId?: RelationalVersionId;
  trainingReference?: TrainingReferenceNormalizationArtifact | null;
  skipBaselineComparison?: boolean;
}): FeatureDiagnosticsReport {
  const {
    records: rawInputRecords,
    job,
    eligibleOnly = false,
    versionId = 'rv1',
    skipBaselineComparison = false,
  } = params;
  const firstRaw = rawInputRecords[0];
  const configId: FeatureConfigurationId =
    job?.feature_config_id || firstRaw?.feature_config_id || 'st';
  const lambdaVal =
    job?.relational_lambda ?? firstRaw?.relational_lambda ?? 1.0;
  const versionSpec = getRelationalVersionSpec(versionId);

  let trainRefArtifact: TrainingReferenceNormalizationArtifact | null =
    params.trainingReference || null;
  if (versionSpec.normalization_scope === 'training_reference_mad' && !trainRefArtifact) {
    const trainOnly = rawInputRecords.filter((r) => r.split_assignment === 'train');
    if (trainOnly.length === 0) {
      throw Object.assign(
        new Error(
          `Relational version "${versionId}" requires training split records (split_assignment="train") to fit reference Median/MAD parameters.`
        ),
        { statusCode: 400, code: 'RV5_NO_TRAIN_RECORDS_FOR_NORMALIZER' }
      );
    }
    trainRefArtifact = fitTrainingReferenceNormalizer(trainOnly, configId, 'pooled_observations');
  }

  const allRecords =
    versionId === 'rv1'
      ? rawInputRecords
      : rawInputRecords.map((r) =>
          recomputePersistedRecordWithVersion(r, versionId, {
            training_reference: trainRefArtifact,
            lambda: lambdaVal,
          })
        );

  const first = allRecords[0];
  const analyzedRecords = eligibleOnly
    ? allRecords.filter((r) => r.eligibility.active_config_eligible)
    : allRecords;

  const cols = getVersionedPredictorColumns(configId, versionId);
  const wordCounts = analyzedRecords.map(getRecordWordCount);
  const sentenceCounts = analyzedRecords.map((r) => r.features.unit_count);
  const labels = analyzedRecords.map((r) =>
    r.target_label === 0 || r.target_label === 1 ? r.target_label : null
  );

  // Cohort summary across all persisted records
  const exclusionReasons: Record<string, number> = {};
  const splitCounts = { train: 0, validation: 0, test: 0, unassigned: 0 };
  const labelCounts = { h1: 0, h0: 0, unknown: 0 };
  let eligibleRecordsCount = 0;

  const normCounts = {
    semantic: {} as Record<string, number>,
    structural: {} as Record<string, number>,
    confidence: {} as Record<string, number>,
  };

  for (const r of allRecords) {
    if (r.eligibility.active_config_eligible) eligibleRecordsCount++;
    else {
      const reason = r.eligibility.exclusion_reason || 'UNSPECIFIED';
      exclusionReasons[reason] = (exclusionReasons[reason] || 0) + 1;
    }

    splitCounts[r.split_assignment]++;
    if (r.target_label === 1) labelCounts.h1++;
    else if (r.target_label === 0) labelCounts.h0++;
    else labelCounts.unknown++;

    const sStat = r.features.normalization_status.semantic.status;
    const tStat = r.features.normalization_status.structural.status;
    const cStat = r.features.normalization_status.confidence.status;
    normCounts.semantic[sStat] = (normCounts.semantic[sStat] || 0) + 1;
    normCounts.structural[tStat] = (normCounts.structural[tStat] || 0) + 1;
    normCounts.confidence[cStat] = (normCounts.confidence[cStat] || 0) + 1;
  }

  // Exact sentence count histogram (by exact unit count 1..7, 8+)
  const histMap = new Map<string, SentenceCountHistogramBin>();
  const getHistKey = (u: number) => (u >= 8 ? '8+ units' : `${u} unit${u === 1 ? '' : 's'}`);
  const histKeysOrder = ['1 unit', '2 units', '3 units', '4 units', '5 units', '6 units', '7 units', '8+ units'];
  for (const k of histKeysOrder) {
    histMap.set(k, {
      bucket_label: k,
      total_records: 0,
      eligible_records: 0,
      ineligible_records: 0,
      h1_count: 0,
      h0_count: 0,
      semantic_zero_mad_count: 0,
      structural_zero_mad_count: 0,
      confidence_zero_mad_count: 0,
    });
  }
  for (const r of allRecords) {
    const k = getHistKey(r.features.unit_count);
    const bin = histMap.get(k)!;
    bin.total_records++;
    if (r.eligibility.active_config_eligible) bin.eligible_records++;
    else bin.ineligible_records++;
    if (r.target_label === 1) bin.h1_count++;
    else if (r.target_label === 0) bin.h0_count++;
    if (r.features.normalization_status.semantic.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      bin.semantic_zero_mad_count++;
    }
    if (r.features.normalization_status.structural.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      bin.structural_zero_mad_count++;
    }
    if (r.features.normalization_status.confidence.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      bin.confidence_zero_mad_count++;
    }
  }
  const sentenceHistogram = histKeysOrder
    .map((k) => histMap.get(k)!)
    .filter((b) => b.total_records > 0);

  // Per-feature full diagnostics
  const h0Records = analyzedRecords.filter((r) => r.target_label === 0);
  const h1Records = analyzedRecords.filter((r) => r.target_label === 1);
  const bucketRecordsMap = new Map<string, PersistedFeatureRecord[]>();
  for (const b of SENTENCE_BUCKETS) bucketRecordsMap.set(b, []);
  for (const r of analyzedRecords) {
    bucketRecordsMap.get(getSentenceBucket(r.features.unit_count))!.push(r);
  }

  const featureVectors = new Map<string, (number | null)[]>();
  const featureEntries: FeatureDiagnosticEntry[] = [];

  for (const fname of cols.all_predictors) {
    const group: 'marginal_B' | 'relational_R' = fname.startsWith('B_')
      ? 'marginal_B'
      : 'relational_R';
    const vals = analyzedRecords.map((r) => getFeatureValue(r, fname));
    featureVectors.set(fname, vals);

    const overall = computeDescriptiveStats(vals, analyzedRecords.length);
    const h0Stats = computeDescriptiveStats(
      h0Records.map((r) => getFeatureValue(r, fname)),
      h0Records.length
    );
    const h1Stats = computeDescriptiveStats(
      h1Records.map((r) => getFeatureValue(r, fname)),
      h1Records.length
    );

    const byBucket: Record<string, DescriptiveFeatureStats> = {};
    for (const b of SENTENCE_BUCKETS) {
      const subset = bucketRecordsMap.get(b)!;
      byBucket[b] = computeDescriptiveStats(
        subset.map((r) => getFeatureValue(r, fname)),
        subset.length
      );
    }

    const corrLabel = computePearsonCorrelation(vals, labels).r;
    const corrWords = computePearsonCorrelation(vals, wordCounts).r;
    const corrSents = computePearsonCorrelation(vals, sentenceCounts).r;

    featureEntries.push({
      feature_name: fname,
      group,
      overall,
      corr_with_label: corrLabel,
      corr_with_word_count: corrWords,
      corr_with_sentence_count: corrSents,
      by_label: {
        h0: h0Stats,
        h1: h1Stats,
        mean_diff_h1_minus_h0:
          h1Stats.mean !== null && h0Stats.mean !== null
            ? roundNum(h1Stats.mean - h0Stats.mean, 6)
            : null,
        median_diff_h1_minus_h0:
          h1Stats.median !== null && h0Stats.median !== null
            ? roundNum(h1Stats.median - h0Stats.median, 6)
            : null,
      },
      by_sentence_bucket: byBucket,
    });
  }

  const nearConstantFeatures = featureEntries
    .filter((f) => f.overall.near_constant)
    .map((f) => ({
      feature_name: f.feature_name,
      group: f.group,
      reason: f.overall.near_constant_reason || 'Near-constant',
      std: f.overall.std,
      unique_count: f.overall.unique_count,
      dominant_value_fraction: f.overall.dominant_value_fraction,
    }));

  const topLabelCorrelations = featureEntries
    .filter((f) => f.corr_with_label !== null)
    .map((f) => ({
      feature_name: f.feature_name,
      group: f.group,
      corr_with_label: f.corr_with_label!,
      abs_corr: Math.abs(f.corr_with_label!),
    }))
    .sort((a, b) => b.abs_corr - a.abs_corr);

  // Full feature correlation matrix & collinearity pairs
  const fNames = cols.all_predictors;
  const corrMatrixValues: (number | null)[][] = [];
  const corrPairCounts: number[][] = [];
  const highCollinearityPairs: FeatureCorrelationPair[] = [];

  for (let i = 0; i < fNames.length; i++) {
    const rowVals: (number | null)[] = [];
    const rowCounts: number[] = [];
    const vecI = featureVectors.get(fNames[i])!;
    for (let j = 0; j < fNames.length; j++) {
      if (i === j) {
        const nonNullCount = vecI.filter((v) => v !== null).length;
        rowVals.push(nonNullCount >= 2 ? 1.0 : null);
        rowCounts.push(nonNullCount);
      } else {
        const vecJ = featureVectors.get(fNames[j])!;
        const c = computePearsonCorrelation(vecI, vecJ);
        rowVals.push(c.r);
        rowCounts.push(c.n);
        if (j > i && c.r !== null && Math.abs(c.r) >= 0.8) {
          highCollinearityPairs.push({
            feature_a: fNames[i],
            feature_b: fNames[j],
            pearson_r: c.r,
            abs_r: Math.abs(c.r),
            pair_count: c.n,
          });
        }
      }
    }
    corrMatrixValues.push(rowVals);
    corrPairCounts.push(rowCounts);
  }
  highCollinearityPairs.sort((a, b) => b.abs_r - a.abs_r);

  // Saturation Analysis: Summary-level + Unit-level transitions
  const summaryMismatch = [
    'R_mismatch_mean',
    'R_mismatch_median',
    'R_mismatch_q90',
    'R_mismatch_max',
  ].map((fname) => summarizeSaturationMetric(analyzedRecords, fname, [0.9, 0.95, 0.99]));

  const summaryComposite = [
    'R_composite_mean',
    'R_composite_median',
    'R_composite_q90',
    'R_composite_max',
  ].map((fname) => summarizeSaturationMetric(analyzedRecords, fname, [1.9, 1.95, 1.99]));

  let totalTransitions = 0;
  let oppSignCount = 0;
  let oppSignNear1Count = 0;
  const sameSignRVals: number[] = [];
  const oppSignRVals: number[] = [];
  let unitRGe090 = 0;
  let unitRGe095 = 0;
  let unitRGe099 = 0;
  let unitDirConflictActive = 0;
  let unitCompCount = 0;
  let unitCompGe190 = 0;
  let unitCompGe195 = 0;
  let unitCompGe199 = 0;

  let threeUnitTotal = 0;
  let threeUnitExactPmOne = 0;

  const twoObsConstantMag = 1 / 1.4826; // Exact normalized magnitude when n=2: (x - med)/(1.4826 * mad) = ±1/1.4826 ≈ ±0.67449

  for (const r of analyzedRecords) {
    const dyn = r.features.unit_dynamics || [];
    const validUS = dyn
      .map((d) => d.U_semantic)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (r.features.unit_count === 3) {
      threeUnitTotal++;
      if (
        validUS.length === 2 &&
        validUS.every(
          (v) =>
            Math.abs(Math.abs(v) - twoObsConstantMag) < 1e-4 ||
            Math.abs(Math.abs(v) - 1.0) < 1e-4
        ) &&
        validUS[0] * validUS[1] < 0
      ) {
        threeUnitExactPmOne++;
      }
    }

    for (const d of dyn) {
      if (
        typeof d.U_semantic === 'number' &&
        Number.isFinite(d.U_semantic) &&
        typeof d.U_structural === 'number' &&
        Number.isFinite(d.U_structural) &&
        typeof d.R_mismatch === 'number' &&
        Number.isFinite(d.R_mismatch)
      ) {
        totalTransitions++;
        const isOpposite =
          (d.U_semantic > 0 && d.U_structural < 0) || (d.U_semantic < 0 && d.U_structural > 0);
        if (isOpposite) {
          oppSignCount++;
          oppSignRVals.push(d.R_mismatch);
          if (d.R_mismatch >= 0.99) oppSignNear1Count++;
        } else {
          sameSignRVals.push(d.R_mismatch);
        }

        if (d.R_mismatch >= 0.9) unitRGe090++;
        if (d.R_mismatch >= 0.95) unitRGe095++;
        if (d.R_mismatch >= 0.99) unitRGe099++;
        if (d.R_directional_conflict === 1) unitDirConflictActive++;

        if (typeof d.R_composite === 'number' && Number.isFinite(d.R_composite)) {
          unitCompCount++;
          if (d.R_composite >= 1.9) unitCompGe190++;
          if (d.R_composite >= 1.95) unitCompGe195++;
          if (d.R_composite >= 1.99) unitCompGe199++;
        }
      }
    }
  }

  // Short-response diversity table across sentence buckets
  const shortResponseBuckets: ShortResponseDiversityRow[] = SENTENCE_BUCKETS.map((bucketLabel) => {
    const recs = bucketRecordsMap.get(bucketLabel) || [];
    const misMed = computeDescriptiveStats(
      recs.map((r) => getFeatureValue(r, 'R_mismatch_median')),
      recs.length
    );
    const dirRate = computeDescriptiveStats(
      recs.map((r) => getFeatureValue(r, 'R_directional_conflict_rate')),
      recs.length
    );
    const compMed = computeDescriptiveStats(
      recs.map((r) => getFeatureValue(r, 'R_composite_median')),
      recs.length
    );

    const misVals = recs
      .map((r) => getFeatureValue(r, 'R_mismatch_median'))
      .filter((v): v is number => v !== null);
    const compVals = recs
      .map((r) => getFeatureValue(r, 'R_composite_median'))
      .filter((v): v is number => v !== null);

    let pmOneCount = 0;
    let validSemRecs = 0;
    for (const r of recs) {
      const validUS = (r.features.unit_dynamics || [])
        .map((d) => d.U_semantic)
        .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
      if (validUS.length >= 2) {
        validSemRecs++;
        if (
          validUS.every(
            (v) =>
              Math.abs(Math.abs(v) - twoObsConstantMag) < 1e-4 ||
              Math.abs(Math.abs(v) - 1.0) < 1e-4
          )
        ) {
          pmOneCount++;
        }
      }
    }

    return {
      bucket_label: bucketLabel,
      sample_count: recs.length,
      eligible_count: recs.filter((r) => r.eligibility.active_config_eligible).length,
      h1_count: recs.filter((r) => r.target_label === 1).length,
      h0_count: recs.filter((r) => r.target_label === 0).length,
      r_mismatch_median_unique_count: misMed.unique_count,
      r_mismatch_median_near_1_pct:
        misVals.length > 0
          ? roundNum((misVals.filter((v) => v >= 0.95).length / misVals.length) * 100, 2)
          : null,
      r_directional_conflict_rate_unique_count: dirRate.unique_count,
      r_composite_median_unique_count: compMed.unique_count,
      r_composite_median_near_2_pct:
        compVals.length > 0
          ? roundNum((compVals.filter((v) => v >= 1.95).length / compVals.length) * 100, 2)
          : null,
      r_mismatch_median_std: misMed.std,
      r_composite_median_std: compMed.std,
      exactly_pm_one_u_s_fraction:
        validSemRecs > 0 ? roundNum(pmOneCount / validSemRecs, 4) : null,
    };
  }).filter((row) => row.sample_count > 0);

  // Build empirical findings summary directly from computed metrics
  const misMaxSat = summaryMismatch.find((s) => s.feature_name === 'R_mismatch_max');
  const misMedSat = summaryMismatch.find((s) => s.feature_name === 'R_mismatch_median');
  const compMaxSat = summaryComposite.find((s) => s.feature_name === 'R_composite_max');
  const oppPct =
    totalTransitions > 0
      ? ((oppSignCount / totalTransitions) * 100).toFixed(1)
      : '0.0';
  const findings: string[] = [];

  if (misMedSat && misMaxSat) {
    findings.push(
      `R_mismatch_max >= 0.95 occurs in ${misMaxSat.threshold_mid_pct ?? 0}% (${misMaxSat.threshold_mid_count}/${misMaxSat.valid_count}) of evaluable samples; R_mismatch_median >= 0.95 occurs in ${misMedSat.threshold_mid_pct ?? 0}% (${misMedSat.threshold_mid_count}/${misMedSat.valid_count}).`
    );
  }
  if (compMaxSat) {
    findings.push(
      `R_composite_max >= 1.95 (near upper bound 1 + λ = ${1 + lambdaVal}) occurs in ${compMaxSat.threshold_mid_pct ?? 0}% (${compMaxSat.threshold_mid_count}/${compMaxSat.valid_count}) of samples.`
    );
  }
  findings.push(
    `Across ${totalTransitions} unit transitions, ${oppPct}% (${oppSignCount}/${totalTransitions}) exhibit opposite signs between U_S and U_T, forcing |u_S - u_T|/(|u_S|+|u_T|+ε) ≈ 1.0 (${oppSignNear1Count}/${oppSignCount} opposite-sign transitions have R_value >= 0.99).`
  );
  if (threeUnitTotal > 0) {
    findings.push(
      `On 3-sentence responses (which have only 2 semantic transitions S_1, S_2), Median/MAD forces U_S ∈ {-1/1.4826, +1/1.4826} (≈ ±0.6745) in ${threeUnitExactPmOne}/${threeUnitTotal} cases, collapsing semantic transition diversity.`
    );
  }
  if (nearConstantFeatures.length > 0) {
    findings.push(
      `Detected ${nearConstantFeatures.length} near-constant feature(s): ${nearConstantFeatures.map((f) => f.feature_name).join(', ')}.`
    );
  }

  const trainOnlyTransformed = allRecords.filter((r) => r.split_assignment === 'train');
  const pruningReport =
    trainOnlyTransformed.length > 0
      ? fitTrainingFeaturePruningPolicy(trainOnlyTransformed, versionId, configId)
      : null;

  let baselineComparison: FeatureDiagnosticsReport['baseline_comparison_rv1'] = null;
  if (versionId !== 'rv1' && !skipBaselineComparison) {
    const rv1Report = computeFeatureDiagnostics({
      records: rawInputRecords,
      job,
      eligibleOnly,
      versionId: 'rv1',
      skipBaselineComparison: true,
    });

    const compareCols = [
      'R_mismatch_mean',
      'R_mismatch_median',
      'R_mismatch_q90',
      'R_mismatch_max',
      'R_directional_conflict_mean',
      'R_directional_conflict_q90',
      'R_composite_mean',
      'R_composite_median',
      'R_composite_q90',
      'R_composite_max',
    ];
    const rv1ByFeat = new Map(rv1Report.features.map((f) => [f.feature_name, f]));
    const candByFeat = new Map(featureEntries.map((f) => [f.feature_name, f]));

    const featureComparisons: VersionComparisonMetricRow[] = compareCols.map((fname) => {
      const f1 = rv1ByFeat.get(fname);
      const fc = candByFeat.get(fname);
      const isComp = fname.startsWith('R_composite_');
      const threshold = isComp ? 1.95 : 0.95;

      const rv1Vals = rv1Report.cohort_summary.analyzed_records > 0
        ? (eligibleOnly ? rawInputRecords.filter((r) => r.eligibility.active_config_eligible) : rawInputRecords)
            .map((r) => getFeatureValue(r, fname))
            .filter((v): v is number => v !== null)
        : [];
      const candVals = analyzedRecords
        .map((r) => getFeatureValue(r, fname))
        .filter((v): v is number => v !== null);

      return {
        feature_name: fname,
        rv1_count: f1?.overall.count ?? 0,
        candidate_count: fc?.overall.count ?? 0,
        rv1_mean: f1?.overall.mean ?? null,
        candidate_mean: fc?.overall.mean ?? null,
        rv1_std: f1?.overall.std ?? null,
        candidate_std: fc?.overall.std ?? null,
        rv1_unique_count: f1?.overall.unique_count ?? 0,
        candidate_unique_count: fc?.overall.unique_count ?? 0,
        rv1_near_bound_pct:
          rv1Vals.length > 0
            ? roundNum((rv1Vals.filter((v) => v >= threshold).length / rv1Vals.length) * 100, 2)
            : null,
        candidate_near_bound_pct:
          candVals.length > 0
            ? roundNum((candVals.filter((v) => v >= threshold).length / candVals.length) * 100, 2)
            : null,
        rv1_corr_with_label: f1?.corr_with_label ?? null,
        candidate_corr_with_label: fc?.corr_with_label ?? null,
      };
    });

    baselineComparison = {
      compared_against_version: 'rv1',
      matched_eligible_count: Math.min(rv1Report.cohort_summary.eligible_records, eligibleRecordsCount),
      unit_opp_sign_saturation_pct_rv1:
        rv1Report.saturation_analysis.unit_level_transitions.opposite_sign_with_r_value_ge_0_99_pct,
      unit_opp_sign_saturation_pct_candidate:
        oppSignCount > 0 ? roundNum((oppSignNear1Count / oppSignCount) * 100, 2) : null,
      unit_r_val_ge_0_95_pct_rv1: rv1Report.saturation_analysis.unit_level_transitions.unit_r_value_ge_0_95_pct,
      unit_r_val_ge_0_95_pct_candidate:
        totalTransitions > 0 ? roundNum((unitRGe095 / totalTransitions) * 100, 2) : null,
      three_unit_pm_one_count_rv1: rv1Report.short_response_analysis.three_unit_exact_pm_one_u_s_count,
      three_unit_pm_one_count_candidate: threeUnitExactPmOne,
      feature_comparisons: featureComparisons,
    };
  }

  return {
    diagnostics_schema_version: 'phase6.3b-diagnostics-v1',
    generated_at: new Date().toISOString(),
    job_id: job?.job_id || first?.job_id || 'unknown_job',
    dataset_id: job?.dataset_id || first?.dataset_id || 'unknown_dataset',
    dataset_name: job?.dataset_name || first?.dataset_id || 'Unknown Dataset',
    feature_config_id: configId,
    relational_version: versionSpec,
    relational_lambda: lambdaVal,
    embedding_model: job?.embedding_model || first?.embedding_model || 'unknown',
    eligible_only_filter: eligibleOnly,
    cohort_summary: {
      total_persisted_records: allRecords.length,
      analyzed_records: analyzedRecords.length,
      eligible_records: eligibleRecordsCount,
      ineligible_records: allRecords.length - eligibleRecordsCount,
      exclusion_reasons: exclusionReasons,
      label_counts: labelCounts,
      split_counts: splitCounts,
      word_count_stats: computeDescriptiveStats(wordCounts, analyzedRecords.length),
      sentence_count_stats: computeDescriptiveStats(sentenceCounts, analyzedRecords.length),
    },
    normalization_diagnostics: normCounts,
    training_reference_info: trainRefArtifact,
    pruning_report: pruningReport,
    baseline_comparison_rv1: baselineComparison,
    sentence_count_histogram: sentenceHistogram,
    features: featureEntries,
    near_constant_features: nearConstantFeatures,
    top_label_correlations: topLabelCorrelations,
    saturation_analysis: {
      summary_level_mismatch: summaryMismatch,
      summary_level_composite: summaryComposite,
      unit_level_transitions: {
        total_valid_st_transitions: totalTransitions,
        opposite_sign_u_s_u_t_count: oppSignCount,
        opposite_sign_u_s_u_t_pct:
          totalTransitions > 0 ? roundNum((oppSignCount / totalTransitions) * 100, 2) : null,
        opposite_sign_with_r_value_ge_0_99_count: oppSignNear1Count,
        opposite_sign_with_r_value_ge_0_99_pct:
          oppSignCount > 0 ? roundNum((oppSignNear1Count / oppSignCount) * 100, 2) : null,
        same_sign_r_value_mean:
          sameSignRVals.length > 0
            ? roundNum(sameSignRVals.reduce((a, b) => a + b, 0) / sameSignRVals.length, 4)
            : null,
        opposite_sign_r_value_mean:
          oppSignRVals.length > 0
            ? roundNum(oppSignRVals.reduce((a, b) => a + b, 0) / oppSignRVals.length, 4)
            : null,
        unit_r_value_ge_0_90_pct:
          totalTransitions > 0 ? roundNum((unitRGe090 / totalTransitions) * 100, 2) : null,
        unit_r_value_ge_0_95_pct:
          totalTransitions > 0 ? roundNum((unitRGe095 / totalTransitions) * 100, 2) : null,
        unit_r_value_ge_0_99_pct:
          totalTransitions > 0 ? roundNum((unitRGe099 / totalTransitions) * 100, 2) : null,
        unit_directional_conflict_rate_pct:
          totalTransitions > 0
            ? roundNum((unitDirConflictActive / totalTransitions) * 100, 2)
            : null,
        unit_r_composite_ge_1_90_pct:
          unitCompCount > 0 ? roundNum((unitCompGe190 / unitCompCount) * 100, 2) : null,
        unit_r_composite_ge_1_95_pct:
          unitCompCount > 0 ? roundNum((unitCompGe195 / unitCompCount) * 100, 2) : null,
        unit_r_composite_ge_1_99_pct:
          unitCompCount > 0 ? roundNum((unitCompGe199 / unitCompCount) * 100, 2) : null,
      },
    },
    short_response_analysis: {
      sentence_buckets: shortResponseBuckets,
      three_unit_two_transition_degenerate_count: threeUnitTotal,
      three_unit_exact_pm_one_u_s_count: threeUnitExactPmOne,
    },
    correlation_matrix: {
      feature_names: fNames,
      values: corrMatrixValues,
      pair_counts: corrPairCounts,
    },
    high_collinearity_pairs: highCollinearityPairs,
    empirical_findings_summary: findings,
  };
}
