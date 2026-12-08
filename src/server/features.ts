/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 3, 5.1, 5.2 & 6.0: Relational Feature Pipeline & Statistical Core
 * Implements robust within-response normalization, order-insensitive marginal summaries (B),
 * order-sensitive cross-signal relational features (R) including composite R_t = R_value(t) + lambda * R_direction(t),
 * strict missing-signal preservation, and degenerate normalization safeguards.
 */

import { UnitSignals } from './types.ts';

export const EPSILON = 1e-8;
export const MIN_OBSERVATIONS_FOR_NORMALIZATION = 2;
export const DEFAULT_RELATIONAL_LAMBDA = 1.0;

export type FeatureConfigurationId = 'sct' | 'st';

export type NormalizationStatus =
  | 'VALID'
  | 'MISSING_SOURCE'
  | 'INSUFFICIENT_OBSERVATIONS'
  | 'DEGENERATE_SCALE_ZERO_MAD'
  | 'INVALID_INPUT';

export interface NormalizationResult {
  values: (number | null)[];
  status: NormalizationStatus;
  status_reason: string;
  valid_count: number;
  median: number | null;
  mad: number | null;
}

export interface SignalNormalizationSummary {
  signal_name: 'semantic' | 'confidence' | 'structural';
  status: NormalizationStatus;
  status_reason: string;
  valid_source_count: number;
  median: number | null;
  mad: number | null;
}

export interface NormalizationStatusReport {
  semantic: SignalNormalizationSummary;
  confidence: SignalNormalizationSummary;
  structural: SignalNormalizationSummary;
}

/**
 * Calculates sample median of a numeric array.
 */
export function median(arr: number[]): number {
  if (arr.length === 0) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) {
    return (sorted[mid - 1] + sorted[mid]) / 2;
  }
  return sorted[mid];
}

/**
 * Calculates Median Absolute Deviation (MAD): median(|x_i - median(x)|).
 */
export function mad(arr: number[]): number {
  if (arr.length === 0) return 0;
  const med = median(arr);
  const diffs = arr.map((x) => Math.abs(x - med));
  return median(diffs);
}

/**
 * Calculates quantile value in [0, 1].
 */
export function quantile(arr: number[], q: number): number {
  if (arr.length === 0) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

/**
 * Robustly normalizes an array of values using within-response Median and MAD.
 *
 * EXACT NORMALIZATION POLICY:
 * - If any non-null/non-undefined element is non-finite (NaN, Infinity, non-number): 'INVALID_INPUT', values all null.
 * - If valid_count === 0: 'MISSING_SOURCE', values all null.
 * - If valid_count < 2: 'INSUFFICIENT_OBSERVATIONS', values all null.
 * - If valid_count >= 2 and MAD <= EPSILON: 'DEGENERATE_SCALE_ZERO_MAD', values all null.
 * - If valid_count >= 2 and MAD > EPSILON: 'VALID', values normalized via (x - median) / (1.4826 * MAD + EPSILON).
 */
export function robustNormalizeDetailed(values: (number | null)[]): NormalizationResult {
  const hasInvalidElement = values.some(
    (v) => v !== null && v !== undefined && (typeof v !== 'number' || !Number.isFinite(v))
  );

  if (hasInvalidElement) {
    return {
      values: values.map(() => null),
      status: 'INVALID_INPUT',
      status_reason: 'Input sequence contains non-finite numeric values (NaN or Infinity).',
      valid_count: 0,
      median: null,
      mad: null,
    };
  }

  const valid = values.filter((v): v is number => v !== null && v !== undefined);

  if (valid.length === 0) {
    return {
      values: values.map(() => null),
      status: 'MISSING_SOURCE',
      status_reason: 'No valid source observations available for within-response normalization.',
      valid_count: 0,
      median: null,
      mad: null,
    };
  }

  if (valid.length < MIN_OBSERVATIONS_FOR_NORMALIZATION) {
    return {
      values: values.map(() => null),
      status: 'INSUFFICIENT_OBSERVATIONS',
      status_reason: `Insufficient valid observations (n=${valid.length}); minimum n=${MIN_OBSERVATIONS_FOR_NORMALIZATION} required for within-response scale estimation.`,
      valid_count: valid.length,
      median: valid[0],
      mad: 0.0,
    };
  }

  const med = median(valid);
  const m = mad(valid);

  if (m <= EPSILON) {
    return {
      values: values.map(() => null),
      status: 'DEGENERATE_SCALE_ZERO_MAD',
      status_reason: `Degenerate constant signal: Median Absolute Deviation (MAD=${m.toExponential(2)}) is zero or below numerical tolerance (${EPSILON}); within-response variance is undefined.`,
      valid_count: valid.length,
      median: med,
      mad: m,
    };
  }

  const scale = 1.4826 * m + EPSILON;
  const normalizedValues = values.map((x) => {
    if (x === null || x === undefined) return null;
    return (x - med) / scale;
  });

  return {
    values: normalizedValues,
    status: 'VALID',
    status_reason: 'Valid robust within-response normalization via Median and MAD.',
    valid_count: valid.length,
    median: med,
    mad: m,
  };
}

/**
 * Backward-compatible helper returning normalized values array directly.
 */
export function robustNormalize(values: (number | null)[]): (number | null)[] {
  return robustNormalizeDetailed(values).values;
}

/**
 * Pairwise relative mismatch distance:
 * d(a, b) = |a - b| / (|a| + |b| + eps) in [0, 1].
 */
export function relativeDistance(a: number, b: number): number {
  const diff = Math.abs(a - b);
  const sum = Math.abs(a) + Math.abs(b) + EPSILON;
  return diff / sum;
}

export interface MarginalFeaturesB {
  // S marginals (evaluated strictly on valid transitions t >= 1)
  B_semantic_mean: number | null;
  B_semantic_std: number | null;
  B_semantic_q90: number | null;
  B_semantic_min: number | null;
  B_semantic_max: number | null;
  valid_semantic_transitions: number;

  // C marginals (strictly null if confidence is unavailable)
  B_confidence_mean: number | null;
  B_confidence_std: number | null;
  B_confidence_q90: number | null;
  B_confidence_min: number | null;
  B_confidence_max: number | null;
  B_confidence_low_unit_rate: number | null;
  valid_confidence_units: number;

  // T marginals (strictly null if structural signal was omitted/missing)
  B_structural_mean: number | null;
  B_structural_std: number | null;
  B_structural_q90: number | null;
  B_structural_min: number | null;
  B_structural_max: number | null;
  valid_structural_units: number;
}

export interface RelationalFeaturesR {
  // Value mismatch across normalized signals R_value(t)
  R_mismatch_mean: number | null;
  R_mismatch_median: number | null;
  R_mismatch_q90: number | null;
  R_mismatch_max: number | null;
  valid_mismatch_units: number;
  total_evaluable_units: number;
  mismatch_status: 'VALID' | 'INSUFFICIENT_VALID_PAIRS' | 'CONFIG_UNAVAILABLE';
  mismatch_status_reason: string;

  // Directional conflict across adjacent valid transitions R_direction(t)
  R_directional_conflict_mean: number | null;
  R_directional_conflict_q90: number | null;
  R_directional_conflict_rate: number | null;
  valid_conflict_transitions: number;
  total_evaluable_transitions: number;
  conflict_status: 'VALID' | 'INSUFFICIENT_VALID_TRANSITIONS' | 'CONFIG_UNAVAILABLE';
  conflict_status_reason: string;

  // Relational Composite: R_t = R_value(t) + lambda * R_direction(t)
  // Boundary: strictly null at t=0 and t=1 (where R_direction(1) is undefined), or when either component is null.
  lambda: number;
  R_composite_mean: number | null;
  R_composite_median: number | null;
  R_composite_q90: number | null;
  R_composite_max: number | null;
  valid_composite_units: number;
  composite_status: 'VALID' | 'INSUFFICIENT_VALID_COMPOSITES';
  composite_status_reason: string;

  // High-confidence conflict concentration (null when confidence unavailable or ST config)
  R_high_conflict_rate: number | null;
  valid_high_conflict_units: number;
  high_conflict_status: 'VALID' | 'CONFIDENCE_UNAVAILABLE' | 'INSUFFICIENT_NORMALIZATION';
  high_conflict_status_reason: string;

  // Overall relational feature validity
  relational_available: boolean;
  relational_status_reason: string;
}

export interface UnitRelationalDynamics {
  unit_index: number;
  raw_semantic: number | null;
  raw_confidence: number | null;
  raw_structural: number | null;
  U_semantic: number | null;
  U_confidence: number | null;
  U_structural: number | null;
  U_semantic_status: NormalizationStatus;
  U_confidence_status: NormalizationStatus;
  U_structural_status: NormalizationStatus;
  R_mismatch: number | null;
  R_mismatch_status: string;
  R_directional_conflict: number | null;
  R_composite: number | null; // R_value(t) + lambda * R_direction(t), null when either component is null
  R_composite_status: string;
  is_high_conf_conflict: boolean | null;
  contributing_signals: string; // 'S-T', 'S-C-T', or 'none'
}

export interface FeatureExtractionOutput {
  sample_id: string;
  schema_version: string;
  config_id: FeatureConfigurationId;
  config_description: string;
  relational_lambda: number;
  unit_count: number;
  confidence_available: boolean;
  confidence_unavailable_reason: string | null;
  normalization_status: NormalizationStatusReport;
  B: MarginalFeaturesB;
  R: RelationalFeaturesR;
  unit_dynamics: UnitRelationalDynamics[];
  warnings: string[];
}

function mean(arr: number[]): number {
  if (arr.length === 0) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function std(arr: number[]): number {
  if (arr.length <= 1) return 0;
  const m = mean(arr);
  const variance = arr.reduce((acc, x) => acc + Math.pow(x - m, 2), 0) / arr.length;
  return Math.sqrt(variance);
}

/**
 * Extracts B (order-insensitive marginals) and R (order-sensitive relational features,
 * including composite R_t = R_value(t) + lambda * R_direction(t)) from unit signals.
 */
export function extractSampleFeatures(
  sampleId: string,
  units: UnitSignals[],
  options?: {
    preferred_config?: FeatureConfigurationId;
    lambda?: number;
  }
): FeatureExtractionOutput {
  const warnings: string[] = [];
  const lambda =
    typeof options?.lambda === 'number' && Number.isFinite(options.lambda) && options.lambda >= 0
      ? options.lambda
      : DEFAULT_RELATIONAL_LAMBDA;

  if (options?.lambda !== undefined && options.lambda !== lambda) {
    warnings.push(`Invalid lambda (${String(options.lambda)}) ignored; using default lambda=${DEFAULT_RELATIONAL_LAMBDA}.`);
  }

  if (units.length === 0) {
    warnings.push('Zero units provided; returning empty feature representation.');
    return {
      sample_id: sampleId,
      schema_version: '1.3.0',
      config_id: 'st',
      config_description: 'Confidence-Free Configuration (Zero Units)',
      relational_lambda: lambda,
      unit_count: 0,
      confidence_available: false,
      confidence_unavailable_reason: 'No response units provided.',
      normalization_status: {
        semantic: {
          signal_name: 'semantic',
          status: 'MISSING_SOURCE',
          status_reason: 'Zero units provided.',
          valid_source_count: 0,
          median: null,
          mad: null,
        },
        confidence: {
          signal_name: 'confidence',
          status: 'MISSING_SOURCE',
          status_reason: 'Zero units provided.',
          valid_source_count: 0,
          median: null,
          mad: null,
        },
        structural: {
          signal_name: 'structural',
          status: 'MISSING_SOURCE',
          status_reason: 'Zero units provided.',
          valid_source_count: 0,
          median: null,
          mad: null,
        },
      },
      B: {
        B_semantic_mean: null, B_semantic_std: null, B_semantic_q90: null, B_semantic_min: null, B_semantic_max: null,
        valid_semantic_transitions: 0,
        B_confidence_mean: null, B_confidence_std: null, B_confidence_q90: null, B_confidence_min: null, B_confidence_max: null,
        B_confidence_low_unit_rate: null,
        valid_confidence_units: 0,
        B_structural_mean: null, B_structural_std: null, B_structural_q90: null, B_structural_min: null, B_structural_max: null,
        valid_structural_units: 0,
      },
      R: {
        R_mismatch_mean: null, R_mismatch_median: null, R_mismatch_q90: null, R_mismatch_max: null,
        valid_mismatch_units: 0,
        total_evaluable_units: 0,
        mismatch_status: 'INSUFFICIENT_VALID_PAIRS',
        mismatch_status_reason: 'Zero units provided.',
        R_directional_conflict_mean: null, R_directional_conflict_q90: null, R_directional_conflict_rate: null,
        valid_conflict_transitions: 0,
        total_evaluable_transitions: 0,
        conflict_status: 'INSUFFICIENT_VALID_TRANSITIONS',
        conflict_status_reason: 'Zero units provided.',
        lambda,
        R_composite_mean: null, R_composite_median: null, R_composite_q90: null, R_composite_max: null,
        valid_composite_units: 0,
        composite_status: 'INSUFFICIENT_VALID_COMPOSITES',
        composite_status_reason: 'Zero units provided.',
        R_high_conflict_rate: null,
        valid_high_conflict_units: 0,
        high_conflict_status: 'CONFIDENCE_UNAVAILABLE',
        high_conflict_status_reason: 'Zero units provided.',
        relational_available: false,
        relational_status_reason: 'Zero units provided.',
      },
      unit_dynamics: [],
      warnings,
    };
  }

  // 1. Semantic Signal: S_t is null at t=0 (or missing if semantic extraction omitted/failed)
  const rawS: (number | null)[] = units.map((u) => {
    if (u.semantic && u.semantic.displacement !== null && u.semantic.displacement !== undefined) {
      return u.semantic.displacement;
    }
    return null;
  });
  const validS = rawS.filter((s): s is number => typeof s === 'number' && Number.isFinite(s));

  // 2. Confidence Signal: Check if genuine finite token logprobs exist
  const hasConfidence = units.some(
    (u) =>
      u.confidence?.confidence_available &&
      typeof u.confidence?.confidence_score === 'number' &&
      Number.isFinite(u.confidence.confidence_score)
  );
  const rawC: (number | null)[] = units.map((u) => {
    if (
      hasConfidence &&
      u.confidence?.confidence_available &&
      u.confidence.confidence_score !== null &&
      u.confidence.confidence_score !== undefined
    ) {
      return u.confidence.confidence_score;
    }
    return null;
  });
  const validC = rawC.filter((c): c is number => typeof c === 'number' && Number.isFinite(c));

  const confidenceUnavailableReason = hasConfidence
    ? null
    : units[0]?.confidence?.unavailable_reason || 'Token log-probabilities unavailable from target generation API.';

  // 3. Structural Signal: preserve null if structural signal was omitted/missing (never fabricate 0.0)
  const rawT: (number | null)[] = units.map((u) => {
    if (u.structural && u.structural.raw_metric_composite !== null && u.structural.raw_metric_composite !== undefined) {
      return u.structural.raw_metric_composite;
    }
    return null;
  });
  const validT = rawT.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));

  // Determine Configuration: 'sct' or 'st'
  let configId: FeatureConfigurationId = hasConfidence ? 'sct' : 'st';
  if (options?.preferred_config === 'sct' && !hasConfidence) {
    warnings.push(
      'Full three-signal configuration (SCT) requested, but confidence signal is missing. Enforcing Confidence-Free (ST) configuration.'
    );
    configId = 'st';
  } else if (options?.preferred_config === 'st') {
    configId = 'st';
  }

  const configDescription =
    configId === 'sct'
      ? 'Full Three-Signal Configuration (S, C, T)'
      : 'Confidence-Free Configuration (S, T only). Note: Does not test original three-signal hypothesis I(H; R | B) > 0.';

  if (!hasConfidence) {
    warnings.push(
      'Confidence is unavailable for this response. Confidence marginals and high-confidence mismatch indicators are strictly disabled.'
    );
  }
  if (validT.length === 0) {
    warnings.push('Structural signal is unavailable for this response. Structural marginals and relational features are disabled.');
  }

  // ==========================================
  // Marginal Features B (Order-Insensitive)
  // ==========================================
  const B: MarginalFeaturesB = {
    B_semantic_mean: validS.length > 0 ? parseFloat(mean(validS).toFixed(4)) : null,
    B_semantic_std: validS.length > 1 ? parseFloat(std(validS).toFixed(4)) : validS.length === 1 ? 0.0 : null,
    B_semantic_q90: validS.length > 0 ? parseFloat(quantile(validS, 0.9).toFixed(4)) : null,
    B_semantic_min: validS.length > 0 ? parseFloat(Math.min(...validS).toFixed(4)) : null,
    B_semantic_max: validS.length > 0 ? parseFloat(Math.max(...validS).toFixed(4)) : null,
    valid_semantic_transitions: validS.length,

    B_confidence_mean: validC.length > 0 ? parseFloat(mean(validC).toFixed(4)) : null,
    B_confidence_std: validC.length > 1 ? parseFloat(std(validC).toFixed(4)) : validC.length === 1 ? 0.0 : null,
    B_confidence_q90: validC.length > 0 ? parseFloat(quantile(validC, 0.9).toFixed(4)) : null,
    B_confidence_min: validC.length > 0 ? parseFloat(Math.min(...validC).toFixed(4)) : null,
    B_confidence_max: validC.length > 0 ? parseFloat(Math.max(...validC).toFixed(4)) : null,
    B_confidence_low_unit_rate: validC.length > 0
      ? parseFloat((validC.filter((c) => c < quantile(validC, 0.2)).length / validC.length).toFixed(4))
      : null,
    valid_confidence_units: validC.length,

    B_structural_mean: validT.length > 0 ? parseFloat(mean(validT).toFixed(4)) : null,
    B_structural_std: validT.length > 1 ? parseFloat(std(validT).toFixed(4)) : validT.length === 1 ? 0.0 : null,
    B_structural_q90: validT.length > 0 ? parseFloat(quantile(validT, 0.9).toFixed(4)) : null,
    B_structural_min: validT.length > 0 ? parseFloat(Math.min(...validT).toFixed(4)) : null,
    B_structural_max: validT.length > 0 ? parseFloat(Math.max(...validT).toFixed(4)) : null,
    valid_structural_units: validT.length,
  };

  // ==========================================
  // Robust Normalization U_t^X
  // ==========================================
  const normS = robustNormalizeDetailed(rawS);
  const normC: NormalizationResult = hasConfidence
    ? robustNormalizeDetailed(rawC)
    : {
        values: units.map(() => null),
        status: 'MISSING_SOURCE',
        status_reason: confidenceUnavailableReason || 'Confidence unavailable.',
        valid_count: 0,
        median: null,
        mad: null,
      };
  const normT = robustNormalizeDetailed(rawT);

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

  if (normS.status !== 'VALID') {
    warnings.push(`Semantic normalization unavailable (${normS.status}): ${normS.status_reason}`);
  }
  if (normT.status !== 'VALID') {
    warnings.push(`Structural normalization unavailable (${normT.status}): ${normT.status_reason}`);
  }
  if (configId === 'sct' && normC.status !== 'VALID') {
    warnings.push(`Confidence normalization unavailable (${normC.status}): ${normC.status_reason}`);
  }

  const U_S = normS.values;
  const U_C = normC.values;
  const U_T = normT.values;

  // ==========================================
  // Relational Dynamics R (Value Mismatch)
  // ==========================================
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
        const dSC = relativeDistance(s, c);
        const dCT = relativeDistance(c, tr);
        const dTS = relativeDistance(tr, s);
        mVal = parseFloat(((dSC + dCT + dTS) / 3.0).toFixed(4));
        contributingSignals = 'S-C-T';
        validMismatches.push(mVal);
      } else {
        mismatchUnitStatus = !hasConfidence
          ? 'MISSING_CONFIDENCE'
          : normS.status !== 'VALID'
          ? `INSUFFICIENT_SEMANTIC_NORMALIZATION (${normS.status})`
          : normC.status !== 'VALID'
          ? `INSUFFICIENT_CONFIDENCE_NORMALIZATION (${normC.status})`
          : normT.status !== 'VALID'
          ? `INSUFFICIENT_STRUCTURAL_NORMALIZATION (${normT.status})`
          : 'INSUFFICIENT_NORMALIZATION';
      }
    } else {
      if (s !== null && tr !== null) {
        mVal = parseFloat(relativeDistance(s, tr).toFixed(4));
        contributingSignals = 'S-T';
        validMismatches.push(mVal);
      } else {
        mismatchUnitStatus =
          normS.status !== 'VALID'
            ? `INSUFFICIENT_SEMANTIC_NORMALIZATION (${normS.status})`
            : normT.status !== 'VALID'
            ? `INSUFFICIENT_STRUCTURAL_NORMALIZATION (${normT.status})`
            : 'UNAVAILABLE_PAIR';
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

  // ==========================================
  // Directional Conflicts R_direction(t)
  // ==========================================
  const validConflicts: number[] = [];
  const evaluableTransitions = Math.max(0, units.length - 1);

  if (units.length <= 1) {
    warnings.push('Single-unit response: directional conflict is undefined (insufficient transitions).');
  } else if (units.length === 2) {
    warnings.push(
      'Two-unit response: only 1 semantic transition exists (t=1). Directional comparison requires consecutive transitions (t >= 2); directional conflict is strictly undefined.'
    );
  } else {
    for (let t = 1; t < units.length; t++) {
      if (configId === 'sct') {
        const s_curr = U_S[t];
        const s_prev = U_S[t - 1];
        const c_curr = U_C[t];
        const c_prev = U_C[t - 1];
        const t_curr = U_T[t];
        const t_prev = U_T[t - 1];

        if (
          s_curr !== null && s_prev !== null &&
          c_curr !== null && c_prev !== null &&
          t_curr !== null && t_prev !== null
        ) {
          const ds = s_curr - s_prev;
          const dc = c_curr - c_prev;
          const dt = t_curr - t_prev;

          let cCount = 0;
          if (ds * dc < 0) cCount++;
          if (dc * dt < 0) cCount++;
          if (dt * ds < 0) cCount++;
          const conflictScore = parseFloat((cCount / 3.0).toFixed(4));
          validConflicts.push(conflictScore);
          unitDynamics[t].R_directional_conflict = conflictScore;
        }
      } else {
        const s_curr = U_S[t];
        const s_prev = U_S[t - 1];
        const t_curr = U_T[t];
        const t_prev = U_T[t - 1];

        if (s_curr !== null && s_prev !== null && t_curr !== null && t_prev !== null) {
          const ds = s_curr - s_prev;
          const dt = t_curr - t_prev;
          const isConflict = ds * dt < 0 ? 1.0 : 0.0;
          validConflicts.push(isConflict);
          unitDynamics[t].R_directional_conflict = isConflict;
        }
      }
    }
  }

  // ==========================================
  // Relational Composite: R_t = R_value(t) + lambda * R_direction(t)
  // Both components must be non-null; boundary units (t=0, and t=1 when S_0=null) stay null.
  // ==========================================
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
      ud.R_composite_status = t === 1 ? 'BOUNDARY_NO_PRIOR_TRANSITION' : 'INSUFFICIENT_DIRECTIONAL_TRANSITION';
    } else {
      ud.R_composite = null;
      ud.R_composite_status = 'INSUFFICIENT_MISMATCH_OBSERVATION';
    }
  }

  // ==========================================
  // High-Confidence Conflict Concentration
  // ==========================================
  let highConflictRate: number | null = null;
  let validHighConfUnits = 0;
  let highConfStatus: 'VALID' | 'CONFIDENCE_UNAVAILABLE' | 'INSUFFICIENT_NORMALIZATION' = 'CONFIDENCE_UNAVAILABLE';
  let highConfStatusReason = 'Confidence signal is unavailable.';

  if (configId === 'sct' && hasConfidence && validC.length > 0) {
    if (normS.status !== 'VALID' || normC.status !== 'VALID' || normT.status !== 'VALID') {
      highConfStatus = 'INSUFFICIENT_NORMALIZATION';
      highConfStatusReason =
        'High-confidence conflict indicator requires validly normalized semantic, confidence, and structural signals.';
      for (let t = 0; t < units.length; t++) {
        unitDynamics[t].is_high_conf_conflict = null;
      }
    } else {
      const cQ75 = quantile(validC, 0.75);
      const sQ50 = validS.length > 0 ? quantile(validS, 0.50) : 0;
      const tQ50 = quantile(validT, 0.50);

      let highConflictCount = 0;

      for (let t = 0; t < units.length; t++) {
        const cVal = rawC[t];
        const sVal = rawS[t];
        const tVal = rawT[t];

        if (cVal !== null && sVal !== null && tVal !== null) {
          validHighConfUnits++;
          const isHighConf = cVal >= cQ75;
          const isDisagree = sVal <= sQ50 || tVal <= tQ50;
          const isHC = isHighConf && isDisagree;
          unitDynamics[t].is_high_conf_conflict = isHC;
          if (isHC) highConflictCount++;
        } else {
          unitDynamics[t].is_high_conf_conflict = null;
        }
      }

      if (validHighConfUnits > 0) {
        highConflictRate = parseFloat((highConflictCount / validHighConfUnits).toFixed(4));
        highConfStatus = 'VALID';
        highConfStatusReason = `Evaluated across ${validHighConfUnits} units with genuine confidence and valid semantic transitions.`;
      } else {
        highConfStatus = 'INSUFFICIENT_NORMALIZATION';
        highConfStatusReason = 'Zero units had genuine confidence, structural signal, and defined semantic transitions.';
      }
    }
  } else {
    for (let t = 0; t < units.length; t++) {
      unitDynamics[t].is_high_conf_conflict = null;
    }
  }

  // Aggregate Mismatch Status
  const mismatchStatus =
    validMismatches.length > 0 ? 'VALID' : ('INSUFFICIENT_VALID_PAIRS' as const);

  const mismatchStatusReason =
    validMismatches.length > 0
      ? `Calculated across ${validMismatches.length} of ${units.length} units with valid normalized signal pairs.`
      : normS.status !== 'VALID'
      ? `Semantic normalization unavailable (${normS.status}): ${normS.status_reason}`
      : normT.status !== 'VALID'
      ? `Structural normalization unavailable (${normT.status}): ${normT.status_reason}`
      : configId === 'sct' && normC.status !== 'VALID'
      ? `Confidence normalization unavailable (${normC.status}): ${normC.status_reason}`
      : 'Insufficient valid signal pairs.';

  // Aggregate Directional Conflict Status
  const conflictStatus =
    validConflicts.length > 0 ? 'VALID' : ('INSUFFICIENT_VALID_TRANSITIONS' as const);

  const conflictStatusReason =
    validConflicts.length > 0
      ? `Calculated across ${validConflicts.length} of ${evaluableTransitions} evaluable consecutive transitions.`
      : units.length <= 2
      ? `Insufficient transitions for directional comparison (response has ${units.length} unit(s); minimum 3 units / 2 transitions required).`
      : 'Consecutive normalized transitions undefined or degenerate.';

  const compositeStatus =
    validComposites.length > 0 ? 'VALID' : ('INSUFFICIENT_VALID_COMPOSITES' as const);
  const compositeStatusReason =
    validComposites.length > 0
      ? `Evaluated R_t = R_value(t) + ${lambda} * R_direction(t) across ${validComposites.length} of ${units.length} units (boundary t=0, t=1 excluded when S_0=null).`
      : 'Composite R_t unavailable because either R_value(t) or R_direction(t) is undefined on all units.';

  const relationalAvailable = validMismatches.length > 0 || validConflicts.length > 0;
  const relationalStatusReason = relationalAvailable
    ? 'Relational features computed from valid normalized observations.'
    : `Insufficient valid signal observations: mismatch (${mismatchStatusReason}), directional conflict (${conflictStatusReason}).`;

  const R: RelationalFeaturesR = {
    R_mismatch_mean: validMismatches.length > 0 ? parseFloat(mean(validMismatches).toFixed(4)) : null,
    R_mismatch_median: validMismatches.length > 0 ? parseFloat(median(validMismatches).toFixed(4)) : null,
    R_mismatch_q90: validMismatches.length > 0 ? parseFloat(quantile(validMismatches, 0.9).toFixed(4)) : null,
    R_mismatch_max: validMismatches.length > 0 ? parseFloat(Math.max(...validMismatches).toFixed(4)) : null,
    valid_mismatch_units: validMismatches.length,
    total_evaluable_units: units.length,
    mismatch_status: mismatchStatus,
    mismatch_status_reason: mismatchStatusReason,

    R_directional_conflict_mean: validConflicts.length > 0 ? parseFloat(mean(validConflicts).toFixed(4)) : null,
    R_directional_conflict_q90: validConflicts.length > 0 ? parseFloat(quantile(validConflicts, 0.9).toFixed(4)) : null,
    R_directional_conflict_rate: validConflicts.length > 0
      ? parseFloat((validConflicts.filter((c) => c > 0).length / validConflicts.length).toFixed(4))
      : null,
    valid_conflict_transitions: validConflicts.length,
    total_evaluable_transitions: evaluableTransitions,
    conflict_status: conflictStatus,
    conflict_status_reason: conflictStatusReason,

    lambda,
    R_composite_mean: validComposites.length > 0 ? parseFloat(mean(validComposites).toFixed(4)) : null,
    R_composite_median: validComposites.length > 0 ? parseFloat(median(validComposites).toFixed(4)) : null,
    R_composite_q90: validComposites.length > 0 ? parseFloat(quantile(validComposites, 0.9).toFixed(4)) : null,
    R_composite_max: validComposites.length > 0 ? parseFloat(Math.max(...validComposites).toFixed(4)) : null,
    valid_composite_units: validComposites.length,
    composite_status: compositeStatus,
    composite_status_reason: compositeStatusReason,

    R_high_conflict_rate: highConflictRate,
    valid_high_conflict_units: validHighConfUnits,
    high_conflict_status: highConfStatus,
    high_conflict_status_reason: highConfStatusReason,

    relational_available: relationalAvailable,
    relational_status_reason: relationalStatusReason,
  };

  return {
    sample_id: sampleId,
    schema_version: '1.3.0',
    config_id: configId,
    config_description: configDescription,
    relational_lambda: lambda,
    unit_count: units.length,
    confidence_available: hasConfidence,
    confidence_unavailable_reason: confidenceUnavailableReason,
    normalization_status: normalizationStatus,
    B,
    R,
    unit_dynamics: unitDynamics,
    warnings,
  };
}
