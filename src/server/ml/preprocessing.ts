/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Leakage-Free Training-Only Preprocessing Pipeline
 * Fits standardization (mean/std) and missing-value statistics strictly on the training split.
 * Never touches validation or test samples when computing scaling parameters.
 */

import { median } from '../features.ts';
import type { PersistedFeatureRecord } from '../research/featureStore.ts';
import { extractModelFeatureVector, getModelSpec } from './registry.ts';
import type { ExperimentalModelId, FittedPreprocessor, MissingValuePolicy } from './types.ts';

export const PREPROCESSOR_SCHEMA_VERSION = 'phase6.2-prep-v1';
export const ZERO_VARIANCE_EPS = 1e-12;

export function selectCompleteRecordsForModel(
  records: PersistedFeatureRecord[],
  modelId: ExperimentalModelId,
  missingPolicy: MissingValuePolicy = 'strict_complete_case',
  featureColumnsOverride?: string[]
): {
  eligible: PersistedFeatureRecord[];
  excluded: Array<{ sample_id: string; reason: string }>;
} {
  const spec = getModelSpec(modelId);
  const eligible: PersistedFeatureRecord[] = [];
  const excluded: Array<{ sample_id: string; reason: string }> = [];

  for (const rec of records) {
    if (rec.target_label !== 0 && rec.target_label !== 1) {
      excluded.push({ sample_id: rec.sample_id, reason: 'MISSING_OR_AMBIGUOUS_LABEL' });
      continue;
    }

    if (spec.requires_confidence && (rec.feature_config_id !== 'sct' || !rec.features.confidence_available)) {
      excluded.push({ sample_id: rec.sample_id, reason: 'CONFIDENCE_UNAVAILABLE_FOR_SCT' });
      continue;
    }

    const extracted = extractModelFeatureVector(rec, modelId, featureColumnsOverride);
    if (!extracted.config_compatible) {
      excluded.push({
        sample_id: rec.sample_id,
        reason: extracted.incompatibility_reason || 'CONFIG_INCOMPATIBLE',
      });
      continue;
    }

    if (missingPolicy === 'strict_complete_case' && extracted.missing_columns.length > 0) {
      excluded.push({
        sample_id: rec.sample_id,
        reason: `MISSING_PREDICTORS:${extracted.missing_columns.join(',')}`,
      });
      continue;
    }

    eligible.push(rec);
  }

  return { eligible, excluded };
}

/**
 * Fits standardization parameters strictly on the provided training records.
 */
export function fitPreprocessor(
  trainRecords: PersistedFeatureRecord[],
  modelId: ExperimentalModelId,
  missingPolicy: MissingValuePolicy = 'strict_complete_case',
  featureColumnsOverride?: string[],
  prunedFeaturesMeta?: Array<{ column: string; reason: string }>
): FittedPreprocessor {
  if (trainRecords.length === 0) {
    throw new Error('Cannot fit preprocessing pipeline on 0 training records.');
  }

  const invalidSplit = trainRecords.find(
    (r) => r.split_assignment && r.split_assignment !== 'train'
  );
  if (invalidSplit) {
    throw new Error(
      `LEAKAGE_VIOLATION: Attempted to fit preprocessor on non-train sample "${invalidSplit.sample_id}" (split="${invalidSplit.split_assignment}").`
    );
  }

  const spec = getModelSpec(modelId);
  const featureNames =
    featureColumnsOverride && featureColumnsOverride.length > 0
      ? [...featureColumnsOverride]
      : [...spec.feature_columns];
  const d = featureNames.length;

  const columnValues: number[][] = Array.from({ length: d }, () => []);

  for (const rec of trainRecords) {
    const ext = extractModelFeatureVector(rec, modelId, featureNames);
    if (!ext.config_compatible) {
      throw new Error(ext.incompatibility_reason || `Incompatible training record ${rec.sample_id}`);
    }
    if (missingPolicy === 'strict_complete_case' && ext.missing_columns.length > 0) {
      throw new Error(
        `Missing required feature(s) [${ext.missing_columns.join(', ')}] in strict_complete_case training record ${rec.sample_id}.`
      );
    }
    for (let j = 0; j < d; j++) {
      const val = ext.raw_values[j];
      if (val !== null && Number.isFinite(val)) {
        columnValues[j].push(val);
      }
    }
  }

  const means: number[] = [];
  const stds: number[] = [];
  const medians: number[] = [];
  const zeroVarianceFeatures: string[] = [];
  const droppedOrUnscaledIndices: number[] = [];

  for (let j = 0; j < d; j++) {
    const vals = columnValues[j];
    if (vals.length === 0) {
      throw new Error(
        `Training feature "${featureNames[j]}" has 0 valid values across all ${trainRecords.length} training samples.`
      );
    }
    const meanVal = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance =
      vals.reduce((acc, v) => acc + (v - meanVal) * (v - meanVal), 0) / vals.length;
    const stdVal = Math.sqrt(variance);
    const medVal = median(vals);

    means.push(meanVal);
    medians.push(medVal);

    if (stdVal <= ZERO_VARIANCE_EPS) {
      zeroVarianceFeatures.push(featureNames[j]);
      droppedOrUnscaledIndices.push(j);
      // Scale becomes 1.0 so (x - mean)/1.0 maps constant training values deterministically to 0.0
      stds.push(1.0);
    } else {
      stds.push(stdVal);
    }
  }

  return {
    schema_version: PREPROCESSOR_SCHEMA_VERSION,
    feature_names: featureNames,
    missing_value_policy: missingPolicy,
    fitted_on_sample_count: trainRecords.length,
    fitted_on_split: 'train',
    means,
    stds,
    medians,
    zero_variance_features: zeroVarianceFeatures,
    dropped_or_unscaled_indices: droppedOrUnscaledIndices,
    ...(prunedFeaturesMeta && prunedFeaturesMeta.length > 0
      ? { pruned_features: prunedFeaturesMeta }
      : {}),
  };
}

/**
 * Applies a persisted training-only preprocessor to one feature record.
 */
export function transformRecordWithPreprocessor(
  record: Pick<PersistedFeatureRecord, 'sample_id' | 'predictors_B' | 'predictors_R' | 'feature_config_id' | 'features'>,
  modelId: ExperimentalModelId,
  prep: FittedPreprocessor
): {
  valid: boolean;
  reason: string | null;
  raw_values: number[];
  scaled_values: number[];
} {
  const ext = extractModelFeatureVector(record, modelId, prep.feature_names);
  if (!ext.config_compatible) {
    return {
      valid: false,
      reason: ext.incompatibility_reason || 'INCOMPATIBLE_CONFIG',
      raw_values: [],
      scaled_values: [],
    };
  }

  if (ext.feature_names.length !== prep.feature_names.length) {
    return {
      valid: false,
      reason: 'PREPROCESSOR_FEATURE_DIMENSION_MISMATCH',
      raw_values: [],
      scaled_values: [],
    };
  }

  const rawResolved: number[] = [];
  const scaled: number[] = [];

  for (let j = 0; j < prep.feature_names.length; j++) {
    if (ext.feature_names[j] !== prep.feature_names[j]) {
      return {
        valid: false,
        reason: `Feature ordering mismatch at index ${j}: expected ${prep.feature_names[j]}, got ${ext.feature_names[j]}`,
        raw_values: [],
        scaled_values: [],
      };
    }

    let val = ext.raw_values[j];
    if (val === null || !Number.isFinite(val)) {
      if (prep.missing_value_policy === 'strict_complete_case') {
        return {
          valid: false,
          reason: `MISSING_OR_DEGENERATE_FEATURE:${prep.feature_names[j]}`,
          raw_values: [],
          scaled_values: [],
        };
      }
      val = prep.medians[j];
    }

    rawResolved.push(val);
    const std = prep.stds[j];
    if (prep.dropped_or_unscaled_indices.includes(j)) {
      // Zero-variance training feature outputs 0.0 regardless of minor floating jitter
      scaled.push(0.0);
    } else {
      scaled.push((val - prep.means[j]) / std);
    }
  }

  return {
    valid: true,
    reason: null,
    raw_values: rawResolved,
    scaled_values: scaled,
  };
}
