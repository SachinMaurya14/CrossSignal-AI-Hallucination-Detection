/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Experimental Model Registry (M1-M7 under ST and SCT configurations)
 * Enforces exact, versioned predictor sets, strict M4 vs M5 vs M6 separation,
 * and zero label/ID leakage into predictor matrices.
 */

import type { FeatureConfigurationId } from '../features.ts';
import {
  PersistedFeatureRecord,
  SCT_B_COLUMNS,
  SCT_R_COLUMNS,
  ST_B_COLUMNS,
  ST_R_COLUMNS,
} from '../research/featureStore.ts';
import type { ExperimentalModelId, ExperimentalModelSpec } from './types.ts';

export const MODEL_REGISTRY_VERSION = 'phase6.2-v1';

// Forbidden fields that MUST NEVER enter any predictor matrix
export const FORBIDDEN_PREDICTOR_KEYS = new Set<string>([
  'sample_id',
  'group_id',
  'dataset_id',
  'split_assignment',
  'target_label',
  'hallucinated',
  'hallucination_spans',
  'reference_answer',
  'label_source',
  'label_definition',
  'response_text',
  'response_sha256',
  'source_record_id',
  'verdict',
]);

const S_ONLY_COLUMNS: string[] = ST_B_COLUMNS.filter((c) => c.startsWith('B_semantic_'));
const T_ONLY_COLUMNS: string[] = ST_B_COLUMNS.filter((c) => c.startsWith('B_structural_'));
const C_ONLY_COLUMNS: string[] = SCT_B_COLUMNS.filter((c) => c.startsWith('B_confidence_'));

const ST_B_STR = [...ST_B_COLUMNS] as string[];
const ST_R_STR = [...ST_R_COLUMNS] as string[];
const SCT_B_STR = [...SCT_B_COLUMNS] as string[];
const SCT_R_STR = [...SCT_R_COLUMNS] as string[];

export const EXPERIMENTAL_MODEL_REGISTRY: Record<ExperimentalModelId, ExperimentalModelSpec> = {
  'M1-C': {
    model_id: 'M1-C',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'sct',
    family: 'single_signal',
    description: 'Confidence marginals only B(C). Requires genuine token log-probabilities.',
    feature_columns: [...C_ONLY_COLUMNS],
    marginal_columns: [...C_ONLY_COLUMNS],
    relational_columns: [],
    requires_confidence: true,
  },
  'M2-S': {
    model_id: 'M2-S',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'st',
    family: 'single_signal',
    description: 'Semantic displacement marginals only B(S).',
    feature_columns: [...S_ONLY_COLUMNS],
    marginal_columns: [...S_ONLY_COLUMNS],
    relational_columns: [],
    requires_confidence: false,
  },
  'M3-T': {
    model_id: 'M3-T',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'st',
    family: 'single_signal',
    description: 'Structural complexity marginals only B(T).',
    feature_columns: [...T_ONLY_COLUMNS],
    marginal_columns: [...T_ONLY_COLUMNS],
    relational_columns: [],
    requires_confidence: false,
  },
  'M4-ST': {
    model_id: 'M4-ST',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'st',
    family: 'marginal',
    description: 'Order-insensitive marginal baseline B(S, T) without confidence or relational features.',
    feature_columns: [...ST_B_STR],
    marginal_columns: [...ST_B_STR],
    relational_columns: [],
    requires_confidence: false,
  },
  'M5-ST': {
    model_id: 'M5-ST',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'st',
    family: 'relational',
    description: 'Cross-signal relational dynamics R_ST (mismatch, directional conflict, composite) only.',
    feature_columns: [...ST_R_STR],
    marginal_columns: [],
    relational_columns: [...ST_R_STR],
    requires_confidence: false,
  },
  'M6-ST': {
    model_id: 'M6-ST',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'st',
    family: 'combined',
    description: 'Combined detector B(S, T) + R_ST (exact union of M4-ST and M5-ST).',
    feature_columns: [...ST_B_STR, ...ST_R_STR],
    marginal_columns: [...ST_B_STR],
    relational_columns: [...ST_R_STR],
    requires_confidence: false,
  },
  'M7-ST': {
    model_id: 'M7-ST',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'st',
    family: 'calibrated',
    description: 'Platt-calibrated M6-ST detector (requires sufficient held-out calibration data).',
    feature_columns: [...ST_B_STR, ...ST_R_STR],
    marginal_columns: [...ST_B_STR],
    relational_columns: [...ST_R_STR],
    wraps_base_model: 'M6-ST',
    requires_confidence: false,
  },
  'M4-SCT': {
    model_id: 'M4-SCT',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'sct',
    family: 'marginal',
    description: 'Full three-signal order-insensitive marginal baseline B(S, C, T).',
    feature_columns: [...SCT_B_STR],
    marginal_columns: [...SCT_B_STR],
    relational_columns: [],
    requires_confidence: true,
  },
  'M5-SCT': {
    model_id: 'M5-SCT',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'sct',
    family: 'relational',
    description: 'Full three-signal relational features R_SCT (including high-confidence conflict rate).',
    feature_columns: [...SCT_R_STR],
    marginal_columns: [],
    relational_columns: [...SCT_R_STR],
    requires_confidence: true,
  },
  'M6-SCT': {
    model_id: 'M6-SCT',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'sct',
    family: 'combined',
    description: 'Full combined detector B(S, C, T) + R_SCT (exact union of M4-SCT and M5-SCT).',
    feature_columns: [...SCT_B_STR, ...SCT_R_STR],
    marginal_columns: [...SCT_B_STR],
    relational_columns: [...SCT_R_STR],
    requires_confidence: true,
  },
  'M7-SCT': {
    model_id: 'M7-SCT',
    registry_version: MODEL_REGISTRY_VERSION,
    config_id: 'sct',
    family: 'calibrated',
    description: 'Platt-calibrated full M6-SCT detector.',
    feature_columns: [...SCT_B_STR, ...SCT_R_STR],
    marginal_columns: [...SCT_B_STR],
    relational_columns: [...SCT_R_STR],
    wraps_base_model: 'M6-SCT',
    requires_confidence: true,
  },
};

export function getModelSpec(modelId: ExperimentalModelId): ExperimentalModelSpec {
  const spec = EXPERIMENTAL_MODEL_REGISTRY[modelId];
  if (!spec) {
    throw new Error(`Unknown experimental model ID "${String(modelId)}".`);
  }
  for (const col of spec.feature_columns) {
    if (FORBIDDEN_PREDICTOR_KEYS.has(col)) {
      throw new Error(`Security/Leakage Violation: Forbidden column "${col}" detected in ${modelId} spec.`);
    }
  }
  return spec;
}

export function getModelsForConfig(configId: FeatureConfigurationId): ExperimentalModelId[] {
  if (configId === 'sct') {
    return ['M1-C', 'M2-S', 'M3-T', 'M4-SCT', 'M5-SCT', 'M6-SCT', 'M7-SCT'];
  }
  return ['M2-S', 'M3-T', 'M4-ST', 'M5-ST', 'M6-ST', 'M7-ST'];
}

export function isModelCompatibleWithConfig(
  modelId: ExperimentalModelId,
  configId: FeatureConfigurationId
): boolean {
  const spec = getModelSpec(modelId);
  if (configId === 'st') {
    return !spec.requires_confidence && spec.config_id === 'st';
  }
  // Under SCT extraction records, ST columns are also genuinely present alongside C columns,
  // while SCT-specific models (M1-C, M4-SCT..M7-SCT) require SCT config & confidence.
  return true;
}

/**
 * Extracts raw ordered predictor values for a model from a persisted feature record.
 * Strictly returns ONLY permitted feature columns (never labels, IDs, or metadata).
 */
export function extractModelFeatureVector(
  record: Pick<PersistedFeatureRecord, 'predictors_B' | 'predictors_R' | 'feature_config_id' | 'features'>,
  modelId: ExperimentalModelId,
  featureColumnsOverride?: string[]
): {
  feature_names: string[];
  raw_values: (number | null)[];
  missing_columns: string[];
  config_compatible: boolean;
  incompatibility_reason: string | null;
} {
  const spec = getModelSpec(modelId);
  const targetColumns = featureColumnsOverride && featureColumnsOverride.length > 0
    ? [...featureColumnsOverride]
    : [...spec.feature_columns];

  if (spec.requires_confidence && (record.feature_config_id !== 'sct' || !record.features.confidence_available)) {
    return {
      feature_names: targetColumns,
      raw_values: targetColumns.map(() => null),
      missing_columns: targetColumns,
      config_compatible: false,
      incompatibility_reason: `Model ${modelId} requires SCT configuration with genuine token confidence metadata.`,
    };
  }

  const combinedLookup: Record<string, number | null | undefined> = {
    ...record.predictors_B,
    ...record.predictors_R,
  };

  // Fallback to features.B / features.R for predictors present on features output
  if (record.features?.B) {
    for (const [k, v] of Object.entries(record.features.B)) {
      if (!(k in combinedLookup) && !FORBIDDEN_PREDICTOR_KEYS.has(k)) {
        combinedLookup[k] = typeof v === 'number' ? v : null;
      }
    }
  }
  if (record.features?.R) {
    for (const [k, v] of Object.entries(record.features.R)) {
      if (!(k in combinedLookup) && !FORBIDDEN_PREDICTOR_KEYS.has(k)) {
        combinedLookup[k] = typeof v === 'number' ? v : null;
      }
    }
  }

  const rawValues: (number | null)[] = [];
  const missingColumns: string[] = [];

  for (const col of targetColumns) {
    if (FORBIDDEN_PREDICTOR_KEYS.has(col)) {
      throw new Error(`Leakage Violation: Forbidden predictor column "${col}".`);
    }
    const v = combinedLookup[col];
    if (typeof v === 'number' && Number.isFinite(v)) {
      rawValues.push(v);
    } else {
      rawValues.push(null);
      missingColumns.push(col);
    }
  }

  return {
    feature_names: targetColumns,
    raw_values: rawValues,
    missing_columns: missingColumns,
    config_compatible: true,
    incompatibility_reason: null,
  };
}
