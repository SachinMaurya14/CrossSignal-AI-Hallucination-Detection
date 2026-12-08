/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Inference Predictor & Exact Logit Attribution Engine
 * Uses persisted training artifacts without touching labels/test sets or fabricating signals.
 */

import type { FeatureExtractionOutput } from '../features.ts';
import type { PersistedFeatureRecord } from '../research/featureStore.ts';
import { applyPlattCalibration } from './calibration.ts';
import { predictProbability } from './logisticRegression.ts';
import { transformRecordWithPreprocessor } from './preprocessing.ts';
import { getModelSpec } from './registry.ts';
import { DEFAULT_MODELS_DIR, loadTrainedModelArtifact } from './trainer.ts';
import type {
  FeatureContributionEntry,
  PredictionResult,
  TrainedModelArtifact,
} from './types.ts';

function buildVirtualRecordFromFeatures(params: {
  sampleId?: string;
  featuresOutput: FeatureExtractionOutput;
}): Pick<
  PersistedFeatureRecord,
  'sample_id' | 'predictors_B' | 'predictors_R' | 'feature_config_id' | 'features'
> {
  const { sampleId, featuresOutput } = params;
  const predictors_B: Record<string, number | null> = {};
  const predictors_R: Record<string, number | null> = {};

  for (const [k, v] of Object.entries(featuresOutput.B)) {
    if (k.startsWith('B_')) {
      predictors_B[k] = typeof v === 'number' && Number.isFinite(v) ? v : null;
    }
  }
  for (const [k, v] of Object.entries(featuresOutput.R)) {
    if (k.startsWith('R_')) {
      predictors_R[k] = typeof v === 'number' && Number.isFinite(v) ? v : null;
    }
  }

  return {
    sample_id: sampleId || featuresOutput.sample_id,
    predictors_B,
    predictors_R,
    feature_config_id: featuresOutput.config_id,
    features: featuresOutput,
  };
}

export function predictWithArtifact(params: {
  artifact: TrainedModelArtifact;
  featureRecord?: PersistedFeatureRecord;
  featuresOutput?: FeatureExtractionOutput;
  sampleContext?: {
    dataset_id?: string | null;
    origin_type?: string | null;
    embedding_model?: string | null;
  };
}): PredictionResult {
  const { artifact, featureRecord, featuresOutput, sampleContext } = params;
  const spec = getModelSpec(artifact.experimental_model_id);
  const baseModelId = spec.wraps_base_model || artifact.experimental_model_id;

  const targetRec =
    featureRecord ||
    (featuresOutput
      ? buildVirtualRecordFromFeatures({ featuresOutput })
      : null);

  if (!targetRec) {
    return {
      status: 'INSUFFICIENT_SIGNAL',
      status_reason: 'Either featureRecord or featuresOutput must be provided for prediction.',
      model_id: artifact.model_id,
      experimental_model_id: artifact.experimental_model_id,
      config_id: artifact.config_id,
      embedding_model: artifact.embedding_model,
      raw_probability: null,
      calibrated_probability: null,
      active_probability: null,
      probability_label: 'Unavailable',
      decision_threshold: artifact.threshold.selected_threshold,
      predicted_label: null,
      predicted_label_description: 'Prediction unavailable (missing feature input).',
      calibration_status: artifact.calibration.status,
      research_readiness_status: artifact.research_readiness_status,
      domain_compatibility: {
        in_training_domain: false,
        training_dataset_name: artifact.dataset_name,
        training_origin_type: artifact.dataset_origin_type,
        notice: 'No input context provided.',
      },
      interpretability: null,
      limitations: artifact.limitations,
    };
  }

  // Domain compatibility assessment
  const inputDatasetId = featureRecord?.dataset_id || sampleContext?.dataset_id || null;
  const inputOriginType = featureRecord?.origin_type || sampleContext?.origin_type || 'genuine_llm_generation';
  const sameDataset = inputDatasetId !== null && inputDatasetId === artifact.dataset_id;
  const domainNotice = sameDataset
    ? `Evaluated on a record from training dataset "${artifact.dataset_name}".`
    : inputOriginType === 'genuine_llm_generation'
    ? `Cross-domain notice: Model was trained on "${artifact.dataset_name}" (${artifact.dataset_origin_type}). Live open-domain single-pass generations may differ in distribution and prevalence; treat probability strictly as an estimated hallucination risk signal.`
    : `Evaluated outside original training dataset "${artifact.dataset_name}" (${artifact.dataset_origin_type}); verify benchmark comparability before reporting.`;

  // Embedding model compatibility guard (only applies to models requiring semantic embeddings)
  const requiresSemanticEmbeddings = spec.feature_columns.some(
    (col) => col.startsWith('B_semantic_') || col.startsWith('R_')
  );
  const inputEmbeddingModel =
    featureRecord?.embedding_model || sampleContext?.embedding_model || null;
  if (
    requiresSemanticEmbeddings &&
    inputEmbeddingModel &&
    inputEmbeddingModel !== artifact.embedding_model
  ) {
    return {
      status: 'INCOMPATIBLE_MODEL',
      status_reason: `Embedding model mismatch: predictor extracted with "${inputEmbeddingModel}", but model artifact was trained on "${artifact.embedding_model}".`,
      model_id: artifact.model_id,
      experimental_model_id: artifact.experimental_model_id,
      config_id: artifact.config_id,
      embedding_model: artifact.embedding_model,
      raw_probability: null,
      calibrated_probability: null,
      active_probability: null,
      probability_label: 'Incompatible Embedding Model',
      decision_threshold: artifact.threshold.selected_threshold,
      predicted_label: null,
      predicted_label_description: 'Incompatible embedding model; prediction blocked.',
      calibration_status: artifact.calibration.status,
      research_readiness_status: artifact.research_readiness_status,
      domain_compatibility: {
        in_training_domain: sameDataset,
        training_dataset_name: artifact.dataset_name,
        training_origin_type: artifact.dataset_origin_type,
        notice: domainNotice,
      },
      interpretability: null,
      limitations: artifact.limitations,
    };
  }

  // Strict SCT configuration guard: never allow predicting SCT model without genuine confidence
  if (spec.requires_confidence && (targetRec.feature_config_id !== 'sct' || !targetRec.features.confidence_available)) {
    return {
      status: 'INCOMPATIBLE_MODEL',
      status_reason: `Model ${artifact.experimental_model_id} requires SCT configuration with genuine token log-probabilities (confidence unavailable on this sample). Select an ST detector instead.`,
      model_id: artifact.model_id,
      experimental_model_id: artifact.experimental_model_id,
      config_id: artifact.config_id,
      embedding_model: artifact.embedding_model,
      raw_probability: null,
      calibrated_probability: null,
      active_probability: null,
      probability_label: 'Confidence Unavailable',
      decision_threshold: artifact.threshold.selected_threshold,
      predicted_label: null,
      predicted_label_description: 'Prediction blocked: confidence logprobs unavailable for SCT model.',
      calibration_status: artifact.calibration.status,
      research_readiness_status: artifact.research_readiness_status,
      domain_compatibility: {
        in_training_domain: sameDataset,
        training_dataset_name: artifact.dataset_name,
        training_origin_type: artifact.dataset_origin_type,
        notice: domainNotice,
      },
      interpretability: null,
      limitations: artifact.limitations,
    };
  }

  const tx = transformRecordWithPreprocessor(targetRec, baseModelId, artifact.preprocessing);
  if (!tx.valid) {
    const isShortOrDegenerate = tx.reason?.startsWith('MISSING_OR_DEGENERATE_FEATURE') ?? false;
    return {
      status: isShortOrDegenerate ? 'INSUFFICIENT_SIGNAL' : 'INELIGIBLE',
      status_reason: isShortOrDegenerate
        ? `Insufficient valid observations (${tx.reason}): short responses (< 3 sentences) or constant signals (MAD=0) have undefined relational/normalized features and cannot be scored without fabrication.`
        : tx.reason || 'Sample is ineligible for this model.',
      model_id: artifact.model_id,
      experimental_model_id: artifact.experimental_model_id,
      config_id: artifact.config_id,
      embedding_model: artifact.embedding_model,
      raw_probability: null,
      calibrated_probability: null,
      active_probability: null,
      probability_label: 'Insufficient Signal Observations',
      decision_threshold: artifact.threshold.selected_threshold,
      predicted_label: null,
      predicted_label_description: 'Prediction withheld due to missing or degenerate response signals.',
      calibration_status: artifact.calibration.status,
      research_readiness_status: artifact.research_readiness_status,
      domain_compatibility: {
        in_training_domain: sameDataset,
        training_dataset_name: artifact.dataset_name,
        training_origin_type: artifact.dataset_origin_type,
        notice: domainNotice,
      },
      interpretability: null,
      limitations: artifact.limitations,
    };
  }

  const { logit, probability: rawProb } = predictProbability(
    tx.scaled_values,
    artifact.coefficients,
    artifact.intercept
  );
  const calProb =
    artifact.calibration.status === 'AVAILABLE'
      ? applyPlattCalibration(logit, artifact.calibration)
      : null;

  const activeProb = calProb ?? rawProb;
  const threshold = artifact.threshold.selected_threshold;
  const predictedLabel: 0 | 1 = activeProb >= threshold ? 1 : 0;

  const marginalSet = new Set(
    artifact.marginal_feature_names?.length > 0
      ? artifact.marginal_feature_names
      : spec.marginal_columns
  );
  const contributions: FeatureContributionEntry[] = [];
  let marginalSum = 0;
  let relationalSum = 0;

  for (let j = 0; j < artifact.feature_names.length; j++) {
    const fname = artifact.feature_names[j];
    const group = marginalSet.has(fname) ? 'marginal_B' : 'relational_R';
    const w = artifact.coefficients[j];
    const xScaled = tx.scaled_values[j];
    const contrib = w * xScaled;
    if (group === 'marginal_B') marginalSum += contrib;
    else relationalSum += contrib;
    contributions.push({
      feature_name: fname,
      group,
      raw_value: parseFloat(tx.raw_values[j].toFixed(6)),
      transformed_value: parseFloat(xScaled.toFixed(6)),
      learned_weight: w,
      contribution: parseFloat(contrib.toFixed(8)),
    });
  }

  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  const reconstructedLogit = artifact.intercept + marginalSum + relationalSum;
  const reconstructionError = Math.abs(reconstructedLogit - logit);

  const probLabel =
    calProb !== null
      ? `Platt-Calibrated Estimated Hallucination Risk (${artifact.experimental_model_id})`
      : `Uncalibrated Estimated Hallucination Risk (${artifact.experimental_model_id})`;

  return {
    status: 'PREDICTED',
    status_reason: 'Predicted deterministically from persisted training preprocessor and model coefficients.',
    model_id: artifact.model_id,
    experimental_model_id: artifact.experimental_model_id,
    config_id: artifact.config_id,
    embedding_model: artifact.embedding_model,
    raw_probability: parseFloat(rawProb.toFixed(6)),
    calibrated_probability: calProb !== null ? parseFloat(calProb.toFixed(6)) : null,
    active_probability: parseFloat(activeProb.toFixed(6)),
    probability_label: probLabel,
    decision_threshold: threshold,
    predicted_label: predictedLabel,
    predicted_label_description:
      predictedLabel === 1
        ? `Above threshold (${activeProb.toFixed(3)} >= ${threshold.toFixed(3)}) — Elevated estimated hallucination risk`
        : `Below threshold (${activeProb.toFixed(3)} < ${threshold.toFixed(3)}) — Lower estimated hallucination risk`,
    calibration_status: artifact.calibration.status,
    research_readiness_status: artifact.research_readiness_status,
    domain_compatibility: {
      in_training_domain: sameDataset,
      training_dataset_name: artifact.dataset_name,
      training_origin_type: artifact.dataset_origin_type,
      notice: domainNotice,
    },
    interpretability: {
      intercept: artifact.intercept,
      marginal_contribution_sum: parseFloat(marginalSum.toFixed(8)),
      relational_contribution_sum: parseFloat(relationalSum.toFixed(8)),
      reconstructed_logit: parseFloat(reconstructedLogit.toFixed(8)),
      actual_logit: parseFloat(logit.toFixed(8)),
      reconstruction_error: reconstructionError,
      feature_contributions: contributions,
    },
    limitations: artifact.limitations,
  };
}

export function predictWithModelId(params: {
  modelId: string;
  featureRecord?: PersistedFeatureRecord;
  featuresOutput?: FeatureExtractionOutput;
  sampleContext?: {
    dataset_id?: string | null;
    origin_type?: string | null;
    embedding_model?: string | null;
  };
  modelsDir?: string;
}): PredictionResult {
  const artifact = loadTrainedModelArtifact(params.modelId, params.modelsDir || DEFAULT_MODELS_DIR);
  if (!artifact) {
    const err = new Error(`Trained model artifact "${params.modelId}" not found.`);
    (err as any).statusCode = 404;
    (err as any).code = 'MODEL_ARTIFACT_NOT_FOUND';
    throw err;
  }

  return predictWithArtifact({
    artifact,
    featureRecord: params.featureRecord,
    featuresOutput: params.featuresOutput,
    sampleContext: params.sampleContext,
  });
}
