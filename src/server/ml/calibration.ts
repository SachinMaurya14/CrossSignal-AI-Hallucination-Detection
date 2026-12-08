/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Platt Scaling Probability Calibrator (M7)
 * Fits p_cal = sigmoid(a * z + c) strictly using leakage-safe out-of-fold logits
 * or a dedicated held-out calibration partition. Never touches test or in-sample predictions.
 */

import crypto from 'crypto';
import type { PersistedFeatureRecord } from '../research/featureStore.ts';
import { fitPreprocessor, transformRecordWithPreprocessor } from './preprocessing.ts';
import {
  predictProbability,
  stableSigmoid,
  trainLogisticRegression,
} from './logisticRegression.ts';
import type {
  ClassWeightPolicy,
  ExperimentalModelId,
  MissingValuePolicy,
  PlattCalibratorArtifact,
} from './types.ts';

export const MIN_CALIBRATION_SAMPLES = 30;
export const MIN_CALIBRATION_GROUPS = 4;
export const MIN_CALIBRATION_PER_CLASS = 4;

export function applyPlattCalibration(
  logit: number,
  calibrator: PlattCalibratorArtifact
): number | null {
  if (
    calibrator.status !== 'AVAILABLE' ||
    calibrator.slope_a === null ||
    calibrator.intercept_c === null ||
    !Number.isFinite(logit)
  ) {
    return null;
  }
  return stableSigmoid(calibrator.slope_a * logit + calibrator.intercept_c);
}

/**
 * Generates leakage-safe group-partitioned out-of-fold logits inside the training set
 * (GroupKFold over group_id) so every training record's calibration logit is predicted
 * by a model trained strictly without that record's group.
 */
export function fitPlattCalibratorGroupedOOF(params: {
  trainRecords: PersistedFeatureRecord[];
  baseModelId: ExperimentalModelId;
  alpha: number;
  classWeightPolicy: ClassWeightPolicy;
  numFolds?: number;
  featureColumnsOverride?: string[];
  missingPolicy?: MissingValuePolicy;
}): PlattCalibratorArtifact {
  const {
    trainRecords,
    baseModelId,
    alpha,
    classWeightPolicy,
    featureColumnsOverride,
    missingPolicy = 'strict_complete_case',
  } = params;
  const distinctGroups = Array.from(new Set(trainRecords.map((r) => r.group_id))).sort();
  const posTotal = trainRecords.filter((r) => r.target_label === 1).length;
  const negTotal = trainRecords.filter((r) => r.target_label === 0).length;

  const unavailable = (reason: string): PlattCalibratorArtifact => ({
    status: 'UNAVAILABLE',
    method: 'platt_scaling',
    unavailable_reason: reason,
    slope_a: null,
    intercept_c: null,
    calibration_strategy: 'none',
    calibration_sample_count: trainRecords.length,
    calibration_group_count: distinctGroups.length,
    calibration_positive_count: posTotal,
    calibration_negative_count: negTotal,
    calibration_fingerprint: null,
    converged: false,
    calibrator_loss: null,
  });

  if (trainRecords.length < MIN_CALIBRATION_SAMPLES) {
    return unavailable(
      `Calibration operational safeguard unmet: ${trainRecords.length} eligible training records < minimum ${MIN_CALIBRATION_SAMPLES} required for grouped out-of-fold Platt scaling.`
    );
  }
  if (distinctGroups.length < MIN_CALIBRATION_GROUPS) {
    return unavailable(
      `Calibration operational safeguard unmet: ${distinctGroups.length} independent groups < minimum ${MIN_CALIBRATION_GROUPS} groups required.`
    );
  }
  if (posTotal < MIN_CALIBRATION_PER_CLASS || negTotal < MIN_CALIBRATION_PER_CLASS) {
    return unavailable(
      `Calibration requires >= ${MIN_CALIBRATION_PER_CLASS} samples per class (pos=${posTotal}, neg=${negTotal}).`
    );
  }

  const kFolds = Math.min(params.numFolds ?? 4, distinctGroups.length);
  if (kFolds < 2) {
    return unavailable('Need at least 2 independent group folds for out-of-fold calibration.');
  }

  // Deterministically assign sorted groups across k folds (stratifying positive-containing groups first)
  const groupHasPos = new Map<string, number>();
  for (const r of trainRecords) {
    if (r.target_label === 1) {
      groupHasPos.set(r.group_id, (groupHasPos.get(r.group_id) || 0) + 1);
    }
  }
  const orderedGroups = [...distinctGroups].sort((a, b) => {
    const diff = (groupHasPos.get(b) || 0) - (groupHasPos.get(a) || 0);
    return diff !== 0 ? diff : a.localeCompare(b);
  });

  const groupToFold = new Map<string, number>();
  orderedGroups.forEach((g, idx) => {
    groupToFold.set(g, idx % kFolds);
  });

  const oofLogits: number[] = [];
  const oofLabels: number[] = [];
  const oofSampleIds: string[] = [];

  for (let fold = 0; fold < kFolds; fold++) {
    const foldTrain = trainRecords.filter((r) => groupToFold.get(r.group_id) !== fold);
    const foldHoldout = trainRecords.filter((r) => groupToFold.get(r.group_id) === fold);
    if (foldHoldout.length === 0 || foldTrain.length === 0) continue;

    const foldPos = foldTrain.filter((r) => r.target_label === 1).length;
    const foldNeg = foldTrain.length - foldPos;
    if (foldPos === 0 || foldNeg === 0) {
      return unavailable(
        `GroupKFold ${fold} training subset lacked both classes (pos=${foldPos}, neg=${foldNeg}).`
      );
    }

    const prep = fitPreprocessor(
      foldTrain,
      baseModelId,
      missingPolicy,
      featureColumnsOverride
    );
    const xTr = foldTrain.map((r) => transformRecordWithPreprocessor(r, baseModelId, prep).scaled_values);
    const yTr = foldTrain.map((r) => r.target_label as number);

    let sampleWeights: number[] | undefined;
    if (classWeightPolicy === 'balanced') {
      const wPos = foldTrain.length / (2 * foldPos);
      const wNeg = foldTrain.length / (2 * foldNeg);
      sampleWeights = yTr.map((y) => (y === 1 ? wPos : wNeg));
    }

    const fit = trainLogisticRegression(xTr, yTr, {
      alpha,
      maxIterations: 300,
      sampleWeights,
    });

    for (const hRec of foldHoldout) {
      const tx = transformRecordWithPreprocessor(hRec, baseModelId, prep);
      if (!tx.valid) continue;
      const pred = predictProbability(tx.scaled_values, fit.weights, fit.intercept);
      if (Number.isFinite(pred.logit)) {
        oofLogits.push(pred.logit);
        oofLabels.push(hRec.target_label as number);
        oofSampleIds.push(hRec.sample_id);
      }
    }
  }

  return fitPlattOnPairs({
    logits: oofLogits,
    labels: oofLabels,
    sampleIds: oofSampleIds,
    groupCount: distinctGroups.length,
    strategy: 'grouped_out_of_fold',
  });
}

/**
 * Fits 2-parameter Platt scaling sigmoid(a * z + c) on explicit held-out (logit, label) pairs.
 */
export function fitPlattOnPairs(params: {
  logits: number[];
  labels: number[];
  sampleIds: string[];
  groupCount: number;
  strategy: 'grouped_out_of_fold' | 'dedicated_calibration_split';
}): PlattCalibratorArtifact {
  const { logits, labels, sampleIds, groupCount, strategy } = params;
  const pos = labels.filter((y) => y === 1).length;
  const neg = labels.length - pos;

  if (logits.length !== labels.length || logits.length === 0 || pos === 0 || neg === 0) {
    return {
      status: 'UNAVAILABLE',
      method: 'platt_scaling',
      unavailable_reason: `Calibration pairs lack both classes or valid logits (n=${logits.length}, pos=${pos}, neg=${neg}).`,
      slope_a: null,
      intercept_c: null,
      calibration_strategy: 'none',
      calibration_sample_count: logits.length,
      calibration_group_count: groupCount,
      calibration_positive_count: pos,
      calibration_negative_count: neg,
      calibration_fingerprint: null,
      converged: false,
      calibrator_loss: null,
    };
  }

  if (logits.some((z) => !Number.isFinite(z))) {
    return {
      status: 'UNAVAILABLE',
      method: 'platt_scaling',
      unavailable_reason: 'Calibration logits contain non-finite values.',
      slope_a: null,
      intercept_c: null,
      calibration_strategy: 'none',
      calibration_sample_count: logits.length,
      calibration_group_count: groupCount,
      calibration_positive_count: pos,
      calibration_negative_count: neg,
      calibration_fingerprint: null,
      converged: false,
      calibrator_loss: null,
    };
  }

  const X = logits.map((z) => [z]);
  const fit = trainLogisticRegression(X, labels, {
    alpha: 1e-2,
    maxIterations: 600,
    tolerance: 1e-6,
  });

  if (!fit.converged || !Number.isFinite(fit.weights[0]) || !Number.isFinite(fit.intercept)) {
    return {
      status: 'UNAVAILABLE',
      method: 'platt_scaling',
      unavailable_reason: 'Platt scaling optimizer did not converge cleanly.',
      slope_a: null,
      intercept_c: null,
      calibration_strategy: 'none',
      calibration_sample_count: logits.length,
      calibration_group_count: groupCount,
      calibration_positive_count: pos,
      calibration_negative_count: neg,
      calibration_fingerprint: null,
      converged: false,
      calibrator_loss: null,
    };
  }

  const calFingerprint = crypto
    .createHash('sha256')
    .update(JSON.stringify({ strategy, sampleIds: [...sampleIds].sort(), slope_a: fit.weights[0], intercept_c: fit.intercept }))
    .digest('hex');

  return {
    status: 'AVAILABLE',
    method: 'platt_scaling',
    unavailable_reason: null,
    slope_a: parseFloat(fit.weights[0].toFixed(8)),
    intercept_c: parseFloat(fit.intercept.toFixed(8)),
    calibration_strategy: strategy,
    calibration_sample_count: logits.length,
    calibration_group_count: groupCount,
    calibration_positive_count: pos,
    calibration_negative_count: neg,
    calibration_fingerprint: calFingerprint,
    converged: fit.converged,
    calibrator_loss: parseFloat(fit.final_loss.toFixed(8)),
  };
}
