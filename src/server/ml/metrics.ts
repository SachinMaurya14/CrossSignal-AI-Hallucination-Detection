/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Evaluation Metrics, Baselines & Validation-Only Threshold Selection
 * Handles single-class cohorts and zero denominators cleanly by returning null with reasons.
 */

import { trainLogisticRegression, predictProbability } from './logisticRegression.ts';
import type {
  CalibrationBinSummary,
  ConfusionMatrix,
  EvaluationMetricsReport,
  ThresholdPolicy,
  ThresholdSelectionArtifact,
} from './types.ts';

export function computeConfusionMatrix(
  yTrue: number[],
  probs: number[],
  threshold: number
): ConfusionMatrix {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    if (yTrue[i] === 1 && pred === 1) tp++;
    else if (yTrue[i] === 0 && pred === 1) fp++;
    else if (yTrue[i] === 0 && pred === 0) tn++;
    else fn++;
  }
  return { tp, fp, tn, fn };
}

/**
 * Exact tie-aware AUROC via average rank (equivalent to trapezoidal ROC AUC).
 */
export function computeAuroc(
  yTrue: number[],
  scores: number[]
): { value: number | null; reason?: string } {
  const nPos = yTrue.filter((y) => y === 1).length;
  const nNeg = yTrue.length - nPos;
  if (nPos === 0 || nNeg === 0) {
    return {
      value: null,
      reason: `AUROC undefined when cohort has only one class (pos=${nPos}, neg=${nNeg}).`,
    };
  }

  const indexed = scores.map((s, idx) => ({ s, y: yTrue[idx] }));
  indexed.sort((a, b) => a.s - b.s); // ascending

  let sumPosRanks = 0;
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].s === indexed[i].s) {
      j++;
    }
    const avgRank = (i + 1 + (j + 1)) / 2;
    for (let k = i; k <= j; k++) {
      if (indexed[k].y === 1) {
        sumPosRanks += avgRank;
      }
    }
    i = j + 1;
  }

  const auc = (sumPosRanks - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
  return { value: parseFloat(auc.toFixed(6)) };
}

/**
 * Step-wise Average Precision (area under precision-recall curve without optimistic interpolation).
 * AP = sum_k (R_k - R_{k-1}) * P_k evaluated over score groups sorted descending.
 */
export function computeAveragePrecision(
  yTrue: number[],
  scores: number[]
): { value: number | null; reason?: string } {
  const nPos = yTrue.filter((y) => y === 1).length;
  if (nPos === 0) {
    return { value: null, reason: 'Average Precision undefined when positive_count === 0.' };
  }

  const indexed = scores.map((s, idx) => ({ s, y: yTrue[idx] }));
  indexed.sort((a, b) => b.s - a.s); // descending

  let tp = 0;
  let fp = 0;
  let prevRecall = 0;
  let ap = 0;

  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].s === indexed[i].s) {
      j++;
    }
    for (let k = i; k <= j; k++) {
      if (indexed[k].y === 1) tp++;
      else fp++;
    }
    const precisionAtK = tp / (tp + fp);
    const recallAtK = tp / nPos;
    ap += (recallAtK - prevRecall) * precisionAtK;
    prevRecall = recallAtK;
    i = j + 1;
  }

  return { value: parseFloat(ap.toFixed(6)) };
}

export function computeExpectedCalibrationError(
  yTrue: number[],
  probs: number[],
  numBins: number = 10
): { ece: number | null; bins: CalibrationBinSummary[]; reason?: string } {
  if (yTrue.length === 0) {
    return { ece: null, bins: [], reason: 'ECE undefined for empty cohort.' };
  }
  const bins: CalibrationBinSummary[] = [];
  let ece = 0;
  const n = yTrue.length;

  for (let b = 0; b < numBins; b++) {
    const start = b / numBins;
    const end = (b + 1) / numBins;
    const indices: number[] = [];
    for (let i = 0; i < n; i++) {
      const p = probs[i];
      const inBin = b === numBins - 1 ? p >= start && p <= end : p >= start && p < end;
      if (inBin) indices.push(i);
    }

    if (indices.length === 0) {
      bins.push({
        bin_index: b,
        bin_start: parseFloat(start.toFixed(2)),
        bin_end: parseFloat(end.toFixed(2)),
        count: 0,
        mean_predicted_prob: null,
        empirical_positive_rate: null,
      });
    } else {
      const meanP = indices.reduce((acc, idx) => acc + probs[idx], 0) / indices.length;
      const empPos = indices.reduce((acc, idx) => acc + yTrue[idx], 0) / indices.length;
      ece += (indices.length / n) * Math.abs(empPos - meanP);
      bins.push({
        bin_index: b,
        bin_start: parseFloat(start.toFixed(2)),
        bin_end: parseFloat(end.toFixed(2)),
        count: indices.length,
        mean_predicted_prob: parseFloat(meanP.toFixed(6)),
        empirical_positive_rate: parseFloat(empPos.toFixed(6)),
      });
    }
  }

  return { ece: parseFloat(ece.toFixed(6)), bins };
}

export function evaluateBinaryPredictions(params: {
  splitName: string;
  probabilitySource: EvaluationMetricsReport['probability_source'];
  yTrue: number[];
  probs: number[];
  threshold: number;
}): EvaluationMetricsReport {
  const { splitName, probabilitySource, yTrue, probs, threshold } = params;
  const n = yTrue.length;
  const undefinedReasons: Record<string, string> = {};

  if (n === 0 || n !== probs.length) {
    return {
      split_name: splitName,
      probability_source: probabilitySource,
      sample_count: n,
      positive_count: 0,
      negative_count: 0,
      prevalence: null,
      threshold_used: threshold,
      confusion_matrix: { tp: 0, fp: 0, tn: 0, fn: 0 },
      accuracy: null,
      balanced_accuracy: null,
      precision: null,
      recall: null,
      f1_score: null,
      specificity: null,
      auroc: null,
      average_precision: null,
      log_loss: null,
      brier_score: null,
      ece_10_bins: null,
      calibration_bins: [],
      undefined_metric_reasons: { all: 'Empty or mismatched prediction vector.' },
    };
  }

  const posCount = yTrue.filter((y) => y === 1).length;
  const negCount = n - posCount;
  const cm = computeConfusionMatrix(yTrue, probs, threshold);

  const accuracy = (cm.tp + cm.tn) / n;

  let precision: number | null = null;
  if (cm.tp + cm.fp > 0) {
    precision = cm.tp / (cm.tp + cm.fp);
  } else {
    undefinedReasons.precision = 'Zero predicted positives (TP + FP = 0).';
  }

  let recall: number | null = null;
  if (cm.tp + cm.fn > 0) {
    recall = cm.tp / (cm.tp + cm.fn);
  } else {
    undefinedReasons.recall = 'Zero actual positives (TP + FN = 0).';
  }

  let specificity: number | null = null;
  if (cm.tn + cm.fp > 0) {
    specificity = cm.tn / (cm.tn + cm.fp);
  } else {
    undefinedReasons.specificity = 'Zero actual negatives (TN + FP = 0).';
  }

  let f1: number | null = null;
  if (precision !== null && recall !== null && precision + recall > 0) {
    f1 = (2 * precision * recall) / (precision + recall);
  } else {
    undefinedReasons.f1_score = 'Precision or recall undefined or both zero.';
  }

  let balancedAccuracy: number | null = null;
  if (recall !== null && specificity !== null) {
    balancedAccuracy = (recall + specificity) / 2;
  } else {
    undefinedReasons.balanced_accuracy = 'Requires both positive and negative classes.';
  }

  const aurocRes = computeAuroc(yTrue, probs);
  if (aurocRes.reason) undefinedReasons.auroc = aurocRes.reason;

  const apRes = computeAveragePrecision(yTrue, probs);
  if (apRes.reason) undefinedReasons.average_precision = apRes.reason;

  let logLoss = 0;
  let brier = 0;
  const eps = 1e-15;
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]));
    const y = yTrue[i];
    logLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    brier += (probs[i] - y) * (probs[i] - y);
  }
  logLoss /= n;
  brier /= n;

  const eceRes = computeExpectedCalibrationError(yTrue, probs, 10);

  return {
    split_name: splitName,
    probability_source: probabilitySource,
    sample_count: n,
    positive_count: posCount,
    negative_count: negCount,
    prevalence: parseFloat((posCount / n).toFixed(6)),
    threshold_used: threshold,
    confusion_matrix: cm,
    accuracy: parseFloat(accuracy.toFixed(6)),
    balanced_accuracy: balancedAccuracy !== null ? parseFloat(balancedAccuracy.toFixed(6)) : null,
    precision: precision !== null ? parseFloat(precision.toFixed(6)) : null,
    recall: recall !== null ? parseFloat(recall.toFixed(6)) : null,
    f1_score: f1 !== null ? parseFloat(f1.toFixed(6)) : null,
    specificity: specificity !== null ? parseFloat(specificity.toFixed(6)) : null,
    auroc: aurocRes.value,
    average_precision: apRes.value,
    log_loss: parseFloat(logLoss.toFixed(6)),
    brier_score: parseFloat(brier.toFixed(6)),
    ece_10_bins: eceRes.ece,
    calibration_bins: eceRes.bins,
    undefined_metric_reasons: undefinedReasons,
  };
}

/**
 * Selects classification threshold strictly on validation data.
 * Falls back cleanly to 0.5 when validation lacks both classes.
 */
export function selectDecisionThresholdOnValidation(
  yVal: number[],
  pVal: number[],
  policy: ThresholdPolicy = 'val_max_f1'
): ThresholdSelectionArtifact {
  if (policy === 'fixed_0_5') {
    return {
      policy,
      selected_threshold: 0.5,
      selected_on_split: yVal.length > 0 ? 'validation' : 'default_fallback',
      validation_sample_count: yVal.length,
      criterion_value: null,
      notes: 'Fixed 0.5 reference decision threshold.',
    };
  }

  const nPos = yVal.filter((y) => y === 1).length;
  const nNeg = yVal.length - nPos;
  if (yVal.length === 0 || nPos === 0 || nNeg === 0) {
    return {
      policy,
      selected_threshold: 0.5,
      selected_on_split: 'default_fallback',
      validation_sample_count: yVal.length,
      criterion_value: null,
      notes: `Validation partition lacks both classes (pos=${nPos}, neg=${nNeg}); fell back to fixed 0.5 threshold.`,
    };
  }

  const candidateThresholds = Array.from(
    new Set([0.5, ...pVal.map((p) => parseFloat(p.toFixed(6)))])
  ).sort((a, b) => a - b);

  let bestThreshold = 0.5;
  let bestScore = -1;

  for (const th of candidateThresholds) {
    const rep = evaluateBinaryPredictions({
      splitName: 'validation',
      probabilitySource: 'raw_sigmoid',
      yTrue: yVal,
      probs: pVal,
      threshold: th,
    });

    let score = -1;
    if (policy === 'val_max_f1') {
      score = rep.f1_score ?? -1;
    } else if (policy === 'val_max_balanced_accuracy') {
      score = rep.balanced_accuracy ?? -1;
    } else if (policy === 'val_precision_floor') {
      const prec = rep.precision ?? 0;
      const rec = rep.recall ?? 0;
      score = prec >= 0.5 ? rec + prec * 1e-4 : -1;
    }

    if (score > bestScore || (score === bestScore && Math.abs(th - 0.5) < Math.abs(bestThreshold - 0.5))) {
      bestScore = score;
      bestThreshold = th;
    }
  }

  return {
    policy,
    selected_threshold: parseFloat(bestThreshold.toFixed(6)),
    selected_on_split: 'validation',
    validation_sample_count: yVal.length,
    criterion_value: bestScore >= 0 ? parseFloat(bestScore.toFixed(6)) : null,
    notes: `Selected strictly on validation partition (n=${yVal.length}, pos=${nPos}, neg=${nNeg}) maximizing ${policy}.`,
  };
}

/**
 * Evaluates simple non-relational baselines derived strictly from training data on validation data.
 */
export function evaluateBaselinesOnSplit(params: {
  splitName: string;
  yTrain: number[];
  lengthsTrain: number[];
  yEval: number[];
  lengthsEval: number[];
}): {
  majority_class: EvaluationMetricsReport | null;
  constant_prevalence: EvaluationMetricsReport | null;
  response_length_only: EvaluationMetricsReport | null;
} {
  const { splitName, yTrain, lengthsTrain, yEval, lengthsEval } = params;
  if (yTrain.length === 0 || yEval.length === 0) {
    return {
      majority_class: null,
      constant_prevalence: null,
      response_length_only: null,
    };
  }

  const trainPos = yTrain.filter((y) => y === 1).length;
  const trainPrev = trainPos / yTrain.length;
  const majorityProb = trainPrev >= 0.5 ? 1.0 : 0.0;

  const majority_class = evaluateBinaryPredictions({
    splitName,
    probabilitySource: 'baseline_majority',
    yTrue: yEval,
    probs: yEval.map(() => majorityProb),
    threshold: 0.5,
  });

  const constant_prevalence = evaluateBinaryPredictions({
    splitName,
    probabilitySource: 'baseline_constant',
    yTrue: yEval,
    probs: yEval.map(() => trainPrev),
    threshold: 0.5,
  });

  let response_length_only: EvaluationMetricsReport | null = null;
  const hasBothTrain = trainPos > 0 && trainPos < yTrain.length;
  if (hasBothTrain && lengthsTrain.length === yTrain.length && lengthsEval.length === yEval.length) {
    const meanLen = lengthsTrain.reduce((a, b) => a + b, 0) / lengthsTrain.length;
    const stdLen = Math.sqrt(
      lengthsTrain.reduce((acc, l) => acc + (l - meanLen) * (l - meanLen), 0) / lengthsTrain.length
    );
    if (stdLen > 1e-12) {
      try {
        const xTr = lengthsTrain.map((l) => [(l - meanLen) / stdLen]);
        const fit = trainLogisticRegression(xTr, yTrain, { alpha: 1.0, maxIterations: 200 });
        const probsEval = lengthsEval.map(
          (l) => predictProbability([(l - meanLen) / stdLen], fit.weights, fit.intercept).probability
        );
        response_length_only = evaluateBinaryPredictions({
          splitName,
          probabilitySource: 'baseline_length',
          yTrue: yEval,
          probs: probsEval,
          threshold: 0.5,
        });
      } catch {
        response_length_only = null;
      }
    }
  }

  return { majority_class, constant_prevalence, response_length_only };
}
