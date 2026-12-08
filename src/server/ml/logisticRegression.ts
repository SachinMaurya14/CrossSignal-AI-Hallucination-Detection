/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.2 Deterministic L2-Regularized Binary Logistic Regression
 *
 * Objective:
 *   L(w, b) = (1 / sum_i s_i) * sum_i s_i * BCE(y_i, w·x_i + b) + (alpha / 2) * ||w||_2^2
 *   where BCE(y, z) = max(z, 0) - z*y + log(1 + exp(-|z|))
 *   Bias b is NOT regularized (explicitly documented).
 *
 * Optimizer:
 *   Deterministic full-batch Gradient Descent with Armijo backtracking line search.
 */

import type { LogisticRegressionResult, LogisticRegressionTrainingConfig } from './types.ts';

/**
 * Numerically stable logistic sigmoid avoiding Math.exp overflow for extreme logits.
 */
export function stableSigmoid(z: number): number {
  if (!Number.isFinite(z)) {
    throw new Error(`Non-finite logit encountered in sigmoid: ${String(z)}`);
  }
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

/**
 * Numerically stable binary cross-entropy loss directly from logit z and binary label y in {0, 1}.
 * BCE(y, z) = log(1 + exp(z)) - y*z = max(z, 0) - y*z + log1p(exp(-|z|))
 */
export function stableBinaryCrossEntropyFromLogit(y: number, z: number): number {
  if (y !== 0 && y !== 1) {
    throw new Error(`Invalid binary label ${String(y)}; expected 0 or 1.`);
  }
  if (!Number.isFinite(z)) {
    throw new Error(`Non-finite logit in BCE: ${String(z)}`);
  }
  const absZ = Math.abs(z);
  return Math.max(z, 0) - y * z + Math.log1p(Math.exp(-absZ));
}

export function validateTrainingInputs(
  X: number[][],
  y: number[],
  sampleWeights?: number[]
): { n: number; d: number; weights: number[]; weightSum: number } {
  if (!Array.isArray(X) || !Array.isArray(y) || X.length === 0) {
    throw new Error('Training feature matrix X and labels y must be non-empty arrays.');
  }
  if (X.length !== y.length) {
    throw new Error(`Sample count mismatch: X has ${X.length} rows, y has ${y.length} labels.`);
  }
  const d = X[0]?.length ?? 0;
  if (d === 0) {
    throw new Error('Feature vectors must have at least 1 feature dimension.');
  }

  const weights: number[] = [];
  let weightSum = 0;

  for (let i = 0; i < X.length; i++) {
    const row = X[i];
    if (!Array.isArray(row) || row.length !== d) {
      throw new Error(`Malformed feature row at index ${i}: expected length ${d}.`);
    }
    for (let j = 0; j < d; j++) {
      if (typeof row[j] !== 'number' || !Number.isFinite(row[j])) {
        throw new Error(`Non-finite or invalid feature value at (${i}, ${j}): ${String(row[j])}.`);
      }
    }
    const label = y[i];
    if (label !== 0 && label !== 1) {
      throw new Error(`Invalid target label at index ${i}: expected 0 or 1, got ${String(label)}.`);
    }
    const w = sampleWeights ? sampleWeights[i] : 1.0;
    if (typeof w !== 'number' || !Number.isFinite(w) || w <= 0) {
      throw new Error(`Invalid positive sample weight at index ${i}: ${String(w)}.`);
    }
    weights.push(w);
    weightSum += w;
  }

  return { n: X.length, d, weights, weightSum };
}

/**
 * Evaluates exact L2-regularized objective L(w, b) and analytical gradients dL/dw, dL/db.
 */
export function evaluateObjectiveAndGradient(
  X: number[][],
  y: number[],
  w: number[],
  b: number,
  alpha: number,
  sampleWeights?: number[]
): { loss: number; gradW: number[]; gradB: number } {
  const { n, d, weights, weightSum } = validateTrainingInputs(X, y, sampleWeights);
  if (w.length !== d) {
    throw new Error(`Weight vector length (${w.length}) does not match feature dimension (${d}).`);
  }
  if (!Number.isFinite(alpha) || alpha < 0) {
    throw new Error(`L2 regularization strength alpha must be >= 0, got ${String(alpha)}.`);
  }

  let dataLoss = 0;
  const gradW = new Array<number>(d).fill(0);
  let gradB = 0;

  for (let i = 0; i < n; i++) {
    const row = X[i];
    let z = b;
    for (let j = 0; j < d; j++) {
      z += w[j] * row[j];
    }
    const p = stableSigmoid(z);
    const wi = weights[i];
    dataLoss += wi * stableBinaryCrossEntropyFromLogit(y[i], z);

    const err = wi * (p - y[i]);
    gradB += err;
    for (let j = 0; j < d; j++) {
      gradW[j] += err * row[j];
    }
  }

  dataLoss /= weightSum;
  gradB /= weightSum;
  for (let j = 0; j < d; j++) {
    gradW[j] = gradW[j] / weightSum + alpha * w[j];
  }

  let l2Penalty = 0;
  for (let j = 0; j < d; j++) {
    l2Penalty += w[j] * w[j];
  }
  l2Penalty *= 0.5 * alpha;

  return {
    loss: dataLoss + l2Penalty,
    gradW,
    gradB,
  };
}

/**
 * Central finite-difference numerical gradient check helper for testing & verification.
 */
export function computeNumericalGradientFiniteDiff(
  X: number[][],
  y: number[],
  w: number[],
  b: number,
  alpha: number,
  eps: number = 1e-6,
  sampleWeights?: number[]
): { gradW: number[]; gradB: number } {
  const gradW = new Array<number>(w.length).fill(0);
  for (let j = 0; j < w.length; j++) {
    const wPlus = [...w];
    const wMinus = [...w];
    wPlus[j] += eps;
    wMinus[j] -= eps;
    const lPlus = evaluateObjectiveAndGradient(X, y, wPlus, b, alpha, sampleWeights).loss;
    const lMinus = evaluateObjectiveAndGradient(X, y, wMinus, b, alpha, sampleWeights).loss;
    gradW[j] = (lPlus - lMinus) / (2 * eps);
  }
  const bPlus = evaluateObjectiveAndGradient(X, y, w, b + eps, alpha, sampleWeights).loss;
  const bMinus = evaluateObjectiveAndGradient(X, y, w, b - eps, alpha, sampleWeights).loss;
  return { gradW, gradB: (bPlus - bMinus) / (2 * eps) };
}

/**
 * Fits L2-regularized binary logistic regression deterministically via Armijo backtracking GD.
 */
export function trainLogisticRegression(
  X: number[][],
  y: number[],
  options?: {
    alpha?: number;
    maxIterations?: number;
    tolerance?: number;
    learningRateInitial?: number;
    sampleWeights?: number[];
    classWeightPolicy?: 'none' | 'balanced';
    classWeights?: { negative: number; positive: number };
  }
): LogisticRegressionResult {
  const { d } = validateTrainingInputs(X, y, options?.sampleWeights);

  const hasPos = y.some((v) => v === 1);
  const hasNeg = y.some((v) => v === 0);
  if (!hasPos || !hasNeg) {
    throw new Error('SINGLE_CLASS_TRAINING_DATA: Logistic regression requires both positive (1) and negative (0) labels.');
  }

  const alpha = options?.alpha ?? 1.0;
  if (!Number.isFinite(alpha) || alpha < 0) {
    throw new Error(`Invalid L2 alpha=${String(alpha)}; expected finite >= 0.`);
  }
  const maxIterations = options?.maxIterations ?? 400;
  const tolerance = options?.tolerance ?? 1e-7;
  const lrInit = options?.learningRateInitial ?? 1.0;

  let w = new Array<number>(d).fill(0);
  let b = 0;

  let current = evaluateObjectiveAndGradient(X, y, w, b, alpha, options?.sampleWeights);
  const initialLoss = current.loss;
  const lossHistory: number[] = [parseFloat(initialLoss.toFixed(8))];

  let converged = false;
  let iter = 0;
  let stepSize = lrInit;

  const computeGradNorm = (gw: number[], gb: number) =>
    Math.sqrt(gw.reduce((acc, g) => acc + g * g, gb * gb));

  let gradNorm = computeGradNorm(current.gradW, current.gradB);

  for (iter = 1; iter <= maxIterations; iter++) {
    if (gradNorm <= tolerance) {
      converged = true;
      break;
    }

    const gradSq = gradNorm * gradNorm;
    let candidateStep = Math.max(stepSize, 1e-4);
    let accepted = false;
    let nextW = w;
    let nextB = b;
    let nextEval = current;

    // Armijo backtracking line search guaranteeing strict descent
    for (let ls = 0; ls < 40; ls++) {
      const trialW = w.map((wj, j) => wj - candidateStep * current.gradW[j]);
      const trialB = b - candidateStep * current.gradB;
      const trialEval = evaluateObjectiveAndGradient(X, y, trialW, trialB, alpha, options?.sampleWeights);

      if (trialEval.loss <= current.loss - 1e-4 * candidateStep * gradSq) {
        nextW = trialW;
        nextB = trialB;
        nextEval = trialEval;
        accepted = true;
        // Gently expand step on smooth acceptance for fast convergence
        stepSize = Math.min(candidateStep * 1.25, 8.0);
        break;
      }
      candidateStep *= 0.5;
    }

    if (!accepted) {
      converged = gradNorm < 1e-4;
      break;
    }

    const lossDelta = Math.abs(current.loss - nextEval.loss);
    w = nextW;
    b = nextB;
    current = nextEval;
    gradNorm = computeGradNorm(current.gradW, current.gradB);
    lossHistory.push(parseFloat(current.loss.toFixed(8)));

    if (gradNorm <= tolerance || lossDelta <= tolerance * 1e-2) {
      converged = true;
      break;
    }
  }

  const config: LogisticRegressionTrainingConfig = {
    alpha,
    regularize_intercept: false,
    learning_rate_initial: lrInit,
    max_iterations: maxIterations,
    tolerance,
    class_weight_policy: options?.classWeightPolicy ?? 'none',
    class_weights: options?.classWeights ?? { negative: 1.0, positive: 1.0 },
  };

  return {
    weights: w,
    intercept: b,
    iterations: iter > maxIterations ? maxIterations : iter,
    converged,
    initial_loss: initialLoss,
    final_loss: current.loss,
    gradient_norm: gradNorm,
    loss_history: lossHistory,
    optimizer: 'full_batch_armijo_gd',
    initialization: 'zeros',
    config,
  };
}

export function computeLogit(x: number[], weights: number[], intercept: number): number {
  if (x.length !== weights.length) {
    throw new Error(`Feature dimension mismatch: expected ${weights.length}, received ${x.length}.`);
  }
  let z = intercept;
  for (let j = 0; j < x.length; j++) {
    z += weights[j] * x[j];
  }
  return z;
}

export function predictProbability(x: number[], weights: number[], intercept: number): {
  logit: number;
  probability: number;
} {
  const logit = computeLogit(x, weights, intercept);
  return {
    logit,
    probability: stableSigmoid(logit),
  };
}
