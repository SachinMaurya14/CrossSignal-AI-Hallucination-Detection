/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Grouped Paired Bootstrap Uncertainty & Within-Response Alignment Permutation Controls
 * Operates strictly on persisted development/validation records without accessing held-out test partitions.
 */

import type { PersistedFeatureRecord } from '../research/featureStore.ts';
import { extractSampleFeatures } from '../features.ts';
import type { UnitSignals } from '../types.ts';
import { predictProbability, trainLogisticRegression } from './logisticRegression.ts';
import { evaluateBinaryPredictions } from './metrics.ts';
import {
  fitPreprocessor,
  selectCompleteRecordsForModel,
  transformRecordWithPreprocessor,
} from './preprocessing.ts';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function quantile(sorted: number[], q: number): number | null {
  if (sorted.length === 0) return null;
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export interface GroupedPairedBootstrapResult {
  available: boolean;
  reason: string;
  total_draws: number;
  valid_draws: number;
  group_count: number;
  sample_count: number;
  observed_delta_ll_m4_minus_m6: number | null;
  observed_delta_auroc_m6_minus_m4: number | null;
  delta_ll_mean: number | null;
  delta_ll_ci95: [number, number] | null;
  delta_auroc_mean: number | null;
  delta_auroc_ci95: [number, number] | null;
  proportion_m6_lower_log_loss: number | null;
}

export function computeGroupedPairedBootstrap(params: {
  predictions: Array<{ group_id: string; y_true: 0 | 1; p_m4: number; p_m6: number }>;
  numBootstrap?: number;
  seed?: number;
}): GroupedPairedBootstrapResult {
  const { predictions, numBootstrap = 400, seed = 20261208 } = params;
  const byGroup = new Map<string, Array<{ y_true: 0 | 1; p_m4: number; p_m6: number }>>();
  for (const row of predictions) {
    const arr = byGroup.get(row.group_id) || [];
    arr.push({ y_true: row.y_true, p_m4: row.p_m4, p_m6: row.p_m6 });
    byGroup.set(row.group_id, arr);
  }
  const groupKeys = Array.from(byGroup.keys()).sort();

  if (groupKeys.length < 2 || predictions.length < 4) {
    return {
      available: false,
      reason: `Insufficient groups (${groupKeys.length}) or samples (${predictions.length}) for grouped bootstrap.`,
      total_draws: numBootstrap,
      valid_draws: 0,
      group_count: groupKeys.length,
      sample_count: predictions.length,
      observed_delta_ll_m4_minus_m6: null,
      observed_delta_auroc_m6_minus_m4: null,
      delta_ll_mean: null,
      delta_ll_ci95: null,
      delta_auroc_mean: null,
      delta_auroc_ci95: null,
      proportion_m6_lower_log_loss: null,
    };
  }

  const obsY = predictions.map((p) => p.y_true);
  const obsRep4 = evaluateBinaryPredictions({
    splitName: 'bootstrap_obs',
    probabilitySource: 'raw_sigmoid',
    yTrue: obsY,
    probs: predictions.map((p) => p.p_m4),
    threshold: 0.5,
  });
  const obsRep6 = evaluateBinaryPredictions({
    splitName: 'bootstrap_obs',
    probabilitySource: 'raw_sigmoid',
    yTrue: obsY,
    probs: predictions.map((p) => p.p_m6),
    threshold: 0.5,
  });
  const obsDeltaLL =
    obsRep4.log_loss !== null && obsRep6.log_loss !== null
      ? parseFloat((obsRep4.log_loss - obsRep6.log_loss).toFixed(6))
      : null;
  const obsDeltaAuc =
    obsRep4.auroc !== null && obsRep6.auroc !== null
      ? parseFloat((obsRep6.auroc - obsRep4.auroc).toFixed(6))
      : null;

  const rng = mulberry32(seed);
  const deltaLLs: number[] = [];
  const deltaAucs: number[] = [];
  let m6BetterCount = 0;

  for (let b = 0; b < numBootstrap; b++) {
    const bY: number[] = [];
    const bM4: number[] = [];
    const bM6: number[] = [];
    for (let gIdx = 0; gIdx < groupKeys.length; gIdx++) {
      const pickedKey = groupKeys[Math.floor(rng() * groupKeys.length)];
      const rows = byGroup.get(pickedKey)!;
      for (const r of rows) {
        bY.push(r.y_true);
        bM4.push(r.p_m4);
        bM6.push(r.p_m6);
      }
    }
    const pos = bY.filter((v) => v === 1).length;
    if (pos === 0 || pos === bY.length) continue;

    const r4 = evaluateBinaryPredictions({
      splitName: 'bootstrap_draw',
      probabilitySource: 'raw_sigmoid',
      yTrue: bY,
      probs: bM4,
      threshold: 0.5,
    });
    const r6 = evaluateBinaryPredictions({
      splitName: 'bootstrap_draw',
      probabilitySource: 'raw_sigmoid',
      yTrue: bY,
      probs: bM6,
      threshold: 0.5,
    });

    if (r4.log_loss !== null && r6.log_loss !== null) {
      const dll = r4.log_loss - r6.log_loss;
      deltaLLs.push(dll);
      if (dll > 0) m6BetterCount++;
    }
    if (r4.auroc !== null && r6.auroc !== null) {
      deltaAucs.push(r6.auroc - r4.auroc);
    }
  }

  deltaLLs.sort((a, b) => a - b);
  deltaAucs.sort((a, b) => a - b);

  const meanArr = (arr: number[]) =>
    arr.length > 0 ? parseFloat((arr.reduce((s, v) => s + v, 0) / arr.length).toFixed(6)) : null;

  const llLo = quantile(deltaLLs, 0.025);
  const llHi = quantile(deltaLLs, 0.975);
  const aucLo = quantile(deltaAucs, 0.025);
  const aucHi = quantile(deltaAucs, 0.975);

  return {
    available: deltaLLs.length > 0,
    reason:
      groupKeys.length < 10
        ? `Grouped bootstrap over ${groupKeys.length} validation groups (${predictions.length} samples); small group count produces wide confidence intervals.`
        : `Grouped bootstrap over ${groupKeys.length} validation groups (${predictions.length} samples).`,
    total_draws: numBootstrap,
    valid_draws: deltaLLs.length,
    group_count: groupKeys.length,
    sample_count: predictions.length,
    observed_delta_ll_m4_minus_m6: obsDeltaLL,
    observed_delta_auroc_m6_minus_m4: obsDeltaAuc,
    delta_ll_mean: meanArr(deltaLLs),
    delta_ll_ci95:
      llLo !== null && llHi !== null ? [parseFloat(llLo.toFixed(6)), parseFloat(llHi.toFixed(6))] : null,
    delta_auroc_mean: meanArr(deltaAucs),
    delta_auroc_ci95:
      aucLo !== null && aucHi !== null ? [parseFloat(aucLo.toFixed(6)), parseFloat(aucHi.toFixed(6))] : null,
    proportion_m6_lower_log_loss:
      deltaLLs.length > 0 ? parseFloat((m6BetterCount / deltaLLs.length).toFixed(4)) : null,
  };
}

export interface AlignmentPermutationControlResult {
  available: boolean;
  reason: string;
  permutation_count: number;
  val_sample_count: number;
  val_group_count: number;
  m4_val_log_loss: number | null;
  m6_observed_val_log_loss: number | null;
  m6_permuted_val_log_loss_mean: number | null;
  delta_ll_permuted_minus_observed: number | null; // positive => observed alignment beats broken alignment
  proportion_observed_beats_permuted: number | null;
}

function permuteWithinResponseAlignment(
  rec: PersistedFeatureRecord,
  rng: () => number,
  lambda: number
): PersistedFeatureRecord {
  // Keep unit 0 at index 0 (t=0 boundary has S_0=null); permute T_t alignment across units t >= 1
  // so marginal B summaries remain strictly invariant while cross-signal pairing R is shuffled.
  const units = rec.units;
  if (units.length < 3) return rec;

  const structuralPool = units.slice(1).map((u) => u.structural);
  for (let i = structuralPool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = structuralPool[i];
    structuralPool[i] = structuralPool[j];
    structuralPool[j] = tmp;
  }

  const permutedUnits: UnitSignals[] = units.map((u, idx) =>
    idx === 0 ? u : { ...u, structural: structuralPool[idx - 1] }
  );

  const recomputed = extractSampleFeatures(rec.sample_id, permutedUnits, {
    preferred_config: rec.feature_config_id,
    lambda,
  });

  const predictors_B: Record<string, number | null> = {};
  const predictors_R: Record<string, number | null> = {};
  for (const [k, v] of Object.entries(recomputed.B)) {
    if (k.startsWith('B_')) predictors_B[k] = typeof v === 'number' && Number.isFinite(v) ? v : null;
  }
  for (const [k, v] of Object.entries(recomputed.R)) {
    if (k.startsWith('R_')) predictors_R[k] = typeof v === 'number' && Number.isFinite(v) ? v : null;
  }

  return {
    ...rec,
    units: permutedUnits,
    features: recomputed,
    predictors_B,
    predictors_R,
  };
}

export function computePairedDevUncertaintyAndPermutationControls(params: {
  devRecords: PersistedFeatureRecord[];
  alpha?: number;
  lambda?: number;
  numBootstrap?: number;
  numPermutations?: number;
  seed?: number;
}): {
  paired_bootstrap: GroupedPairedBootstrapResult;
  alignment_permutation: AlignmentPermutationControlResult;
} {
  const {
    devRecords,
    alpha = 1.0,
    lambda = 1.0,
    numBootstrap = 400,
    numPermutations = 60,
    seed = 20261208,
  } = params;

  const leakedTest = devRecords.find((r) => r.split_assignment === 'test');
  if (leakedTest) {
    throw new Error(`LOCKED_TEST_VIOLATION: Record "${leakedTest.sample_id}" has split="test".`);
  }

  const m6Sel = selectCompleteRecordsForModel(devRecords, 'M6-ST', 'strict_complete_case').eligible;
  const m4Sel = selectCompleteRecordsForModel(devRecords, 'M4-ST', 'strict_complete_case').eligible;
  const m4Set = new Set(m4Sel.map((r) => r.sample_id));
  const common = m6Sel.filter((r) => m4Set.has(r.sample_id));

  const trainRecs = common.filter((r) => r.split_assignment === 'train');
  const valRecs = common.filter((r) => r.split_assignment === 'validation');
  const valGroupCount = new Set(valRecs.map((r) => r.group_id)).size;
  const valPosCount = valRecs.filter((r) => r.target_label === 1).length;
  const hasSufficientStandardSplit =
    trainRecs.length >= 6 &&
    valRecs.length >= 4 &&
    valGroupCount >= 2 &&
    valPosCount > 0 &&
    valPosCount < valRecs.length;

  if (!hasSufficientStandardSplit) {
    // Fallback strictly within surviving training-split records via leakage-free
    // leave-one-group-out (grouped out-of-fold) cross-validation when validation split alone is incomplete.
    // Strictly preserves both validation isolation and locked-test isolation.
    const devGroupIds = Array.from(new Set(trainRecs.map((r) => r.group_id))).sort();
    const devPosTotal = trainRecs.filter((r) => r.target_label === 1).length;
    if (
      trainRecs.length >= 10 &&
      devGroupIds.length >= 3 &&
      devPosTotal >= 2 &&
      devPosTotal <= trainRecs.length - 2
    ) {
      const oofPredictions: Array<{
        record: PersistedFeatureRecord;
        group_id: string;
        y_true: 0 | 1;
        p_m4: number;
        p_m6: number;
        foldPrepM6: ReturnType<typeof fitPreprocessor>;
        foldFitM6: ReturnType<typeof trainLogisticRegression>;
      }> = [];

      for (const heldOutGroup of devGroupIds) {
        const foldTrain = trainRecs.filter((r) => r.group_id !== heldOutGroup);
        const foldVal = trainRecs.filter((r) => r.group_id === heldOutGroup);
        const foldPos = foldTrain.filter((r) => r.target_label === 1).length;
        if (foldTrain.length < 6 || foldPos === 0 || foldPos === foldTrain.length) continue;

        const foldPrepM4 = fitPreprocessor(foldTrain, 'M4-ST', 'strict_complete_case');
        const foldPrepM6 = fitPreprocessor(foldTrain, 'M6-ST', 'strict_complete_case');
        const yFoldTrain = foldTrain.map((r) => r.target_label as number);

        const foldFitM4 = trainLogisticRegression(
          foldTrain.map((r) => transformRecordWithPreprocessor(r, 'M4-ST', foldPrepM4).scaled_values),
          yFoldTrain,
          { alpha, maxIterations: 400, tolerance: 1e-7, classWeightPolicy: 'none' }
        );
        const foldFitM6 = trainLogisticRegression(
          foldTrain.map((r) => transformRecordWithPreprocessor(r, 'M6-ST', foldPrepM6).scaled_values),
          yFoldTrain,
          { alpha, maxIterations: 400, tolerance: 1e-7, classWeightPolicy: 'none' }
        );

        for (const r of foldVal) {
          const p4 = predictProbability(
            transformRecordWithPreprocessor(r, 'M4-ST', foldPrepM4).scaled_values,
            foldFitM4.weights,
            foldFitM4.intercept
          ).probability;
          const p6 = predictProbability(
            transformRecordWithPreprocessor(r, 'M6-ST', foldPrepM6).scaled_values,
            foldFitM6.weights,
            foldFitM6.intercept
          ).probability;
          oofPredictions.push({
            record: r,
            group_id: r.group_id,
            y_true: r.target_label as 0 | 1,
            p_m4: p4,
            p_m6: p6,
            foldPrepM6,
            foldFitM6,
          });
        }
      }

      const oofGroupCount = new Set(oofPredictions.map((p) => p.group_id)).size;
      const oofPos = oofPredictions.filter((p) => p.y_true === 1).length;
      if (oofPredictions.length >= 10 && oofGroupCount >= 3 && oofPos > 0 && oofPos < oofPredictions.length) {
        const oofBootstrap = computeGroupedPairedBootstrap({
          predictions: oofPredictions.map(({ group_id, y_true, p_m4, p_m6 }) => ({
            group_id,
            y_true,
            p_m4,
            p_m6,
          })),
          numBootstrap,
          seed,
        });
        oofBootstrap.reason = `Reproducible on-disk dev-train cohort (${oofPredictions.length} surviving train records across ${oofGroupCount} prompt groups via leakage-free grouped out-of-fold evaluation; validation & locked test partitions excluded; distinct from historical 63/24 protocol snapshot).`;

        const oofY = oofPredictions.map((p) => p.y_true);
        const obsM4Rep = evaluateBinaryPredictions({
          splitName: 'dev_oof',
          probabilitySource: 'raw_sigmoid',
          yTrue: oofY,
          probs: oofPredictions.map((p) => p.p_m4),
          threshold: 0.5,
        });
        const obsM6Rep = evaluateBinaryPredictions({
          splitName: 'dev_oof',
          probabilitySource: 'raw_sigmoid',
          yTrue: oofY,
          probs: oofPredictions.map((p) => p.p_m6),
          threshold: 0.5,
        });

        const rng = mulberry32(seed + 77);
        const permutedLosses: number[] = [];
        let obsBetterCount = 0;

        for (let p = 0; p < numPermutations; p++) {
          const permProbs: number[] = [];
          let validAll = true;
          for (const item of oofPredictions) {
            const permRec = permuteWithinResponseAlignment(item.record, rng, lambda);
            const tx = transformRecordWithPreprocessor(permRec, 'M6-ST', item.foldPrepM6);
            if (!tx.valid) {
              validAll = false;
              break;
            }
            permProbs.push(
              predictProbability(tx.scaled_values, item.foldFitM6.weights, item.foldFitM6.intercept)
                .probability
            );
          }
          if (!validAll) continue;
          const permRep = evaluateBinaryPredictions({
            splitName: 'dev_oof_perm',
            probabilitySource: 'raw_sigmoid',
            yTrue: oofY,
            probs: permProbs,
            threshold: 0.5,
          });
          if (permRep.log_loss !== null) {
            permutedLosses.push(permRep.log_loss);
            if (obsM6Rep.log_loss !== null && obsM6Rep.log_loss < permRep.log_loss) {
              obsBetterCount++;
            }
          }
        }

        const permMean =
          permutedLosses.length > 0
            ? parseFloat((permutedLosses.reduce((a, b) => a + b, 0) / permutedLosses.length).toFixed(6))
            : null;
        const obsLL = obsM6Rep.log_loss;
        const deltaPerm =
          permMean !== null && obsLL !== null ? parseFloat((permMean - obsLL).toFixed(6)) : null;

        return {
          paired_bootstrap: oofBootstrap,
          alignment_permutation: {
            available: permutedLosses.length > 0,
            reason: `Reproducible on-disk dev control (${oofPredictions.length} surviving dev records across ${oofGroupCount} prompt groups, grouped out-of-fold): shuffles structural alignment T_t across units t >= 1 within each held-out dev response while keeping marginal B invariant. Locked test partition excluded.`,
            permutation_count: permutedLosses.length,
            val_sample_count: oofPredictions.length,
            val_group_count: oofGroupCount,
            m4_val_log_loss: obsM4Rep.log_loss,
            m6_observed_val_log_loss: obsLL,
            m6_permuted_val_log_loss_mean: permMean,
            delta_ll_permuted_minus_observed: deltaPerm,
            proportion_observed_beats_permuted:
              permutedLosses.length > 0
                ? parseFloat((obsBetterCount / permutedLosses.length).toFixed(4))
                : null,
          },
        };
      }
    }

    return {
      paired_bootstrap: {
        available: false,
        reason: 'Insufficient common paired dev records for bootstrap.',
        total_draws: numBootstrap,
        valid_draws: 0,
        group_count: 0,
        sample_count: valRecs.length,
        observed_delta_ll_m4_minus_m6: null,
        observed_delta_auroc_m6_minus_m4: null,
        delta_ll_mean: null,
        delta_ll_ci95: null,
        delta_auroc_mean: null,
        delta_auroc_ci95: null,
        proportion_m6_lower_log_loss: null,
      },
      alignment_permutation: {
        available: false,
        reason: 'Insufficient common paired dev records for permutation control.',
        permutation_count: numPermutations,
        val_sample_count: valRecs.length,
        val_group_count: 0,
        m4_val_log_loss: null,
        m6_observed_val_log_loss: null,
        m6_permuted_val_log_loss_mean: null,
        delta_ll_permuted_minus_observed: null,
        proportion_observed_beats_permuted: null,
      },
    };
  }

  const prepM4 = fitPreprocessor(trainRecs, 'M4-ST', 'strict_complete_case');
  const prepM6 = fitPreprocessor(trainRecs, 'M6-ST', 'strict_complete_case');

  const yTrain = trainRecs.map((r) => r.target_label as number);
  const fitM4 = trainLogisticRegression(
    trainRecs.map((r) => transformRecordWithPreprocessor(r, 'M4-ST', prepM4).scaled_values),
    yTrain,
    { alpha, maxIterations: 400, tolerance: 1e-7, classWeightPolicy: 'none' }
  );
  const fitM6 = trainLogisticRegression(
    trainRecs.map((r) => transformRecordWithPreprocessor(r, 'M6-ST', prepM6).scaled_values),
    yTrain,
    { alpha, maxIterations: 400, tolerance: 1e-7, classWeightPolicy: 'none' }
  );

  const pairedPredictions = valRecs.map((r) => {
    const p4 = predictProbability(
      transformRecordWithPreprocessor(r, 'M4-ST', prepM4).scaled_values,
      fitM4.weights,
      fitM4.intercept
    ).probability;
    const p6 = predictProbability(
      transformRecordWithPreprocessor(r, 'M6-ST', prepM6).scaled_values,
      fitM6.weights,
      fitM6.intercept
    ).probability;
    return {
      group_id: r.group_id,
      y_true: r.target_label as 0 | 1,
      p_m4: p4,
      p_m6: p6,
    };
  });

  const bootstrap = computeGroupedPairedBootstrap({
    predictions: pairedPredictions,
    numBootstrap,
    seed,
  });

  const valY = valRecs.map((r) => r.target_label as number);
  const obsM4Rep = evaluateBinaryPredictions({
    splitName: 'validation',
    probabilitySource: 'raw_sigmoid',
    yTrue: valY,
    probs: pairedPredictions.map((p) => p.p_m4),
    threshold: 0.5,
  });
  const obsM6Rep = evaluateBinaryPredictions({
    splitName: 'validation',
    probabilitySource: 'raw_sigmoid',
    yTrue: valY,
    probs: pairedPredictions.map((p) => p.p_m6),
    threshold: 0.5,
  });

  const rng = mulberry32(seed + 77);
  const permutedLosses: number[] = [];
  let obsBetterCount = 0;

  for (let p = 0; p < numPermutations; p++) {
    const permProbs: number[] = [];
    let validAll = true;
    for (const r of valRecs) {
      const permRec = permuteWithinResponseAlignment(r, rng, lambda);
      const tx = transformRecordWithPreprocessor(permRec, 'M6-ST', prepM6);
      if (!tx.valid) {
        validAll = false;
        break;
      }
      permProbs.push(predictProbability(tx.scaled_values, fitM6.weights, fitM6.intercept).probability);
    }
    if (!validAll) continue;
    const permRep = evaluateBinaryPredictions({
      splitName: 'validation_perm',
      probabilitySource: 'raw_sigmoid',
      yTrue: valY,
      probs: permProbs,
      threshold: 0.5,
    });
    if (permRep.log_loss !== null) {
      permutedLosses.push(permRep.log_loss);
      if (obsM6Rep.log_loss !== null && obsM6Rep.log_loss < permRep.log_loss) {
        obsBetterCount++;
      }
    }
  }

  const permMean =
    permutedLosses.length > 0
      ? parseFloat((permutedLosses.reduce((a, b) => a + b, 0) / permutedLosses.length).toFixed(6))
      : null;
  const obsLL = obsM6Rep.log_loss;
  const deltaPerm =
    permMean !== null && obsLL !== null ? parseFloat((permMean - obsLL).toFixed(6)) : null;

  return {
    paired_bootstrap: bootstrap,
    alignment_permutation: {
      available: permutedLosses.length > 0,
      reason:
        'Shuffles cross-signal structural alignment T_t across units t >= 1 within each validation response (keeping marginal B features invariant) and re-scores with the trained M6-ST detector.',
      permutation_count: permutedLosses.length,
      val_sample_count: valRecs.length,
      val_group_count: new Set(valRecs.map((r) => r.group_id)).size,
      m4_val_log_loss: obsM4Rep.log_loss,
      m6_observed_val_log_loss: obsLL,
      m6_permuted_val_log_loss_mean: permMean,
      delta_ll_permuted_minus_observed: deltaPerm,
      proportion_observed_beats_permuted:
        permutedLosses.length > 0 ? parseFloat((obsBetterCount / permutedLosses.length).toFixed(4)) : null,
    },
  };
}
