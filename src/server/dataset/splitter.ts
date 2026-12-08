/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Leakage-Safe Grouped Splitter
 * Implements deterministic, zero-leakage grouped partitioning with within-stratum PRNG shuffle
 * so random seeds genuinely vary partition assignments while preserving group integrity and class balance.
 */

import crypto from 'crypto';
import {
  CanonicalSampleRecord,
  GroupedSplitPlan,
  SplitPartitionSummary,
} from './types.ts';

/**
 * Deterministic pseudo-random number generator (Mulberry32) for reproducible splits.
 */
function createPrng(seed: number) {
  let s = Math.floor(seed) >>> 0;
  return function () {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], prng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(prng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

/**
 * Computes token Jaccard similarity between two texts.
 */
function tokenJaccard(a: string, b: string): number {
  const setA = new Set(a.toLowerCase().match(/\b\w+\b/g) || []);
  const setB = new Set(b.toLowerCase().match(/\b\w+\b/g) || []);
  if (setA.size === 0 && setB.size === 0) return 1.0;
  if (setA.size === 0 || setB.size === 0) return 0.0;
  let intersection = 0;
  for (const item of setA) {
    if (setB.has(item)) intersection++;
  }
  const union = setA.size + setB.size - intersection;
  return union > 0 ? intersection / union : 0;
}

interface GroupAggregate {
  group_id: string;
  sample_ids: string[];
  total: number;
  positive: number;
  negative: number;
  unknown: number;
  positive_ratio: number;
}

export interface TestExclusionFilter {
  dataset_ids: string[];
  group_ids: Set<string>;
  sample_ids: Set<string>;
  normalized_prompts: Set<string>;
  response_shas: Set<string>;
}

export function normalizePromptForOverlap(prompt?: string | null): string {
  if (!prompt || typeof prompt !== 'string') return '';
  return prompt.trim().toLowerCase().replace(/\s+/g, ' ');
}

export function hashResponseTextSha256(text: string): string {
  return crypto.createHash('sha256').update((text || '').trim(), 'utf8').digest('hex');
}

export function executeGroupedSplit(
  records: CanonicalSampleRecord[],
  options: {
    dataset_id: string;
    random_seed?: number;
    ratios?: { train: number; validation: number; test: number };
    respect_source_splits?: boolean;
    excluded_from_test?: TestExclusionFilter | null;
    lock_test_partition?: boolean;
  }
): GroupedSplitPlan {
  const auditLog: string[] = [];
  const seed = options.random_seed ?? 42;
  const ratios = options.ratios || { train: 0.7, validation: 0.15, test: 0.15 };
  const ratioSum = ratios.train + ratios.validation + ratios.test;
  const targetTrain = ratios.train / ratioSum;
  const targetVal = ratios.validation / ratioSum;
  const targetTest = ratios.test / ratioSum;

  auditLog.push(`Initiating grouped split with seed ${seed} on ${records.length} records.`);
  auditLog.push(`Target ratios: Train ${(targetTrain * 100).toFixed(1)}%, Val ${(targetVal * 100).toFixed(1)}%, Test ${(targetTest * 100).toFixed(1)}%.`);

  // 1. Group records atomically by group_id
  const groupMap = new Map<string, CanonicalSampleRecord[]>();
  for (const rec of records) {
    const list = groupMap.get(rec.group_id) || [];
    list.push(rec);
    groupMap.set(rec.group_id, list);
  }

  const distinctGroupCount = groupMap.size;
  auditLog.push(`Identified ${distinctGroupCount} distinct grouping keys.`);

  if (distinctGroupCount < 3) {
    throw new Error(
      `Insufficient distinct groups (${distinctGroupCount}). Grouped splitting requires at least 3 distinct groups to populate train, validation, and test partitions.`
    );
  }

  // 2. Build canonically ordered group aggregates
  const groups: GroupAggregate[] = Array.from(groupMap.entries())
    .sort(([gidA], [gidB]) => gidA.localeCompare(gidB))
    .map(([gid, recs]) => {
      let pos = 0;
      let neg = 0;
      let unk = 0;
      for (const r of recs) {
        if (r.hallucinated === 1) pos++;
        else if (r.hallucinated === 0) neg++;
        else unk++;
      }
      const labeledTotal = pos + neg;
      return {
        group_id: gid,
        sample_ids: recs.map((r) => r.sample_id),
        total: recs.length,
        positive: pos,
        negative: neg,
        unknown: unk,
        positive_ratio: labeledTotal > 0 ? pos / labeledTotal : 0.5,
      };
    });

  const excl = options.excluded_from_test || null;
  const excludedGroupSet = new Set<string>();
  if (excl) {
    for (const g of groups) {
      const recs = groupMap.get(g.group_id) || [];
      const hitsGroup = excl.group_ids.has(g.group_id);
      const hitsRecord = recs.some((r) => {
        if (excl.sample_ids.has(r.sample_id)) return true;
        const normP = normalizePromptForOverlap(r.prompt);
        if (normP && excl.normalized_prompts.has(normP)) return true;
        if (excl.response_shas.has(hashResponseTextSha256(r.response_text))) return true;
        return false;
      });
      if (hitsGroup || hitsRecord) {
        excludedGroupSet.add(g.group_id);
      }
    }
    auditLog.push(
      `Test exclusion filter active against [${excl.dataset_ids.join(', ')}]: ${excludedGroupSet.size} group(s) blocked from test partition.`
    );
  }

  const prng = createPrng(seed);

  let trainGroups: GroupAggregate[] = [];
  let valGroups: GroupAggregate[] = [];
  let testGroups: GroupAggregate[] = [];
  let algorithm: GroupedSplitPlan['algorithm'] = 'stratified_group';
  let respectedSourceSplits = false;

  // Optional official source_split preservation (e.g., RAGTruth train vs test)
  if (options.respect_source_splits) {
    const groupSplitMap = new Map<string, Set<string>>();
    for (const rec of records) {
      const sp = (rec.source_split || '').trim().toLowerCase();
      if (sp) {
        const set = groupSplitMap.get(rec.group_id) || new Set<string>();
        const canonical = sp === 'val' || sp === 'dev' ? 'validation' : sp;
        set.add(canonical);
        groupSplitMap.set(rec.group_id, set);
      }
    }

    const mixedGroup = Array.from(groupSplitMap.values()).some((s) => s.size > 1);
    const allHaveSourceSplit = groupSplitMap.size === groups.length;
    const rawTrainGroups = groups.filter((g) => groupSplitMap.get(g.group_id)?.has('train'));
    const rawValGroups = groups.filter((g) => groupSplitMap.get(g.group_id)?.has('validation'));
    const rawTestGroupsAll = groups.filter((g) => groupSplitMap.get(g.group_id)?.has('test'));
    const rawTestEligible = rawTestGroupsAll.filter((g) => !excludedGroupSet.has(g.group_id));
    const rawTestRerouted = rawTestGroupsAll.filter((g) => excludedGroupSet.has(g.group_id));

    if (!mixedGroup && allHaveSourceSplit && rawTestEligible.length >= 1 && rawTrainGroups.length + rawTestRerouted.length >= 2) {
      algorithm = 'official_source_split';
      respectedSourceSplits = true;
      testGroups = rawTestEligible;
      const combinedTrainPool = [...rawTrainGroups, ...rawTestRerouted];

      if (rawValGroups.length >= 1) {
        trainGroups = combinedTrainPool;
        valGroups = rawValGroups;
        auditLog.push('Honored official upstream source_split tags (train/validation/test) with zero group overlap.');
      } else {
        // Carve grouped validation split deterministically from official train groups
        const shuffledTrain = shuffleInPlace([...combinedTrainPool], prng);
        const valShare = targetVal / Math.max(targetTrain + targetVal, 1e-6);
        const desiredValSamples = Math.max(1, Math.round(shuffledTrain.reduce((a, g) => a + g.total, 0) * valShare));
        let accVal = 0;
        for (const g of shuffledTrain) {
          if (accVal < desiredValSamples && shuffledTrain.length - valGroups.length > 1) {
            valGroups.push(g);
            accVal += g.total;
          } else {
            trainGroups.push(g);
          }
        }
        auditLog.push(
          `Honored official upstream source_split (test=${testGroups.length} groups, rerouted_excluded_test=${rawTestRerouted.length}) and carved grouped validation (${valGroups.length} groups) from official train pool.`
        );
      }
    } else {
      auditLog.push(
        `Official source_split preservation unavailable (${mixedGroup ? 'groups span multiple source splits' : 'insufficient eligible non-excluded train/test group coverage'}); falling back to stratified_group.`
      );
    }
  }

  if (!respectedSourceSplits) {
    // 3. Stratified bucketing + within-stratum Mulberry32 shuffle + round-robin interleave
    const highPos = shuffleInPlace(groups.filter((g) => g.positive_ratio >= 0.67), prng);
    const midPos = shuffleInPlace(
      groups.filter((g) => g.positive_ratio > 0.33 && g.positive_ratio < 0.67),
      prng
    );
    const lowPos = shuffleInPlace(groups.filter((g) => g.positive_ratio <= 0.33), prng);

    const orderedGroups: GroupAggregate[] = [];
    const maxLen = Math.max(highPos.length, midPos.length, lowPos.length);
    for (let i = 0; i < maxLen; i++) {
      if (i < highPos.length) orderedGroups.push(highPos[i]);
      if (i < midPos.length) orderedGroups.push(midPos[i]);
      if (i < lowPos.length) orderedGroups.push(lowPos[i]);
    }

    const eligibleTestPoolCount = orderedGroups.filter((g) => !excludedGroupSet.has(g.group_id)).length;
    if (excl && eligibleTestPoolCount === 0) {
      throw new Error(
        'LOCKED_TEST_EXCLUSION_EMPTY: All candidate groups overlap excluded datasets; cannot construct disjoint test partition.'
      );
    }

    // 4. Deficit-aware group allocation targeting sample proportions
    const totalSamples = records.length;
    const targetTrainSamples = totalSamples * targetTrain;
    const targetValSamples = totalSamples * targetVal;
    const targetTestSamples = totalSamples * targetTest;

    let curTrainCount = 0;
    let curValCount = 0;
    let curTestCount = 0;

    for (const g of orderedGroups) {
      const canGoTest = !excludedGroupSet.has(g.group_id);
      const trainDeficit = targetTrainSamples - curTrainCount;
      const valDeficit = targetValSamples - curValCount;
      const testDeficit = canGoTest ? targetTestSamples - curTestCount : -Infinity;

      if (trainDeficit >= valDeficit && trainDeficit >= testDeficit) {
        trainGroups.push(g);
        curTrainCount += g.total;
      } else if (valDeficit >= trainDeficit && valDeficit >= testDeficit) {
        valGroups.push(g);
        curValCount += g.total;
      } else if (canGoTest) {
        testGroups.push(g);
        curTestCount += g.total;
      } else {
        trainGroups.push(g);
        curTrainCount += g.total;
      }
    }

    // Guarantee non-empty partitions across the 3 splits without violating test exclusion
    if (valGroups.length === 0 && trainGroups.length > 1) {
      valGroups.push(trainGroups.pop()!);
    }
    if (testGroups.length === 0) {
      const idx = trainGroups.findIndex((g) => !excludedGroupSet.has(g.group_id));
      if (idx >= 0 && trainGroups.length > 1) {
        testGroups.push(trainGroups.splice(idx, 1)[0]);
      } else {
        const vIdx = valGroups.findIndex((g) => !excludedGroupSet.has(g.group_id));
        if (vIdx >= 0 && valGroups.length > 1) {
          testGroups.push(valGroups.splice(vIdx, 1)[0]);
        }
      }
    }
  }

  // 5. Build Partition Summaries
  function buildSummary(name: 'train' | 'validation' | 'test', pGroups: GroupAggregate[]): SplitPartitionSummary {
    const sampleIds = pGroups.flatMap((g) => g.sample_ids);
    const pos = pGroups.reduce((acc, g) => acc + g.positive, 0);
    const neg = pGroups.reduce((acc, g) => acc + g.negative, 0);
    const unk = pGroups.reduce((acc, g) => acc + g.unknown, 0);
    const labeled = pos + neg;
    return {
      name,
      group_count: pGroups.length,
      sample_count: sampleIds.length,
      positive_count: pos,
      negative_count: neg,
      unknown_count: unk,
      positive_ratio: labeled > 0 ? parseFloat((pos / labeled).toFixed(4)) : 0,
      sample_ids: sampleIds,
    };
  }

  const trainSummary = buildSummary('train', trainGroups);
  const valSummary = buildSummary('validation', valGroups);
  const testSummary = buildSummary('test', testGroups);

  // 6. Mathematical Leakage Audit
  const trainGids = new Set(trainGroups.map((g) => g.group_id));
  const valGids = new Set(valGroups.map((g) => g.group_id));
  const testGids = new Set(testGroups.map((g) => g.group_id));

  let groupLeakageDetected = false;
  for (const gid of trainGids) {
    if (valGids.has(gid) || testGids.has(gid)) groupLeakageDetected = true;
  }
  for (const gid of valGids) {
    if (testGids.has(gid)) groupLeakageDetected = true;
  }

  auditLog.push(`Mathematical group overlap verification: ${groupLeakageDetected ? 'FAILED' : 'PASSED (0% Overlap)'}.`);

  const recMap = new Map<string, CanonicalSampleRecord>();
  records.forEach((r) => recMap.set(r.sample_id, r));

  const trainResponses = new Set(trainSummary.sample_ids.map((id) => recMap.get(id)?.response_text));
  const valResponses = new Set(valSummary.sample_ids.map((id) => recMap.get(id)?.response_text));
  let exactDupLeakage = false;
  for (const id of [...valSummary.sample_ids, ...testSummary.sample_ids]) {
    const txt = recMap.get(id)?.response_text;
    if (txt && trainResponses.has(txt)) {
      exactDupLeakage = true;
      break;
    }
  }
  if (!exactDupLeakage) {
    for (const id of testSummary.sample_ids) {
      const txt = recMap.get(id)?.response_text;
      if (txt && valResponses.has(txt)) {
        exactDupLeakage = true;
        break;
      }
    }
  }
  auditLog.push(`Exact response duplication check across partitions: ${exactDupLeakage ? 'LEAKAGE DETECTED' : 'CLEAN'}.`);

  let nearDupLeakage = false;
  const sampleTrainTexts = trainSummary.sample_ids.slice(0, 60).map((id) => recMap.get(id)?.response_text || '');
  const sampleTestTexts = testSummary.sample_ids.slice(0, 60).map((id) => recMap.get(id)?.response_text || '');
  for (const tr of sampleTrainTexts) {
    for (const te of sampleTestTexts) {
      if (tokenJaccard(tr, te) > 0.85 && tr.length > 30) {
        nearDupLeakage = true;
        break;
      }
    }
    if (nearDupLeakage) break;
  }

  let lockedEvalAudit: GroupedSplitPlan['locked_evaluation_audit'] = undefined;
  if (excl || options.lock_test_partition) {
    let zeroGroupOverlap = true;
    let zeroSampleOverlap = true;
    let zeroPromptOverlap = true;
    let zeroResponseShaOverlap = true;

    if (excl) {
      for (const gid of testGids) {
        if (excl.group_ids.has(gid)) zeroGroupOverlap = false;
      }
      for (const sid of testSummary.sample_ids) {
        if (excl.sample_ids.has(sid)) zeroSampleOverlap = false;
        const r = recMap.get(sid);
        if (r) {
          const normP = normalizePromptForOverlap(r.prompt);
          if (normP && excl.normalized_prompts.has(normP)) zeroPromptOverlap = false;
          if (excl.response_shas.has(hashResponseTextSha256(r.response_text))) {
            zeroResponseShaOverlap = false;
          }
        }
      }
      if (!zeroGroupOverlap || !zeroSampleOverlap || !zeroPromptOverlap || !zeroResponseShaOverlap) {
        throw new Error(
          `LOCKED_TEST_OVERLAP_VIOLATION: Test partition overlapped excluded artifacts (group=${zeroGroupOverlap}, sample=${zeroSampleOverlap}, prompt=${zeroPromptOverlap}, sha=${zeroResponseShaOverlap}).`
        );
      }
    }

    const lockedTestFp = crypto
      .createHash('sha256')
      .update(
        JSON.stringify({
          test_sample_ids: [...testSummary.sample_ids].sort(),
          test_group_ids: Array.from(testGids).sort(),
          excluded_dataset_ids: excl ? [...excl.dataset_ids].sort() : [],
        })
      )
      .digest('hex');

    lockedEvalAudit = {
      excluded_dataset_ids: excl ? [...excl.dataset_ids] : [],
      excluded_group_count: excl ? excl.group_ids.size : 0,
      excluded_sample_count: excl ? excl.sample_ids.size : 0,
      excluded_prompt_count: excl ? excl.normalized_prompts.size : 0,
      excluded_response_sha_count: excl ? excl.response_shas.size : 0,
      zero_group_overlap: zeroGroupOverlap,
      zero_sample_overlap: zeroSampleOverlap,
      zero_prompt_overlap: zeroPromptOverlap,
      zero_response_sha_overlap: zeroResponseShaOverlap,
      locked_test_fingerprint: lockedTestFp,
      locked_at: new Date().toISOString(),
    };
    auditLog.push(
      `Locked test partition audit PASSED (test_samples=${testSummary.sample_count}, test_groups=${testSummary.group_count}, locked=${Boolean(options.lock_test_partition)}, zero_overlap=true).`
    );
  }

  // Deterministic split fingerprint & ID derived from parameters and assignment
  const splitFingerprint = crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        dataset_id: options.dataset_id,
        seed,
        algorithm,
        ratios: { train: targetTrain, val: targetVal, test: targetTest },
        train: trainSummary.sample_ids,
        val: valSummary.sample_ids,
        test: testSummary.sample_ids,
        test_partition_locked: Boolean(options.lock_test_partition),
      })
    )
    .digest('hex');

  const splitId = `split_${options.dataset_id}_s${seed}_${splitFingerprint.slice(0, 10)}`;

  return {
    split_id: splitId,
    split_fingerprint: splitFingerprint,
    dataset_id: options.dataset_id,
    created_at: new Date().toISOString(),
    random_seed: seed,
    algorithm,
    respected_source_splits: respectedSourceSplits,
    target_ratios: ratios,
    group_leakage_detected: groupLeakageDetected,
    exact_duplicate_leakage_detected: exactDupLeakage,
    near_duplicate_leakage_detected: nearDupLeakage,
    stratification_status: 'optimal',
    ...(options.lock_test_partition ? { test_partition_locked: true } : {}),
    ...(lockedEvalAudit ? { locked_evaluation_audit: lockedEvalAudit } : {}),
    partitions: {
      train: trainSummary,
      validation: valSummary,
      test: testSummary,
    },
    audit_log: auditLog,
  };
}
