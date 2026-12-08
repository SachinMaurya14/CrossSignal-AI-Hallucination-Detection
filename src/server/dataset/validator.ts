/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Dataset Validator, Pre-Extraction Eligibility Profiler, and Deterministic Pilot Selector
 * Pre-segments canonical responses using the exact CrossSignal deterministic segmenter
 * to predict ST vs SCT eligibility and audit suitability before running batch embeddings.
 */

import { quantile, median } from '../features.ts';
import { segmentResponse } from '../segmenter.ts';
import {
  CanonicalSampleRecord,
  DatasetManifest,
  DatasetProfileReport,
  PilotSelectionResult,
} from './types.ts';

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

export function hasGenuineConfidenceMetadata(record: CanonicalSampleRecord): boolean {
  const chosen = record.token_logprobs_metadata?.logprobs_result?.chosen_candidates;
  if (!Array.isArray(chosen) || chosen.length === 0) return false;
  return chosen.some((c) => typeof c.logProbability === 'number' && Number.isFinite(c.logProbability));
}

export function validateAndProfileDataset(
  records: CanonicalSampleRecord[],
  manifest: DatasetManifest
): DatasetProfileReport {
  const isDemo = Boolean(manifest.is_demo_synthetic || manifest.origin_type === 'demo_seed_dataset');

  let pos = 0;
  let neg = 0;
  let unk = 0;

  const wordCounts: number[] = [];
  const unitCounts: number[] = [];
  const histogram = { unit_0: 0, unit_1: 0, unit_2: 0, unit_3_plus: 0 };

  const seenResponses = new Set<string>();
  const seenPrompts = new Set<string>();
  const distinctGroups = new Set<string>();
  let dupResponseCount = 0;
  let dupPromptCount = 0;
  let confAvailCount = 0;

  let stEligibleCount = 0;
  let sctEligibleCount = 0;
  let ineligibleCount = 0;
  const ineligibleReasons: Record<string, number> = {};
  const exclusionReasons: Record<string, number> = { ...(manifest.statistics?.exclusion_reasons || {}) };

  const addIneligible = (reason: string) => {
    ineligibleReasons[reason] = (ineligibleReasons[reason] || 0) + 1;
  };

  for (const rec of records) {
    distinctGroups.add(rec.group_id);

    if (rec.hallucinated === 1) pos++;
    else if (rec.hallucinated === 0) neg++;
    else unk++;

    if (seenResponses.has(rec.response_text)) {
      dupResponseCount++;
    } else {
      seenResponses.add(rec.response_text);
    }

    const promptNorm = (rec.prompt || '').trim().toLowerCase();
    if (promptNorm) {
      if (seenPrompts.has(promptNorm)) {
        dupPromptCount++;
      } else {
        seenPrompts.add(promptNorm);
      }
    }

    const words = rec.response_text.match(/\b\w+\b/g) || [];
    wordCounts.push(words.length);

    const units = segmentResponse(rec.response_text);
    const uCount = units.length;
    unitCounts.push(uCount);

    if (uCount === 0) histogram.unit_0++;
    else if (uCount === 1) histogram.unit_1++;
    else if (uCount === 2) histogram.unit_2++;
    else histogram.unit_3_plus++;

    const hasConf = hasGenuineConfidenceMetadata(rec);
    if (hasConf) confAvailCount++;

    if (rec.hallucinated === null) {
      ineligibleCount++;
      addIneligible('MISSING_OR_AMBIGUOUS_LABEL');
      continue;
    }

    // Full relational feature vector R (including R_direction and R_composite) requires >= 3 sentence units
    if (uCount === 0) {
      ineligibleCount++;
      addIneligible('EMPTY_SEGMENTATION_0_UNITS');
    } else if (uCount === 1) {
      ineligibleCount++;
      addIneligible('SINGLE_UNIT_NO_SEMANTIC_TRANSITION');
    } else if (uCount === 2) {
      ineligibleCount++;
      addIneligible('TWO_UNITS_INSUFFICIENT_DIRECTIONAL_TRANSITIONS');
    } else {
      stEligibleCount++;
      if (hasConf) {
        sctEligibleCount++;
      } else {
        addIneligible('SCT_ONLY_NO_GENUINE_TOKEN_LOGPROBS');
      }
    }
  }

  const total = records.length;
  const labeledTotal = pos + neg;
  const avgWords = wordCounts.length > 0 ? wordCounts.reduce((a, b) => a + b, 0) / wordCounts.length : 0;
  const avgUnits = unitCounts.length > 0 ? unitCounts.reduce((a, b) => a + b, 0) / unitCounts.length : 0;

  const warnings: string[] = [];
  if (isDemo) {
    warnings.push(
      'DEMO / SYNTHETIC SEED DATASET: Excluded by default from scientific extraction runs unless explicitly overridden.'
    );
  }
  if (confAvailCount === 0) {
    warnings.push(
      'Zero records carry genuine token log-probabilities. Only confidence-free ST (Semantic + Structural) extraction can run; SCT is unavailable without external logprobs.'
    );
  }
  if (labeledTotal > 0) {
    const minorityRatio = Math.min(pos, neg) / labeledTotal;
    if (minorityRatio < 0.15) {
      warnings.push(
        `Class imbalance detected: positive ratio is ${((pos / labeledTotal) * 100).toFixed(1)}% across ${labeledTotal} labeled records.`
      );
    }
  } else {
    warnings.push('No labeled records (H=0 or H=1) found in dataset.');
  }

  const shortCount = histogram.unit_0 + histogram.unit_1 + histogram.unit_2;
  if (total > 0 && shortCount / total > 0.4) {
    warnings.push(
      `${shortCount} of ${total} records (${((shortCount / total) * 100).toFixed(1)}%) have <= 2 sentence units; full relational composite R requires >= 3 units.`
    );
  }
  if (stEligibleCount < 10) {
    warnings.push(
      `Only ${stEligibleCount} ST-eligible (>=3 unit, labeled) records detected; statistical power for hypothesis testing may be insufficient.`
    );
  }
  if (distinctGroups.size < 3) {
    warnings.push(
      `Only ${distinctGroups.size} distinct group(s) detected; leakage-safe 3-way split requires at least 3 distinct groups.`
    );
  }

  return {
    dataset_id: manifest.dataset_id,
    profiled_at: new Date().toISOString(),
    is_demo_synthetic: isDemo,
    origin_type: manifest.origin_type,
    total_records: total,
    valid_labeled_records: labeledTotal,
    excluded_unlabeled_records: unk,
    exclusion_reasons: exclusionReasons,
    positive_count: pos,
    negative_count: neg,
    unknown_label_count: unk,
    class_distribution: {
      positive_ratio: labeledTotal > 0 ? parseFloat((pos / labeledTotal).toFixed(4)) : 0,
      negative_ratio: labeledTotal > 0 ? parseFloat((neg / labeledTotal).toFixed(4)) : 0,
    },
    duplicate_response_count: dupResponseCount,
    duplicate_prompt_count: dupPromptCount,
    distinct_groups_count: distinctGroups.size,
    word_count_distribution: {
      min: wordCounts.length > 0 ? Math.min(...wordCounts) : 0,
      median: wordCounts.length > 0 ? parseFloat(median(wordCounts).toFixed(1)) : 0,
      p90: wordCounts.length > 0 ? parseFloat(quantile(wordCounts, 0.9).toFixed(1)) : 0,
      max: wordCounts.length > 0 ? Math.max(...wordCounts) : 0,
      mean: parseFloat(avgWords.toFixed(1)),
    },
    unit_count_distribution: {
      min: unitCounts.length > 0 ? Math.min(...unitCounts) : 0,
      median: unitCounts.length > 0 ? parseFloat(median(unitCounts).toFixed(1)) : 0,
      p90: unitCounts.length > 0 ? parseFloat(quantile(unitCounts, 0.9).toFixed(1)) : 0,
      max: unitCounts.length > 0 ? Math.max(...unitCounts) : 0,
      mean: parseFloat(avgUnits.toFixed(2)),
      histogram,
    },
    confidence_metadata_available_count: confAvailCount,
    confidence_metadata_available_ratio: total > 0 ? parseFloat((confAvailCount / total).toFixed(4)) : 0,
    potential_eligibility: {
      st_eligible_candidate_count: stEligibleCount,
      sct_eligible_candidate_count: sctEligibleCount,
      ineligible_candidate_count: ineligibleCount,
      ineligible_reasons: ineligibleReasons,
    },
    suitability_warnings: warnings,
    recommended_for_st_experiment: stEligibleCount >= 10 && distinctGroups.size >= 3,
    recommended_for_sct_experiment: sctEligibleCount >= 10 && distinctGroups.size >= 3,
  };
}

/**
 * Selects a deterministic, group-preserving, class-stratified pilot subset of records.
 * Groups are never split partway across selection boundaries.
 */
export function selectDeterministicPilotSubset(
  records: CanonicalSampleRecord[],
  options: {
    dataset_id: string;
    limit: number;
    seed?: number;
    include_unlabeled?: boolean;
  }
): { selectedRecords: CanonicalSampleRecord[]; summary: PilotSelectionResult } {
  const seed = options.seed ?? 42;
  const targetLimit = Math.max(1, Math.floor(options.limit));
  const pool = options.include_unlabeled
    ? records
    : records.filter((r) => r.hallucinated === 0 || r.hallucinated === 1);

  if (pool.length <= targetLimit) {
    const pos = pool.filter((r) => r.hallucinated === 1).length;
    const neg = pool.filter((r) => r.hallucinated === 0).length;
    const gSet = new Set(pool.map((r) => r.group_id));
    return {
      selectedRecords: pool,
      summary: {
        dataset_id: options.dataset_id,
        seed,
        requested_limit: targetLimit,
        actual_count: pool.length,
        selection_policy: 'full_eligible_pool_within_limit',
        selected_sample_ids: pool.map((r) => r.sample_id),
        selected_group_count: gSet.size,
        positive_count: pos,
        negative_count: neg,
      },
    };
  }

  // Group records atomically by group_id
  const groupMap = new Map<string, CanonicalSampleRecord[]>();
  for (const r of pool) {
    const arr = groupMap.get(r.group_id) || [];
    arr.push(r);
    groupMap.set(r.group_id, arr);
  }

  interface PilotGroup {
    group_id: string;
    recs: CanonicalSampleRecord[];
    pos: number;
    neg: number;
  }

  const allGroups: PilotGroup[] = Array.from(groupMap.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([gid, recs]) => ({
      group_id: gid,
      recs,
      pos: recs.filter((r) => r.hallucinated === 1).length,
      neg: recs.filter((r) => r.hallucinated === 0).length,
    }));

  const prng = createPrng(seed);
  const posHeavy = shuffleInPlace(allGroups.filter((g) => g.pos > g.neg), prng);
  const balanced = shuffleInPlace(allGroups.filter((g) => g.pos === g.neg), prng);
  const negHeavy = shuffleInPlace(allGroups.filter((g) => g.neg > g.pos), prng);

  // Interleave strata deterministically so small pilot subsets maintain positive + negative diversity
  const ordered: PilotGroup[] = [];
  const maxLen = Math.max(posHeavy.length, balanced.length, negHeavy.length);
  for (let i = 0; i < maxLen; i++) {
    if (i < balanced.length) ordered.push(balanced[i]);
    if (i < posHeavy.length) ordered.push(posHeavy[i]);
    if (i < negHeavy.length) ordered.push(negHeavy[i]);
  }

  const chosenGroups: PilotGroup[] = [];
  let count = 0;
  for (const grp of ordered) {
    if (count === 0 || count + grp.recs.length <= targetLimit) {
      chosenGroups.push(grp);
      count += grp.recs.length;
    }
    if (count >= targetLimit) break;
  }

  const selectedRecords = chosenGroups.flatMap((g) => g.recs);
  const pos = selectedRecords.filter((r) => r.hallucinated === 1).length;
  const neg = selectedRecords.filter((r) => r.hallucinated === 0).length;

  return {
    selectedRecords,
    summary: {
      dataset_id: options.dataset_id,
      seed,
      requested_limit: targetLimit,
      actual_count: selectedRecords.length,
      selection_policy: 'deterministic_stratified_group_preserving_pilot',
      selected_sample_ids: selectedRecords.map((r) => r.sample_id),
      selected_group_count: chosenGroups.length,
      positive_count: pos,
      negative_count: neg,
    },
  };
}
