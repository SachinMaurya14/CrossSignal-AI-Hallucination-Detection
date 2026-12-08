/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Confidence Dynamics Signal Extractor (C_t)
 * Extracts and monotonically aligns token-level generation log-probabilities to sentence units
 * using character offsets, reconstruction validation, and coverage gating.
 *
 * CRITICAL SCIENTIFIC INTEGRITY RULES:
 * 1. NEVER synthesize or fabricate token probabilities, log-probs, or entropy.
 * 2. Missing/invalid token log-probabilities (null/NaN/-Infinity) are rejected, never mapped to -999.0.
 * 3. Token alignment is strictly monotonic by character offset (no backward or global jumps).
 * 4. Unreliable alignments (low token or character coverage) are explicitly rejected.
 */

import {
  ChosenTokenMetadata,
  ConfidenceAlignmentStatus,
  ConfidenceSignalValue,
  GenerateResult,
  SentenceUnit,
} from '../types.ts';

// Threshold for low-confidence tokens: log(p) < -1.5 corresponds to probability < ~0.223
const LOW_CONFIDENCE_LOGPROB_THRESHOLD = -1.5;
const MAX_TOKEN_SKIP_GAP = 16;
export const MIN_TOKEN_COVERAGE_RATIO = 0.5;
export const MIN_CHAR_COVERAGE_RATIO = 0.5;

/**
 * Reconstructs a contiguous offset-aligned string when responseText is omitted.
 */
function buildSourceTextFromUnits(units: SentenceUnit[]): string {
  if (units.length === 0) return '';
  let out = '';
  for (const u of units) {
    if (u.char_start > out.length) {
      out += ' '.repeat(u.char_start - out.length);
    }
    out += u.text;
  }
  return out;
}

/**
 * Finds the next monotonic match index for a candidate token starting at `cursor`.
 * Allows skipping small formatting gaps (<= MAX_TOKEN_SKIP_GAP) or pure punctuation/whitespace gaps,
 * preventing false cross-sentence jumps on repeated tokens like "the" or ".".
 */
function findMonotonicTokenMatch(
  sourceText: string,
  cursor: number,
  rawToken: string
): { matchStart: number; matchEnd: number } | null {
  if (!rawToken) return null;

  // Normalize SentencePiece leading marker if another provider supplies it
  const normalizedToken = rawToken.replace(/^▁/, ' ');

  // 1. Exact position match at cursor
  if (sourceText.startsWith(normalizedToken, cursor)) {
    return { matchStart: cursor, matchEnd: cursor + normalizedToken.length };
  }

  // 2. Try raw/normalized forward match
  const exactIdx = sourceText.indexOf(normalizedToken, cursor);
  if (exactIdx !== -1) {
    const gap = sourceText.slice(cursor, exactIdx);
    if (exactIdx - cursor <= MAX_TOKEN_SKIP_GAP || /^[\s.!?,;:'"”’)\-\n]*$/.test(gap)) {
      return { matchStart: exactIdx, matchEnd: exactIdx + normalizedToken.length };
    }
  }

  // 3. Try trimmed token if leading/trailing whitespace differed across boundaries
  const trimmed = normalizedToken.trim();
  if (trimmed.length > 0 && trimmed !== normalizedToken) {
    const trimIdx = sourceText.indexOf(trimmed, cursor);
    if (trimIdx !== -1) {
      const gap = sourceText.slice(cursor, trimIdx);
      if (trimIdx - cursor <= MAX_TOKEN_SKIP_GAP || /^[\s.!?,;:'"”’)\-\n]*$/.test(gap)) {
        return { matchStart: trimIdx, matchEnd: trimIdx + trimmed.length };
      }
    }
  }

  return null;
}

/**
 * Assigns a character span [matchStart, matchEnd) to the unit with maximum non-whitespace overlap.
 */
function assignSpanToUnit(
  units: SentenceUnit[],
  sourceText: string,
  matchStart: number,
  matchEnd: number
): { unitIndex: number; overlapNonWsChars: number } {
  let effStart = matchStart;
  let effEnd = matchEnd;
  while (effStart < effEnd && /\s/.test(sourceText[effStart])) effStart++;
  while (effEnd > effStart && /\s/.test(sourceText[effEnd - 1])) effEnd--;

  // Pure whitespace token: attach only if inside a unit span
  if (effStart === effEnd) {
    for (let u = 0; u < units.length; u++) {
      if (matchStart >= units[u].char_start && matchEnd <= units[u].char_end) {
        return { unitIndex: u, overlapNonWsChars: 0 };
      }
    }
    return { unitIndex: -1, overlapNonWsChars: 0 };
  }

  let bestUnit = -1;
  let bestOverlap = 0;

  for (let u = 0; u < units.length; u++) {
    const overlapStart = Math.max(effStart, units[u].char_start);
    const overlapEnd = Math.min(effEnd, units[u].char_end);
    const overlap = Math.max(0, overlapEnd - overlapStart);
    if (overlap > bestOverlap) {
      bestOverlap = overlap;
      bestUnit = u;
    }
  }

  return { unitIndex: bestUnit, overlapNonWsChars: bestOverlap };
}

/**
 * Reconciles token log-probabilities with sentence units using strictly monotonic
 * character-offset alignment and validates reconstruction coverage.
 */
export function extractConfidenceDynamics(
  units: SentenceUnit[],
  candidateMetadata?: GenerateResult['candidate_metadata'],
  options?: { responseText?: string }
): {
  values: ConfidenceSignalValue[];
  overall_confidence_available: boolean;
  unavailable_reason: string | null;
  total_aligned_tokens: number;
  total_unaligned_tokens: number;
  alignment_status: ConfidenceAlignmentStatus;
  token_coverage_ratio: number;
  char_coverage_ratio: number;
  invalid_logprob_tokens: number;
} {
  const chosenCandidates: ChosenTokenMetadata[] | undefined =
    candidateMetadata?.logprobs_result?.chosen_candidates;

  const validLogprobCandidates = Array.isArray(chosenCandidates)
    ? chosenCandidates.filter(
        (t) => typeof t.logProbability === 'number' && Number.isFinite(t.logProbability)
      )
    : [];

  // Check if genuine finite token log-probabilities exist in metadata
  if (!chosenCandidates || !Array.isArray(chosenCandidates) || chosenCandidates.length === 0 || validLogprobCandidates.length === 0) {
    const reason =
      'Target LLM generation metadata does not contain genuine finite token log-probabilities (responseLogprobs was unsupported, disabled, or omitted).';
    const nullValues: ConfidenceSignalValue[] = units.map(() => ({
      confidence_score: null,
      mean_logprob: null,
      min_logprob: null,
      low_confidence_token_ratio: null,
      aligned_token_count: 0,
      unaligned_token_count: 0,
      alignment_coverage: 0,
      alignment_method: 'none',
      confidence_available: false,
      unavailable_reason: reason,
    }));

    return {
      values: nullValues,
      overall_confidence_available: false,
      unavailable_reason: reason,
      total_aligned_tokens: 0,
      total_unaligned_tokens: chosenCandidates?.length || 0,
      alignment_status: 'NO_LOGPROBS',
      token_coverage_ratio: 0,
      char_coverage_ratio: 0,
      invalid_logprob_tokens: chosenCandidates ? chosenCandidates.length : 0,
    };
  }

  const sourceText =
    typeof options?.responseText === 'string' && options.responseText.length > 0
      ? options.responseText
      : buildSourceTextFromUnits(units);

  const unitTokens: ChosenTokenMetadata[][] = units.map(() => []);
  const unitMatchedNonWsChars: number[] = units.map(() => 0);

  let cursor = 0;
  let unalignedCount = 0;
  let alignedCount = 0;
  let invalidLogprobCount = 0;
  let totalMatchedNonWsChars = 0;

  for (const cand of chosenCandidates) {
    if (typeof cand.logProbability !== 'number' || !Number.isFinite(cand.logProbability)) {
      invalidLogprobCount++;
      unalignedCount++;
      continue;
    }

    const tokenText = cand.token || '';
    if (!tokenText) {
      unalignedCount++;
      continue;
    }

    const match = findMonotonicTokenMatch(sourceText, cursor, tokenText);
    if (!match) {
      unalignedCount++;
      continue;
    }

    // Advance monotonic cursor past matched span
    cursor = match.matchEnd;

    const assigned = assignSpanToUnit(units, sourceText, match.matchStart, match.matchEnd);
    if (assigned.unitIndex !== -1) {
      unitTokens[assigned.unitIndex].push(cand);
      unitMatchedNonWsChars[assigned.unitIndex] += assigned.overlapNonWsChars;
      totalMatchedNonWsChars += assigned.overlapNonWsChars;
      alignedCount++;
    } else {
      // Inter-sentence whitespace token outside unit bounds
      const trimmedLen = tokenText.trim().length;
      if (trimmedLen === 0) {
        // Pure whitespace between sentences is benign formatting; don't inflate aligned unit tokens
        unalignedCount++;
      } else {
        unalignedCount++;
      }
    }
  }

  const totalNonWsUnits = units.reduce(
    (sum, u) => sum + (u.text.match(/\S/g)?.length || 0),
    0
  );
  const nonWsCandidatesCount = chosenCandidates.filter((c) => (c.token || '').trim().length > 0).length;
  const denomTokens = Math.max(nonWsCandidatesCount, chosenCandidates.length, 1);
  const tokenCoverageRatio = parseFloat((alignedCount / denomTokens).toFixed(4));
  const charCoverageRatio =
    totalNonWsUnits > 0
      ? parseFloat(Math.min(1, totalMatchedNonWsChars / totalNonWsUnits).toFixed(4))
      : 0;

  // Reject unreliable global alignment instead of silently emitting misleading scores
  if (
    units.length > 0 &&
    (alignedCount === 0 ||
      tokenCoverageRatio < MIN_TOKEN_COVERAGE_RATIO ||
      charCoverageRatio < MIN_CHAR_COVERAGE_RATIO)
  ) {
    const rejectReason = `Token-to-response alignment rejected due to insufficient monotonic coverage (token coverage: ${(tokenCoverageRatio * 100).toFixed(1)}%, character coverage: ${(charCoverageRatio * 100).toFixed(1)}%; minimum 50% required).`;
    const rejectedValues: ConfidenceSignalValue[] = units.map((_, idx) => {
      const unitNonWs = units[idx].text.match(/\S/g)?.length || 0;
      const unitCov = unitNonWs > 0 ? Math.min(1, unitMatchedNonWsChars[idx] / unitNonWs) : 0;
      return {
        confidence_score: null,
        mean_logprob: null,
        min_logprob: null,
        low_confidence_token_ratio: null,
        aligned_token_count: unitTokens[idx].length,
        unaligned_token_count: unalignedCount,
        alignment_coverage: parseFloat(unitCov.toFixed(4)),
        alignment_method: 'monotonic_offset_match',
        confidence_available: false,
        unavailable_reason: rejectReason,
      };
    });

    return {
      values: rejectedValues,
      overall_confidence_available: false,
      unavailable_reason: rejectReason,
      total_aligned_tokens: alignedCount,
      total_unaligned_tokens: unalignedCount,
      alignment_status: 'REJECTED_UNRELIABLE',
      token_coverage_ratio: tokenCoverageRatio,
      char_coverage_ratio: charCoverageRatio,
      invalid_logprob_tokens: invalidLogprobCount,
    };
  }

  const values: ConfidenceSignalValue[] = units.map((u, idx) => {
    const tokens = unitTokens[idx];
    const unitNonWs = u.text.match(/\S/g)?.length || 0;
    const unitCov =
      unitNonWs > 0
        ? parseFloat(Math.min(1, unitMatchedNonWsChars[idx] / unitNonWs).toFixed(4))
        : 0;

    if (tokens.length === 0) {
      return {
        confidence_score: null,
        mean_logprob: null,
        min_logprob: null,
        low_confidence_token_ratio: null,
        aligned_token_count: 0,
        unaligned_token_count: unalignedCount,
        alignment_coverage: unitCov,
        alignment_method: 'monotonic_offset_match',
        confidence_available: false,
        unavailable_reason: 'No tokens could be monotonically aligned to this sentence unit.',
      };
    }

    const logprobs = tokens.map((t) => t.logProbability as number);
    const sumLogprob = logprobs.reduce((a, b) => a + b, 0);
    const meanLogprob = sumLogprob / logprobs.length;
    const minLogprob = Math.min(...logprobs);
    const lowConfTokens = logprobs.filter((lp) => lp < LOW_CONFIDENCE_LOGPROB_THRESHOLD).length;
    const lowConfRatio = lowConfTokens / logprobs.length;
    const confidenceScore = Math.exp(meanLogprob);

    return {
      confidence_score: parseFloat(confidenceScore.toFixed(4)),
      mean_logprob: parseFloat(meanLogprob.toFixed(4)),
      min_logprob: parseFloat(minLogprob.toFixed(4)),
      low_confidence_token_ratio: parseFloat(lowConfRatio.toFixed(4)),
      aligned_token_count: tokens.length,
      unaligned_token_count: unalignedCount,
      alignment_coverage: unitCov,
      alignment_method: 'monotonic_offset_match',
      confidence_available: true,
      unavailable_reason: null,
    };
  });

  const alignmentStatus: ConfidenceAlignmentStatus =
    tokenCoverageRatio >= 0.9 && charCoverageRatio >= 0.85 && invalidLogprobCount === 0
      ? 'VALID'
      : 'PARTIAL';

  return {
    values,
    overall_confidence_available: true,
    unavailable_reason: null,
    total_aligned_tokens: alignedCount,
    total_unaligned_tokens: unalignedCount,
    alignment_status: alignmentStatus,
    token_coverage_ratio: tokenCoverageRatio,
    char_coverage_ratio: charCoverageRatio,
    invalid_logprob_tokens: invalidLogprobCount,
  };
}
