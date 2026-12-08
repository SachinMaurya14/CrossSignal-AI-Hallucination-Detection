/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 3 Unit & Acceptance Test Suite
 * Tests Proposition 1 (Scale-Invariance), Median/MAD, Relative Mismatch,
 * Directional Conflict, and Permutation Sensitivity.
 */

import assert from 'node:assert';
import {
  extractSampleFeatures,
  mad,
  median,
  quantile,
  relativeDistance,
  robustNormalize,
} from '../src/server/features.ts';
import { UnitSignals } from '../src/server/types.ts';

let totalTests = 0;
let passedTests = 0;

function test(name: string, fn: () => void | Promise<void>) {
  totalTests++;
  try {
    const res = fn();
    if (res instanceof Promise) {
      return res
        .then(() => {
          passedTests++;
          console.log(`  ✓ ${name}`);
        })
        .catch((err) => {
          console.error(`  ✗ ${name}`);
          console.error(err);
          process.exitCode = 1;
        });
    } else {
      passedTests++;
      console.log(`  ✓ ${name}`);
    }
  } catch (err) {
    console.error(`  ✗ ${name}`);
    console.error(err);
    process.exitCode = 1;
  }
}

async function runPhase3Tests() {
  console.log('\n--- Running CrossSignal Phase 3 Test Suite ---\n');

  // ==========================================
  // 1. Median, MAD, and Quantile Math
  // ==========================================
  console.log('1. Statistical Primitives:');

  test('Computes exact sample median for odd and even arrays', () => {
    assert.strictEqual(median([1, 3, 2]), 2);
    assert.strictEqual(median([1, 2, 3, 4]), 2.5);
  });

  test('Computes Median Absolute Deviation (MAD) accurately', () => {
    // Array: [1, 2, 3, 4, 5, 6, 7] -> median = 4. diffs = [3, 2, 1, 0, 1, 2, 3] -> sorted: [0, 1, 1, 2, 2, 3, 3] -> median = 2
    assert.strictEqual(mad([1, 2, 3, 4, 5, 6, 7]), 2);
  });

  test('Computes quantile positions properly', () => {
    const vals = [10, 20, 30, 40, 50];
    assert.strictEqual(quantile(vals, 0.0), 10);
    assert.strictEqual(quantile(vals, 0.5), 30);
    assert.strictEqual(quantile(vals, 1.0), 50);
  });

  // ==========================================
  // 2. Proposition 1: Scale-Invariance Verification
  // ==========================================
  console.log('\n2. Proposition 1 Scale-Invariance Proof:');

  test('Proposition 1 holds: U(aX + b) == U(X) for positive affine transformation (a > 0)', () => {
    const X = [0.12, 0.45, 0.78, 0.23, 0.89, 0.34, 0.65];
    const a = 3.5;
    const b = 10.0;
    const X_scaled = X.map((x) => a * x + b);

    const U_original = robustNormalize(X);
    const U_scaled = robustNormalize(X_scaled);

    for (let i = 0; i < X.length; i++) {
      const origVal = U_original[i];
      const scaledVal = U_scaled[i];
      assert.notStrictEqual(origVal, null);
      assert.notStrictEqual(scaledVal, null);
      const diff = Math.abs((origVal as number) - (scaledVal as number));
      assert.ok(
        diff < 1e-6,
        `Proposition 1 violated at index ${i}: original ${origVal} vs scaled ${scaledVal}`
      );
    }
  });

  // ==========================================
  // 3. Relative Mismatch Distance
  // ==========================================
  console.log('\n3. Relative Mismatch:');

  test('Relative distance is 0 for identical values and bounded in [0, 1]', () => {
    assert.ok(Math.abs(relativeDistance(2.5, 2.5)) < 1e-6);
    const d = relativeDistance(10.0, -10.0);
    assert.ok(d >= 0.0 && d <= 1.0);
  });

  // ==========================================
  // 4. Directional Conflict & Order Sensitivity
  // ==========================================
  console.log('\n4. Order Sensitivity & Permutation Invariance of B vs R:');

  test('Permuting unit order preserves B (marginal summaries) but strictly changes R (relational order)', () => {
    const unitsOriginal: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'Sentence 0',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: 0.5, mean_logprob: -0.6931, min_logprob: -0.8, low_confidence_token_ratio: 0, aligned_token_count: 5, unaligned_token_count: 0, alignment_method: 'monotonic_offset_match', confidence_available: true, unavailable_reason: null },
        structural: { char_count: 25, word_count: 5, numeric_token_density: 0.1, entity_like_density: 0.2, vocabulary_repetition: 0, punctuation_density: 0.05, raw_metric_composite: 0.5 },
      },
      {
        unit_index: 1,
        text: 'Sentence 1',
        semantic: { displacement: 0.1, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: 0.3, mean_logprob: -1.204, min_logprob: -1.6, low_confidence_token_ratio: 0.2, aligned_token_count: 5, unaligned_token_count: 0, alignment_method: 'monotonic_offset_match', confidence_available: true, unavailable_reason: null },
        structural: { char_count: 20, word_count: 4, numeric_token_density: 0, entity_like_density: 0.1, vocabulary_repetition: 0, punctuation_density: 0.05, raw_metric_composite: 0.1 },
      },
      {
        unit_index: 2,
        text: 'Sentence 2',
        semantic: { displacement: 0.9, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: 0.9, mean_logprob: -0.1054, min_logprob: -0.2, low_confidence_token_ratio: 0, aligned_token_count: 5, unaligned_token_count: 0, alignment_method: 'monotonic_offset_match', confidence_available: true, unavailable_reason: null },
        structural: { char_count: 45, word_count: 9, numeric_token_density: 0.3, entity_like_density: 0.4, vocabulary_repetition: 0.1, punctuation_density: 0.05, raw_metric_composite: 0.9 },
      },
      {
        unit_index: 3,
        text: 'Sentence 3',
        semantic: { displacement: 0.4, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: 0.1, mean_logprob: -2.3026, min_logprob: -2.5, low_confidence_token_ratio: 0.6, aligned_token_count: 5, unaligned_token_count: 0, alignment_method: 'monotonic_offset_match', confidence_available: true, unavailable_reason: null },
        structural: { char_count: 30, word_count: 6, numeric_token_density: 0.15, entity_like_density: 0.2, vocabulary_repetition: 0, punctuation_density: 0.05, raw_metric_composite: 0.4 },
      },
    ];

    // Permuted order of non-boundary units: [Unit 0, Unit 1, Unit 3, Unit 2]
    const unitsPermuted: UnitSignals[] = [
      { ...unitsOriginal[0], unit_index: 0 },
      { ...unitsOriginal[1], unit_index: 1 },
      { ...unitsOriginal[3], unit_index: 2 },
      { ...unitsOriginal[2], unit_index: 3 },
    ];

    const outOrig = extractSampleFeatures('sample_orig', unitsOriginal);
    const outPerm = extractSampleFeatures('sample_perm', unitsPermuted);

    // Marginal B must remain strictly identical across permutations
    assert.strictEqual(outOrig.B.B_semantic_mean, outPerm.B.B_semantic_mean);
    assert.strictEqual(outOrig.B.B_confidence_mean, outPerm.B.B_confidence_mean);
    assert.strictEqual(outOrig.B.B_structural_mean, outPerm.B.B_structural_mean);

    // Relational R directional conflict & composite depend strictly on temporal order
    assert.strictEqual(outOrig.R.R_directional_conflict_mean, 0);
    assert.ok(
      typeof outPerm.R.R_directional_conflict_mean === 'number' &&
        outPerm.R.R_directional_conflict_mean > 0,
      `Expected positive directional conflict on permuted order, got ${outPerm.R.R_directional_conflict_mean}`
    );
    assert.notStrictEqual(
      outOrig.R.R_directional_conflict_mean,
      outPerm.R.R_directional_conflict_mean
    );
    assert.notStrictEqual(outOrig.R.R_composite_mean, outPerm.R.R_composite_mean);
  });

  // ==========================================
  // 5. Single-Unit Edge Case (T = 1)
  // ==========================================
  console.log('\n5. Boundary Condition: Single-Unit Response:');

  test('Single-unit response produces defined features with zero directional conflict and warning', () => {
    const singleUnit: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'Only sentence.',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: 0.95, mean_logprob: -0.05, min_logprob: -0.1, low_confidence_token_ratio: 0, aligned_token_count: 2, unaligned_token_count: 0, alignment_method: 'token_span_match', confidence_available: true, unavailable_reason: null },
        structural: { char_count: 14, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.07, raw_metric_composite: 0 },
      },
    ];

    const res = extractSampleFeatures('single_sample', singleUnit);
    assert.strictEqual(res.unit_count, 1);
    assert.strictEqual(res.R.R_directional_conflict_mean, null);
    assert.strictEqual(res.R.valid_conflict_transitions, 0);
    assert.ok(res.warnings.some((w) => w.includes('Single-unit response')));
  });

  console.log(`\n========================================`);
  console.log(`Phase 3 Tests Finished: ${passedTests}/${totalTests} Passed.`);
  console.log(`========================================\n`);

  if (passedTests !== totalTests) {
    process.exit(1);
  }
}

runPhase3Tests().catch((err) => {
  console.error('Phase 3 tests failed:', err);
  process.exit(1);
});
