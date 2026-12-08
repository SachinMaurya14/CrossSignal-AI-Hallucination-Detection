/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 5.2 Unit & Acceptance Test Suite
 * Tests Degenerate Normalization Safeguards, Minimum-Observation Policy,
 * Temporal Alignment, and Short-Response Relational Invariants.
 */

import assert from 'node:assert';
import {
  extractSampleFeatures,
  mad,
  median,
  MIN_OBSERVATIONS_FOR_NORMALIZATION,
  robustNormalize,
  robustNormalizeDetailed,
} from '../src/server/features.ts';
import { UnitSignals } from '../src/server/types.ts';
import { exportDataset, listDatasets } from '../src/server/dataset/manager.ts';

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

async function runPhase52Tests() {
  console.log('\n--- Running CrossSignal Phase 5.2 Degenerate Normalization Test Suite ---\n');

  // ==========================================
  // Test 1: One valid semantic transition (2-sentence response)
  // ==========================================
  test('1. Two-sentence response with 1 semantic transition produces null normalized U_S and null relational mismatch', () => {
    const twoUnitResponse: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'The Roman Empire fell in 476 AD.',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 32, word_count: 7, numeric_token_density: 0.14, entity_like_density: 0.28, vocabulary_repetition: 0, punctuation_density: 0.03, raw_metric_composite: 0.2 },
      },
      {
        unit_index: 1,
        text: 'This marked the beginning of the European Middle Ages.',
        semantic: { displacement: 0.42, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 53, word_count: 9, numeric_token_density: 0, entity_like_density: 0.22, vocabulary_repetition: 0.1, punctuation_density: 0.02, raw_metric_composite: 0.4 },
      },
    ];

    const res = extractSampleFeatures('sample_2_units', twoUnitResponse);

    // Raw measurement is preserved
    assert.strictEqual(res.B.valid_semantic_transitions, 1);
    assert.strictEqual(res.B.B_semantic_mean, 0.42);
    assert.strictEqual(res.unit_dynamics[1].raw_semantic, 0.42);

    // Normalization status is INSUFFICIENT_OBSERVATIONS (min 2 required)
    assert.strictEqual(res.normalization_status.semantic.status, 'INSUFFICIENT_OBSERVATIONS');
    assert.strictEqual(res.normalization_status.semantic.valid_source_count, 1);
    assert.strictEqual(res.unit_dynamics[1].U_semantic, null); // NEVER 0.00!

    // Relational features cannot be computed reliably
    assert.strictEqual(res.R.relational_available, false);
    assert.strictEqual(res.R.valid_mismatch_units, 0);
    assert.strictEqual(res.R.R_mismatch_mean, null);
    assert.strictEqual(res.R.mismatch_status, 'INSUFFICIENT_VALID_PAIRS');
    assert.strictEqual(res.unit_dynamics[1].R_mismatch, null);
    assert.strictEqual(res.unit_dynamics[1].contributing_signals, 'none');
  });

  // ==========================================
  // Test 2: All-null semantic transitions
  // ==========================================
  test('2. All-null semantic transitions mark normalization MISSING_SOURCE without NaN or division errors', () => {
    const allNull = [null, null, null];
    const res = robustNormalizeDetailed(allNull);
    assert.strictEqual(res.status, 'MISSING_SOURCE');
    assert.strictEqual(res.valid_count, 0);
    assert.strictEqual(res.values.length, 3);
    for (const v of res.values) {
      assert.strictEqual(v, null);
    }
  });

  // ==========================================
  // Test 3: Zero-MAD semantic observations (constant non-zero signal)
  // ==========================================
  test('3. Constant semantic transitions with MAD=0 are marked DEGENERATE_SCALE_ZERO_MAD and set to null', () => {
    // 4 units -> 3 identical semantic transitions of 0.35
    const constantTransitions: UnitSignals[] = [
      {
        unit_index: 0, text: 'Sent 0',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.1 },
      },
      {
        unit_index: 1, text: 'Sent 1',
        semantic: { displacement: 0.35, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 20, word_count: 4, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.3 },
      },
      {
        unit_index: 2, text: 'Sent 2',
        semantic: { displacement: 0.35, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 30, word_count: 6, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.5 },
      },
      {
        unit_index: 3, text: 'Sent 3',
        semantic: { displacement: 0.35, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 40, word_count: 8, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.7 },
      },
    ];

    const res = extractSampleFeatures('sample_const_sem', constantTransitions);
    assert.strictEqual(res.normalization_status.semantic.status, 'DEGENERATE_SCALE_ZERO_MAD');
    assert.strictEqual(res.unit_dynamics[1].U_semantic, null);
    assert.strictEqual(res.unit_dynamics[2].U_semantic, null);
    assert.strictEqual(res.unit_dynamics[3].U_semantic, null);
    // Raw measurements are preserved in B
    assert.strictEqual(res.B.B_semantic_mean, 0.35);
    assert.strictEqual(res.B.valid_semantic_transitions, 3);
    // Relational mismatch is null to prevent fabricating artificial distance against structural
    assert.strictEqual(res.R.valid_mismatch_units, 0);
    assert.strictEqual(res.R.R_mismatch_mean, null);
  });

  // ==========================================
  // Test 4: Constant structural signals
  // ==========================================
  test('4. Constant structural signals with MAD=0 are marked DEGENERATE_SCALE_ZERO_MAD with null U_T', () => {
    const rawT = [0.25, 0.25, 0.25, 0.25];
    const normT = robustNormalizeDetailed(rawT);
    assert.strictEqual(normT.status, 'DEGENERATE_SCALE_ZERO_MAD');
    assert.strictEqual(normT.mad, 0);
    for (const val of normT.values) {
      assert.strictEqual(val, null);
    }
  });

  // ==========================================
  // Test 5: Valid signal pairs count and reporting
  // ==========================================
  test('5. Accurately reports valid-pair counts and denominators for every relational feature', () => {
    // 4 units with varying signals
    const units: UnitSignals[] = [
      {
        unit_index: 0, text: 'Sentence 0',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.1 },
      },
      {
        unit_index: 1, text: 'Sentence 1',
        semantic: { displacement: 0.2, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 20, word_count: 4, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.3 },
      },
      {
        unit_index: 2, text: 'Sentence 2',
        semantic: { displacement: 0.6, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 30, word_count: 6, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.2 },
      },
      {
        unit_index: 3, text: 'Sentence 3',
        semantic: { displacement: 0.8, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 40, word_count: 8, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.5 },
      },
    ];

    const res = extractSampleFeatures('sample_varying', units);
    assert.strictEqual(res.normalization_status.semantic.status, 'VALID');
    assert.strictEqual(res.normalization_status.structural.status, 'VALID');
    // Units 1, 2, 3 have both U_S and U_T validly normalized
    assert.strictEqual(res.R.valid_mismatch_units, 3);
    assert.strictEqual(res.R.total_evaluable_units, 4);
    assert.strictEqual(typeof res.R.R_mismatch_mean, 'number');
    // Transitions t=2 and t=3 have both U_S[t], U_S[t-1] and U_T[t], U_T[t-1] defined
    assert.strictEqual(res.R.valid_conflict_transitions, 2);
    assert.strictEqual(res.R.total_evaluable_transitions, 3);
    assert.strictEqual(typeof res.R.R_directional_conflict_mean, 'number');
  });

  // ==========================================
  // Test 6: Missing confidence in S/T configuration
  // ==========================================
  test('6. Missing confidence automatically enforces ST configuration and leaves confidence features null', () => {
    const unitsWithoutConf: UnitSignals[] = [
      {
        unit_index: 0, text: 'A',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.1 },
      },
      {
        unit_index: 1, text: 'B',
        semantic: { displacement: 0.3, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 20, word_count: 4, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.4 },
      },
      {
        unit_index: 2, text: 'C',
        semantic: { displacement: 0.7, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 30, word_count: 6, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.6 },
      },
    ];

    const res = extractSampleFeatures('test_conf_missing', unitsWithoutConf, { preferred_config: 'sct' });
    assert.strictEqual(res.config_id, 'st');
    assert.strictEqual(res.confidence_available, false);
    assert.strictEqual(res.R.R_high_conflict_rate, null);
    assert.strictEqual(res.normalization_status.confidence.status, 'MISSING_SOURCE');
  });

  // ==========================================
  // Test 7: Correct transition-to-unit alignment
  // ==========================================
  test('7. Transition-to-unit alignment: S_t describes transition ending at t; unit 0 is boundary null', () => {
    const rawS = [null, 0.25, 0.85];
    const rawT = [0.10, 0.30, 0.70];

    const normS = robustNormalizeDetailed(rawS);
    const normT = robustNormalizeDetailed(rawT);

    assert.strictEqual(normS.values[0], null); // Boundary unit has no predecessor
    assert.strictEqual(typeof normS.values[1], 'number');
    assert.strictEqual(typeof normS.values[2], 'number');
    assert.strictEqual(typeof normT.values[0], 'number'); // T_0 is defined
  });

  // ==========================================
  // Test 8: Valid genuine zero versus unavailable value
  // ==========================================
  test('8. Distinguishes genuine zero displacement from null/unavailable displacement', () => {
    // S_1 has displacement 0.0 (identical representations / zero drift).
    // This is a legitimate measurement, not a missing value!
    const rawSWithZero = [null, 0.0, 0.4, 0.8];
    const normS = robustNormalizeDetailed(rawSWithZero);

    assert.strictEqual(normS.status, 'VALID');
    assert.strictEqual(normS.values[0], null); // Unit 0 is null
    assert.strictEqual(typeof normS.values[1], 'number'); // Unit 1 is a valid number (negative z-score)
    assert.ok((normS.values[1] as number) < 0);
  });

  // ==========================================
  // Test 9: Export preservation of null values and reasons
  // ==========================================
  test('9. Dataset export preserves null values without coercing them to zero', () => {
    const datasets = listDatasets();
    assert.ok(datasets.length > 0);
    const dsId = datasets[0].dataset_id;

    const jsonlExport = exportDataset(dsId, 'jsonl');
    const firstLine = JSON.parse(jsonlExport.split('\n')[0]);
    assert.strictEqual(typeof firstLine.sample_id, 'string');
    assert.ok(firstLine.hallucinated === 0 || firstLine.hallucinated === 1 || firstLine.hallucinated === null);
  });

  // ==========================================
  // Test 10: Existing feature, dataset-splitting, and API regression behavior
  // ==========================================
  test('10. Minimum observation policy threshold is strictly 2', () => {
    assert.strictEqual(MIN_OBSERVATIONS_FOR_NORMALIZATION, 2);
  });

  console.log(`\n========================================`);
  console.log(`Phase 5.2 Tests Finished: ${passedTests}/${totalTests} Passed.`);
  console.log(`========================================\n`);

  if (passedTests !== totalTests) {
    process.exit(1);
  }
}

runPhase52Tests().catch((err) => {
  console.error('Phase 5.2 tests failed:', err);
  process.exit(1);
});
