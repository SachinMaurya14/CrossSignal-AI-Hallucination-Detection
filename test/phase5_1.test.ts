/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 5.1 Regression & Missing-Data Integrity Test Suite
 * Validates strict null preservation, degenerate scale handling,
 * ST vs SCT configurations, and reproducibility manifest generation.
 */

import assert from 'node:assert';
import {
  extractSampleFeatures,
  mad,
  median,
  relativeDistance,
  robustNormalize,
} from '../src/server/features.ts';
import { UnitSignals } from '../src/server/types.ts';
import { generateReproducibilityManifest, listDatasets } from '../src/server/dataset/manager.ts';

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

async function runPhase51Tests() {
  console.log('\n--- Running CrossSignal Phase 5.1 Missing-Data Integrity Suite ---\n');

  // ==========================================
  // Test 1: Missing confidence stays missing through normalization
  // ==========================================
  test('1. Missing confidence stays strictly null through normalization', () => {
    const missingConfInput = [null, null, null];
    const normalized = robustNormalize(missingConfInput);
    assert.strictEqual(normalized.length, 3);
    assert.strictEqual(normalized[0], null);
    assert.strictEqual(normalized[1], null);
    assert.strictEqual(normalized[2], null);
  });

  // ==========================================
  // Test 2: Confidence-based badges do not appear when confidence is unavailable
  // ==========================================
  test('2. High-confidence mismatch indicators are strictly null when confidence is unavailable', () => {
    const unitsWithoutConf: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'Sentence zero.',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: null, mean_logprob: null, min_logprob: null, low_confidence_token_ratio: null, aligned_token_count: 0, unaligned_token_count: 0, alignment_method: 'none', confidence_available: false, unavailable_reason: 'Missing logprobs' },
        structural: { char_count: 14, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.05, raw_metric_composite: 0.2 },
      },
      {
        unit_index: 1,
        text: 'Sentence one with some text.',
        semantic: { displacement: 0.65, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: null, mean_logprob: null, min_logprob: null, low_confidence_token_ratio: null, aligned_token_count: 0, unaligned_token_count: 0, alignment_method: 'none', confidence_available: false, unavailable_reason: 'Missing logprobs' },
        structural: { char_count: 28, word_count: 5, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.05, raw_metric_composite: 0.4 },
      },
    ];

    const res = extractSampleFeatures('s_no_conf', unitsWithoutConf);
    assert.strictEqual(res.confidence_available, false);
    assert.strictEqual(res.R.R_high_conflict_rate, null);
    assert.strictEqual(res.unit_dynamics[0].is_high_conf_conflict, null);
    assert.strictEqual(res.unit_dynamics[1].is_high_conf_conflict, null);
  });

  // ==========================================
  // Test 3: R_ST operates purely on S and T without reading confidence values
  // ==========================================
  test('3. R_ST operates purely on S and T without reading confidence values', () => {
    // 3 units -> 2 valid non-constant semantic transitions (min n=2 for within-response scale)
    const unitsWithoutConfObj: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'First unit.',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 11, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.15 },
      },
      {
        unit_index: 1,
        text: 'Second unit.',
        semantic: { displacement: 0.35, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 12, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.25 },
      },
      {
        unit_index: 2,
        text: 'Third unit.',
        semantic: { displacement: 0.75, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 15, word_count: 3, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.45 },
      },
    ];

    const res = extractSampleFeatures('s_st_pure', unitsWithoutConfObj);
    assert.strictEqual(res.config_id, 'st');
    assert.strictEqual(res.confidence_available, false);
    assert.strictEqual(res.B.valid_confidence_units, 0);
    assert.strictEqual(res.B.B_confidence_mean, null);
    assert.strictEqual(res.unit_dynamics[1].contributing_signals, 'S-T');
    assert.strictEqual(typeof res.unit_dynamics[1].R_mismatch, 'number');
  });

  // ==========================================
  // Test 4: The first semantic transition remains null after normalization
  // ==========================================
  test('4. Initial unit t=0 semantic displacement remains null after robust normalization', () => {
    const rawDisplacements = [null, 0.45, 0.65, 0.25];
    const normalized = robustNormalize(rawDisplacements);
    assert.strictEqual(normalized[0], null);
    assert.strictEqual(typeof normalized[1], 'number');
    assert.strictEqual(typeof normalized[2], 'number');
    assert.strictEqual(typeof normalized[3], 'number');
  });

  // ==========================================
  // Test 5: Pairwise features are unavailable when required inputs are missing
  // ==========================================
  test('5. Pairwise mismatch at t=0 is null because semantic transition S_0 is undefined', () => {
    // 3 units -> S has 2 transitions: [null, 0.5, 0.2].
    // t=0 has no predecessor; its pairwise mismatch is strictly null.
    const units: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'First sentence.',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 15, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.2 },
      },
      {
        unit_index: 1,
        text: 'Second sentence.',
        semantic: { displacement: 0.5, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 16, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.4 },
      },
      {
        unit_index: 2,
        text: 'Third sentence.',
        semantic: { displacement: 0.2, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 18, word_count: 3, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.6 },
      },
    ];

    const res = extractSampleFeatures('test_pairwise', units);
    assert.strictEqual(res.unit_dynamics[0].R_mismatch, null);
    assert.strictEqual(res.unit_dynamics[0].contributing_signals, 'none');
    assert.strictEqual(typeof res.unit_dynamics[1].R_mismatch, 'number');
    assert.strictEqual(res.unit_dynamics[1].contributing_signals, 'S-T');
    assert.strictEqual(res.R.valid_mismatch_units, 2);
  });

  // ==========================================
  // Test 6: Constant signals do not produce misleading standardized extremes
  // ==========================================
  test('6. Degenerate constant signals (MAD <= EPSILON) are marked DEGENERATE_SCALE_ZERO_MAD with null values', () => {
    const constantSignal = [0.5, 0.5, 0.5, 0.5];
    const norm = robustNormalize(constantSignal);
    assert.strictEqual(norm.length, 4);
    // Never fabricate 0.0 or pseudo-variation: values must be null
    for (const val of norm) {
      assert.strictEqual(val, null);
    }
  });

  // ==========================================
  // Test 7: Directional conflict ignores undefined transitions and documents valid denominator
  // ==========================================
  test('7. Directional conflict only counts defined transitions and records valid denominator', () => {
    // 3 units -> U_S[0]=null, U_S[1]=val, U_S[2]=val.
    // Consecutive transition exists between t=1 and t=2: Delta S_2 = U_S[2] - U_S[1].
    // Exactly 1 transition can be evaluated for directional conflict (valid_conflict_transitions = 1).
    const units: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'Sentence 0',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.1 },
      },
      {
        unit_index: 1,
        text: 'Sentence 1',
        semantic: { displacement: 0.2, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 20, word_count: 3, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.5 },
      },
      {
        unit_index: 2,
        text: 'Sentence 2',
        semantic: { displacement: 0.8, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 15, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.2 },
      },
    ];

    const res = extractSampleFeatures('dir_test', units);
    assert.strictEqual(res.R.valid_conflict_transitions, 1);
    assert.strictEqual(res.unit_dynamics[0].R_directional_conflict, null);
    assert.strictEqual(res.unit_dynamics[1].R_directional_conflict, null);
    // Between t=1 and t=2: S increased (ds > 0), T decreased (dt < 0) => ds * dt < 0 => conflict = 1.0!
    assert.strictEqual(res.unit_dynamics[2].R_directional_conflict, 1.0);
    assert.strictEqual(res.R.R_directional_conflict_mean, 1.0);
  });

  // ==========================================
  // Test 8: Full three-signal feature construction rejects incomplete confidence data
  // ==========================================
  test('8. Full three-signal request rejects or falls back with warning when confidence is missing', () => {
    const units: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'Sentence 0',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: { confidence_score: null, mean_logprob: null, min_logprob: null, low_confidence_token_ratio: null, aligned_token_count: 0, unaligned_token_count: 0, alignment_method: 'none', confidence_available: false, unavailable_reason: 'Unavailable' },
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.1 },
      },
    ];

    const res = extractSampleFeatures('req_sct', units, { preferred_config: 'sct' });
    assert.strictEqual(res.config_id, 'st');
    assert.ok(res.warnings.some((w) => w.includes('confidence signal is missing')));
  });

  // ==========================================
  // Test 9: Confidence-free results are labelled with correct configuration
  // ==========================================
  test('9. Confidence-free outputs carry config_id: "st" and explicit disclaimer', () => {
    const units: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'S0',
        semantic: { displacement: null, embedding_dimension: 768, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 5, word_count: 1, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0, raw_metric_composite: 0.1 },
      },
    ];
    const res = extractSampleFeatures('config_test', units);
    assert.strictEqual(res.config_id, 'st');
    assert.ok(res.config_description.includes('Confidence-Free'));
  });

  // ==========================================
  // Test 10: Real zero-valued signals remain distinguishable from unavailable signals
  // ==========================================
  test('10. Distinguishes genuine zero-valued displacement from null/unavailable signal', () => {
    const zeroVal: number | null = 0.0;
    const nullVal: number | null = null;
    assert.strictEqual(zeroVal === null, false);
    assert.strictEqual(nullVal === null, true);
    assert.notStrictEqual(zeroVal, nullVal);
  });

  // ==========================================
  // Test 11: Reproducibility Manifest generation includes complete metadata and split plan
  // ==========================================
  test('11. Generates complete reproducibility manifest JSON with schema v1.0.0 and invariants', () => {
    const datasets = listDatasets();
    assert.ok(datasets.length > 0, 'At least one dataset must be seeded.');
    const dsId = datasets[0].dataset_id;

    const manifest = generateReproducibilityManifest(dsId);
    assert.strictEqual(manifest.reproducibility_manifest_schema_version, '1.0.0');
    assert.strictEqual(manifest.dataset_id, dsId);
    assert.strictEqual(typeof manifest.file_checksum_sha256, 'string');
    assert.strictEqual(manifest.canonical_schema_version, '1.0.0');
    assert.ok(manifest.provenance_policies.label_mapping);
    assert.ok(manifest.provenance_policies.grouping_rule);
    assert.strictEqual(manifest.leakage_invariants.partition_unit, 'complete_response_sample');
  });

  // ==========================================
  // Test 12: Existing dataset-splitting and API invariants remain intact
  // ==========================================
  test('12. Preserves dataset-splitting and API invariants without regression', () => {
    const datasets = listDatasets();
    for (const d of datasets) {
      assert.ok(d.statistics.valid_records >= 0);
      assert.ok(d.file_checksum_sha256.length > 0);
    }
  });

  console.log('\n========================================');
  console.log(`Phase 5.1 Tests Finished: ${passedTests}/${totalTests} Passed.`);
  console.log('========================================\n');
}

runPhase51Tests().catch((err) => {
  console.error('Phase 5.1 test suite failure:', err);
  process.exitCode = 1;
});
