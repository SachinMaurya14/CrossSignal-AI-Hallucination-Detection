/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 2 Unit & Acceptance Test Suite
 * Tests generation adapter, deterministic segmentation, signal extractors,
 * and API route validation using mocked SDK objects.
 * ZERO API QUOTA IS CONSUMED; DOES NOT REQUIRE A LIVE API KEY.
 */

import assert from 'node:assert';
import { segmentResponse } from '../src/server/segmenter.ts';
import {
  DEFAULT_GENERATION_MODEL,
  MAX_PROMPT_LENGTH,
  ALLOWED_MODELS,
  executeSinglePassGeneration,
  validateGenerateRequest,
} from '../src/server/gemini.ts';
import {
  computeDisplacementFromEmbeddings,
  cosineSimilarity,
  extractSemanticDynamics,
} from '../src/server/signals/semantic.ts';
import { extractConfidenceDynamics } from '../src/server/signals/confidence.ts';
import {
  extractStructuralDynamics,
  extractUnitStructural,
} from '../src/server/signals/structural.ts';
import { extractSignalsFromResponse } from '../src/server/signals/index.ts';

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

async function runAllTests() {
  console.log('\n--- Running CrossSignal Phase 2 Test Suite ---\n');

  // ==========================================
  // 1. Request Validation Tests
  // ==========================================
  console.log('1. Request Validation:');

  test('Rejects missing request body', () => {
    const res = validateGenerateRequest(null);
    assert.strictEqual(res.valid, false);
    assert.strictEqual(res.code, 'INVALID_REQUEST_BODY');
  });

  test('Rejects non-string prompt', () => {
    const res = validateGenerateRequest({ prompt: 12345 });
    assert.strictEqual(res.valid, false);
    assert.strictEqual(res.code, 'MISSING_PROMPT');
  });

  test('Rejects empty or whitespace-only prompt', () => {
    const res = validateGenerateRequest({ prompt: '   \n\t  ' });
    assert.strictEqual(res.valid, false);
    assert.strictEqual(res.code, 'EMPTY_PROMPT');
  });

  test('Rejects oversized prompt beyond MAX_PROMPT_LENGTH', () => {
    const longPrompt = 'A'.repeat(MAX_PROMPT_LENGTH + 10);
    const res = validateGenerateRequest({ prompt: longPrompt });
    assert.strictEqual(res.valid, false);
    assert.strictEqual(res.code, 'PROMPT_TOO_LONG');
  });

  test('Accepts valid prompt and applies default model', () => {
    const res = validateGenerateRequest({ prompt: 'Explain gravity.' });
    assert.strictEqual(res.valid, true);
    assert.strictEqual(res.data?.prompt, 'Explain gravity.');
    assert.strictEqual(res.data?.model, DEFAULT_GENERATION_MODEL);
    assert.strictEqual(res.data?.request_logprobs, true);
  });

  // ==========================================
  // 2. Deterministic Sentence Segmentation Tests
  // ==========================================
  console.log('\n2. Deterministic Sentence Segmentation:');

  test('Handles empty text cleanly', () => {
    const units = segmentResponse('');
    assert.strictEqual(units.length, 0);
  });

  test('Segments simple multi-sentence response', () => {
    const text = 'First sentence here. Second sentence follows. Third sentence completes it.';
    const units = segmentResponse(text);
    assert.strictEqual(units.length, 3);
    assert.strictEqual(units[0].unit_index, 0);
    assert.strictEqual(units[0].text, 'First sentence here.');
    assert.strictEqual(units[1].unit_index, 1);
    assert.strictEqual(units[1].text, 'Second sentence follows.');
    assert.strictEqual(units[2].unit_index, 2);
    assert.strictEqual(units[2].text, 'Third sentence completes it.');
  });

  test('Protects common abbreviations (Dr., U.S., e.g., etc.) from false splits', () => {
    const text = 'Dr. Alexander Fleming lived in the U.S. for some time. He studied medicine, e.g., antibiotics etc. in laboratory settings.';
    const units = segmentResponse(text);
    // Should split into exactly 2 sentences:
    // 1: Dr. Alexander Fleming lived in the U.S. for some time.
    // 2: He studied medicine, e.g., antibiotics etc. in laboratory settings.
    assert.strictEqual(units.length, 2);
    assert.ok(units[0].text.startsWith('Dr. Alexander'));
    assert.ok(units[0].text.endsWith('some time.'));
    assert.ok(units[1].text.startsWith('He studied'));
  });

  test('Protects decimal numbers from splitting', () => {
    const text = 'The value of pi is 3.14159 approximately. Another constant is 2.71828.';
    const units = segmentResponse(text);
    assert.strictEqual(units.length, 2);
    assert.ok(units[0].text.includes('3.14159'));
    assert.ok(units[1].text.includes('2.71828'));
  });

  test('Segments on paragraph boundaries with double newlines', () => {
    const text = 'Paragraph one\n\nParagraph two without period\n\nParagraph three.';
    const units = segmentResponse(text);
    assert.strictEqual(units.length, 3);
    assert.strictEqual(units[0].text, 'Paragraph one');
    assert.strictEqual(units[1].text, 'Paragraph two without period');
    assert.strictEqual(units[2].text, 'Paragraph three.');
  });

  // ==========================================
  // 3. Structural Dynamics Signal Tests (T_t)
  // ==========================================
  console.log('\n3. Structural Dynamics (T_t):');

  test('Computes word, char, numeric, and entity density correctly', () => {
    const unit = {
      unit_index: 0,
      text: 'Albert Einstein published 4 papers in 1905.',
      char_start: 0,
      char_end: 43,
      word_count: 7,
    };
    const structural = extractUnitStructural(unit);
    assert.strictEqual(structural.char_count, 43);
    assert.strictEqual(structural.word_count, 7);
    // Numeric tokens: "4", "1905" -> 2 / 7 = ~0.2857
    assert.strictEqual(structural.numeric_token_density, 0.2857);
    // Entity tokens: Einstein (capitalized, non-initial)
    assert.ok(structural.entity_like_density > 0);
    // Repetition: all words unique -> 0
    assert.strictEqual(structural.vocabulary_repetition, 0);
  });

  test('Handles zero-length or punctuation-only units safely without division by zero', () => {
    const emptyUnit = {
      unit_index: 0,
      text: '',
      char_start: 0,
      char_end: 0,
      word_count: 0,
    };
    const res = extractUnitStructural(emptyUnit);
    assert.strictEqual(res.word_count, 0);
    assert.strictEqual(res.numeric_token_density, 0);
    assert.strictEqual(res.entity_like_density, 0);
    assert.strictEqual(res.vocabulary_repetition, 0);
  });

  // ==========================================
  // 4. Confidence Dynamics Signal Tests (C_t)
  // ==========================================
  console.log('\n4. Confidence Dynamics (C_t):');

  test('Sets confidence_available to false when logprobs metadata is absent', () => {
    const units = [
      { unit_index: 0, text: 'First sentence.', char_start: 0, char_end: 15, word_count: 2 },
    ];
    const res = extractConfidenceDynamics(units, undefined);
    assert.strictEqual(res.overall_confidence_available, false);
    assert.strictEqual(res.values[0].confidence_available, false);
    assert.strictEqual(res.values[0].confidence_score, null);
    assert.strictEqual(res.values[0].mean_logprob, null);
    assert.ok(res.unavailable_reason !== null);
  });

  test('Reconciles genuine token log-probabilities with sentence units', () => {
    const units = [
      { unit_index: 0, text: 'Fleming discovered penicillin.', char_start: 0, char_end: 30, word_count: 3 },
      { unit_index: 1, text: 'This occurred in 1928.', char_start: 31, char_end: 53, word_count: 4 },
    ];

    const mockMetadata = {
      finish_reason: 'STOP',
      avg_logprobs: -0.15,
      logprobs_result: {
        chosen_candidates: [
          { token: 'Fleming', logProbability: -0.02 },
          { token: ' discovered', logProbability: -0.05 },
          { token: ' penicillin', logProbability: -0.01 },
          { token: 'This', logProbability: -0.12 },
          { token: ' occurred', logProbability: -0.25 },
          { token: ' in', logProbability: -0.08 },
          { token: ' 1928', logProbability: -0.85 },
        ],
      },
    };

    const res = extractConfidenceDynamics(units, mockMetadata);
    assert.strictEqual(res.overall_confidence_available, true);
    assert.strictEqual(res.values.length, 2);
    // Unit 0
    assert.strictEqual(res.values[0].confidence_available, true);
    assert.strictEqual(res.values[0].aligned_token_count, 3);
    assert.ok(res.values[0].mean_logprob !== null);
    assert.ok(res.values[0].confidence_score! > 0.9);
    // Unit 1
    assert.strictEqual(res.values[1].confidence_available, true);
    assert.strictEqual(res.values[1].aligned_token_count, 4);
    assert.ok(res.values[1].mean_logprob !== null);
    assert.strictEqual(res.values[1].min_logprob, -0.85);
  });

  // ==========================================
  // 5. Semantic Dynamics Signal Tests (S_t)
  // ==========================================
  console.log('\n5. Semantic Dynamics (S_t):');

  test('Cosine similarity handles orthogonal and identical vectors correctly', () => {
    const a = [1, 0, 0];
    const b = [1, 0, 0];
    const c = [0, 1, 0];
    assert.strictEqual(cosineSimilarity(a, b), 1.0);
    assert.strictEqual(cosineSimilarity(a, c), 0.0);
  });

  test('Unit t=0 displacement is strictly null, never zero', () => {
    const embeddings = [
      [1, 0, 0],
      [0.8, 0.6, 0],
      [0, 1, 0],
    ];
    const values = computeDisplacementFromEmbeddings(embeddings, 'test-model');
    assert.strictEqual(values.length, 3);
    // t=0 has no predecessor
    assert.strictEqual(values[0].displacement, null);
    assert.strictEqual(values[0].embedding_dimension, 3);
    // t=1 displacement: 1 - 0.8 = 0.2
    assert.strictEqual(values[1].displacement, 0.2);
    // t=2 displacement: 1 - 0.6 = 0.4
    assert.strictEqual(values[2].displacement, 0.4);
  });

  test('Single-sentence response explicitly returns null displacement', () => {
    const embeddings = [[0.5, 0.5, 0.5]];
    const values = computeDisplacementFromEmbeddings(embeddings, 'test-model');
    assert.strictEqual(values.length, 1);
    assert.strictEqual(values[0].displacement, null);
  });

  // ==========================================
  // 6. Single-Pass Generation Invariant Tests
  // ==========================================
  console.log('\n6. Single-Pass Generation Invariants:');

  await test('Executes exactly 1 generateContent call and returns audit metadata', async () => {
    let callCount = 0;
    const mockAiClient: any = {
      models: {
        generateContent: async (params: any) => {
          callCount++;
          assert.strictEqual(params.model, 'gemini-3.8-flash');
          assert.strictEqual(params.config.temperature, 0);
          assert.strictEqual(params.config.responseLogprobs, true);
          return {
            text: 'Penicillin was discovered by Alexander Fleming.',
            usageMetadata: {
              promptTokenCount: 10,
              candidatesTokenCount: 8,
              totalTokenCount: 18,
            },
            candidates: [
              {
                finishReason: 'STOP',
                avgLogprobs: -0.04,
                logprobsResult: {
                  chosenCandidates: [
                    { token: 'Penicillin', logProbability: -0.01 },
                    { token: ' was', logProbability: -0.02 },
                    { token: ' discovered', logProbability: -0.05 },
                  ],
                },
              },
            ],
          };
        },
      },
    };

    const res = await executeSinglePassGeneration(
      { prompt: 'Who discovered penicillin?' },
      { apiKey: 'test-fake-key', client: mockAiClient }
    );

    assert.strictEqual(callCount, 1, 'Must invoke generateContent exactly once');
    assert.strictEqual(res.generation_request_count, 1);
    assert.strictEqual(res.model_name, 'gemini-3.8-flash');
    assert.strictEqual(res.temperature_configuration, 0);
    assert.strictEqual(res.prompt_token_count, 10);
    assert.strictEqual(res.total_token_count, 18);
    assert.strictEqual(res.confidence_available, true);
    assert.ok(res.prompt_hash.length === 64, 'SHA-256 prompt hash must be 64 hex chars');
  });

  await test('Fails with structured actionable error when logprobs are rejected without retrying', async () => {
    let callCount = 0;
    const mockAiClient: any = {
      models: {
        generateContent: async () => {
          callCount++;
          throw new Error('Unsupported parameter: responseLogprobs is not supported for this model.');
        },
      },
    };

    try {
      await executeSinglePassGeneration(
        { prompt: 'Test rejection', request_logprobs: true },
        { apiKey: 'test-fake-key', client: mockAiClient }
      );
      assert.fail('Expected generation to throw rejection error');
    } catch (err: any) {
      assert.strictEqual(callCount, 1, 'Must NOT perform automatic retries on logprob rejection');
      assert.strictEqual(err.code, 'LOGPROBS_REJECTED');
      assert.ok(err.actionable_guidance.includes('request_logprobs'));
    }
  });

  await test('Categorizes 404 NOT_FOUND errors with MODEL_NOT_FOUND without fallback', async () => {
    let callCount = 0;
    const mockAiClient: any = {
      models: {
        generateContent: async () => {
          callCount++;
          throw new Error('404 NOT_FOUND: The model gemini-2.5-flash is no longer available to new users.');
        },
      },
    };

    try {
      await executeSinglePassGeneration(
        { prompt: 'Test obsolete model', model: 'gemini-2.5-flash' },
        { apiKey: 'test-fake-key', client: mockAiClient }
      );
      assert.fail('Expected 404 to throw MODEL_NOT_FOUND');
    } catch (err: any) {
      assert.strictEqual(callCount, 1, 'Must not perform silent fallback on 404');
      assert.strictEqual(err.code, 'MODEL_NOT_FOUND');
      assert.ok(err.actionable_guidance.includes('gemini-3.8-flash'));
    }
  });

  await test('Categorizes 503 high demand spikes with MODEL_HIGH_DEMAND', async () => {
    let callCount = 0;
    const mockAiClient: any = {
      models: {
        generateContent: async () => {
          callCount++;
          throw new Error('503 UNAVAILABLE: This model is currently experiencing high demand.');
        },
      },
    };

    try {
      await executeSinglePassGeneration(
        { prompt: 'Test spike', model: 'gemini-3.8-flash' },
        { apiKey: 'test-fake-key', client: mockAiClient }
      );
      assert.fail('Expected 503 to throw MODEL_HIGH_DEMAND');
    } catch (err: any) {
      assert.strictEqual(callCount, 1);
      assert.strictEqual(err.code, 'MODEL_HIGH_DEMAND');
    }
  });

  test('Model registry: gemini-3.8-flash is default and obsolete gemini-2.5-flash is removed', () => {
    assert.strictEqual(DEFAULT_GENERATION_MODEL, 'gemini-3.8-flash');
    assert.strictEqual(ALLOWED_MODELS.has('gemini-3.8-flash'), true);
    assert.strictEqual(ALLOWED_MODELS.has('gemini-2.5-flash'), false);
  });

  // ==========================================
  // 7. Full Signal Extraction Pipeline Tests
  // ==========================================
  console.log('\n7. Signal Extraction Pipeline:');

  await test('Extracts S, C, T without re-generating and respects disabled confidence', async () => {
    const text = 'First sentence of the text. Second sentence has 42 numbers.';
    const mockEmbeddings = [
      [1.0, 0.0],
      [0.0, 1.0],
    ];

    const result = await extractSignalsFromResponse(
      {
        sample_id: 'test_sample_01',
        response_text: text,
        options: {
          include_semantic: true,
          include_confidence: false, // Explicitly disabled
          include_structural: true,
        },
      },
      { mockEmbeddings }
    );

    assert.strictEqual(result.unit_count, 2);
    assert.strictEqual(result.units[0].semantic?.displacement, null);
    assert.strictEqual(result.units[1].semantic?.displacement, 1.0);
    assert.strictEqual(result.units[0].confidence, null);
    assert.strictEqual(result.units[1].confidence, null);
    assert.ok(result.units[0].structural !== null);
    assert.ok(result.units[1].structural !== null);
    assert.strictEqual(result.signals_extracted.confidence, false);
    assert.strictEqual(result.signals_extracted.semantic, true);
    assert.strictEqual(result.signals_extracted.structural, true);
    assert.strictEqual(result.incomplete_signal_status, false);
  });

  // ==========================================
  // 8. API Key Isolation Guard
  // ==========================================
  console.log('\n8. Secret Isolation:');

  await test('Fails cleanly when GEMINI_API_KEY is not configured', async () => {
    const prevKey = process.env.GEMINI_API_KEY;
    delete process.env.GEMINI_API_KEY;

    try {
      await executeSinglePassGeneration({ prompt: 'Test key absence' });
      assert.fail('Expected error due to missing API key');
    } catch (err: any) {
      assert.ok(err.message.includes('GEMINI_API_KEY'));
    } finally {
      if (prevKey) process.env.GEMINI_API_KEY = prevKey;
    }
  });

  console.log(`\n========================================`);
  console.log(`Phase 2 Tests Finished: ${passedTests}/${totalTests} Passed.`);
  console.log(`========================================\n`);

  if (passedTests !== totalTests) {
    process.exit(1);
  }
}

runAllTests().catch((err) => {
  console.error('Test suite failed:', err);
  process.exit(1);
});
