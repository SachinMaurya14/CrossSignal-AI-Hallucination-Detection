/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.0 Foundation Repair & Capability Verification Test Suite
 * Tests:
 * 1. API JSON 404 & error middleware boundaries (no SPA HTML fallback on /api/*)
 * 2. Model allowlist enforcement & honest unverified capability defaults
 * 3. Removal of -999.0 logprob sentinel & monotonic offset token-to-response alignment
 * 4. Relational composite R_t = R_value(t) + lambda * R_direction(t) & missing-signal handling
 * 5. RFC-4180 multiline CSV parsing, deterministic seed-sensitive grouped split, and disk persistence
 * 6. Forwarding of preferred_config & lambda in POST /api/features
 */

import assert from 'node:assert';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import express from 'express';
import { fileURLToPath } from 'node:url';
import { apiJsonErrorMiddleware, apiRouter } from '../src/server/routes.ts';
import {
  DEFAULT_GENERATION_MODEL,
  getEffectiveModelsSnapshot,
  resetCapabilityObservationsForTests,
} from '../src/server/models.config.ts';
import {
  executeSinglePassGeneration,
  validateGenerateRequest,
} from '../src/server/gemini.ts';
import { extractConfidenceDynamics } from '../src/server/signals/confidence.ts';
import {
  extractSampleFeatures,
  robustNormalizeDetailed,
} from '../src/server/features.ts';
import { parseDatasetFile } from '../src/server/dataset/parsers.ts';
import { executeGroupedSplit } from '../src/server/dataset/splitter.ts';
import {
  exportDataset,
  getDataset,
  importDatasetFromRawText,
  loadPersistedDatasetsFromDisk,
  planDatasetSplit,
  resetInMemoryDatasetCache,
  seedDefaultBenchmarkDatasets,
} from '../src/server/dataset/manager.ts';
import { CanonicalSampleRecord } from '../src/server/dataset/types.ts';
import { SentenceUnit, UnitSignals } from '../src/server/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DATASETS_DIR = path.resolve(__dirname, '../data/datasets');

let totalTests = 0;
let passedTests = 0;

async function test(name: string, fn: () => void | Promise<void>) {
  totalTests++;
  try {
    await fn();
    passedTests++;
    console.log(`  ✓ ${name}`);
  } catch (err) {
    console.error(`  ✗ ${name}`);
    console.error(err);
    process.exitCode = 1;
  }
}

async function withEphemeralServer<T>(
  fn: (baseUrl: string) => Promise<T>
): Promise<T> {
  const app = express();
  app.use('/api/datasets/import', express.json({ limit: '25mb' }));
  app.use(express.json({ limit: '2mb' }));
  app.use('/api', apiRouter);
  app.use(apiJsonErrorMiddleware);
  app.use('*', (_req, res) => {
    res.status(200).type('text/html').send('<!doctype html><html><body>SPA</body></html>');
  });

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address() as { port: number };
  const baseUrl = `http://127.0.0.1:${address.port}`;
  try {
    return await fn(baseUrl);
  } finally {
    await new Promise<void>((resolve, reject) =>
      server.close((err) => (err ? reject(err) : resolve()))
    );
  }
}

async function runPhase60Tests() {
  console.log('\n--- Running CrossSignal Phase 6.0 Foundation Repair Test Suite ---\n');

  // 1. Model Allowlist, Honest Capabilities, and Sentinel Removal
  console.log('1. Model Config & Generation Sentinel Hygiene:');

  await test('Static model defaults report unverified capability rather than fabricated verified flags', () => {
    resetCapabilityObservationsForTests();
    const snapshot = getEffectiveModelsSnapshot();
    assert.strictEqual(snapshot.default_generation_model, DEFAULT_GENERATION_MODEL);
    assert.ok(snapshot.generation_models.length >= 3);
    // In a clean process before any live probe, logprobsStatus should not claim unverified support
    const defaultModel = snapshot.generation_models.find((m) => m.id === DEFAULT_GENERATION_MODEL);
    assert.ok(defaultModel);
    assert.strictEqual(defaultModel.supportsLogprobs, null);
    assert.strictEqual(defaultModel.verifiedInEnvironment, false);
  });

  await test('validateGenerateRequest enforces server-side model allowlist', () => {
    const bad = validateGenerateRequest({
      prompt: 'Hello world',
      model: 'gemini-2.5-flash',
    });
    assert.strictEqual(bad.valid, false);
    assert.strictEqual(bad.code, 'UNSUPPORTED_MODEL');

    const ok = validateGenerateRequest({
      prompt: 'Hello world',
      model: 'gemini-3.8-flash',
    });
    assert.strictEqual(ok.valid, true);
  });

  await test('Missing token logProbability is sanitized to null (no -999.0 sentinel)', async () => {
    const mockClient = {
      models: {
        generateContent: async () => ({
          text: 'Alpha beta.',
          usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 2, totalTokenCount: 5 },
          candidates: [
            {
              finishReason: 'STOP',
              logprobsResult: {
                chosenCandidates: [
                  { token: 'Alpha', tokenId: 1 }, // missing logProbability
                  { token: ' beta.', tokenId: 2, logProbability: Number.NaN },
                ],
              },
            },
          ],
        }),
      },
    };

    const prevKey = process.env.GEMINI_API_KEY;
    process.env.GEMINI_API_KEY = 'test-phase6-mock-key';
    let res;
    try {
      res = await executeSinglePassGeneration(
        { prompt: 'Test sentinel', model: 'gemini-3.8-flash', request_logprobs: true },
        { client: mockClient as any }
      );
    } finally {
      if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
      else process.env.GEMINI_API_KEY = prevKey;
    }

    assert.strictEqual(res.confidence_available, false);
    const chosen = res.candidate_metadata?.logprobs_result?.chosen_candidates || [];
    assert.strictEqual(chosen.length, 2);
    assert.strictEqual(chosen[0].logProbability, null);
    assert.strictEqual(chosen[1].logProbability, null);
    assert.ok(!JSON.stringify(res).includes('-999'));
  });

  // 2. Monotonic Offset Token Alignment
  console.log('\n2. Monotonic Offset Token Alignment:');

  await test('Aligns repeated tokens monotonically to distinct sentences by character offset', () => {
    const responseText = 'The cat sat. The dog ran.';
    const units: SentenceUnit[] = [
      { unit_index: 0, text: 'The cat sat.', char_start: 0, char_end: 12, word_count: 3 },
      { unit_index: 1, text: 'The dog ran.', char_start: 13, char_end: 25, word_count: 3 },
    ];
    // Notice unit 0 has high logprobs (-0.1) and unit 1 has low logprobs (-2.0) on identical word "The"
    const res = extractConfidenceDynamics(
      units,
      {
        logprobs_result: {
          chosen_candidates: [
            { token: 'The', logProbability: -0.1 },
            { token: ' cat', logProbability: -0.1 },
            { token: ' sat.', logProbability: -0.1 },
            { token: ' The', logProbability: -2.0 },
            { token: ' dog', logProbability: -2.0 },
            { token: ' ran.', logProbability: -2.0 },
          ],
        },
      },
      { responseText }
    );

    assert.strictEqual(res.overall_confidence_available, true);
    assert.strictEqual(res.alignment_status, 'VALID');
    assert.strictEqual(res.values[0].aligned_token_count, 3);
    assert.strictEqual(res.values[1].aligned_token_count, 3);
    assert.strictEqual(res.values[0].alignment_method, 'monotonic_offset_match');
    assert.ok((res.values[0].mean_logprob as number) > -0.2);
    assert.ok((res.values[1].mean_logprob as number) < -1.9);
  });

  await test('Rejects unreliable token alignment below 50% coverage without emitting scores', () => {
    const responseText = 'Quantum electrodynamics describes light and matter interactions accurately.';
    const units: SentenceUnit[] = [
      { unit_index: 0, text: responseText, char_start: 0, char_end: responseText.length, word_count: 8 },
    ];
    const res = extractConfidenceDynamics(
      units,
      {
        logprobs_result: {
          chosen_candidates: [
            { token: 'completely', logProbability: -0.2 },
            { token: 'unrelated', logProbability: -0.3 },
            { token: 'tokens', logProbability: -0.4 },
            { token: 'light', logProbability: -0.5 },
          ],
        },
      },
      { responseText }
    );

    assert.strictEqual(res.overall_confidence_available, false);
    assert.strictEqual(res.alignment_status, 'REJECTED_UNRELIABLE');
    assert.strictEqual(res.values[0].confidence_available, false);
    assert.strictEqual(res.values[0].confidence_score, null);
    assert.strictEqual(res.values[0].mean_logprob, null);
  });

  // 3. Relational Composite & Normalization Safeguards
  console.log('\n3. Relational Composite R_t & Normalization Integrity:');

  await test('robustNormalizeDetailed marks NaN inputs as INVALID_INPUT', () => {
    const res = robustNormalizeDetailed([0.1, Number.NaN, 0.5]);
    assert.strictEqual(res.status, 'INVALID_INPUT');
    assert.ok(res.values.every((v) => v === null));
  });

  await test('Missing structural signal preserves null raw_structural and B_structural_* (never defaults to 0)', () => {
    const units: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'Unit 0',
        semantic: { displacement: null, embedding_dimension: 3072, source: 'gemini_embedding', model: 'gemini-embedding-2' },
        confidence: null,
        structural: null,
      },
      {
        unit_index: 1,
        text: 'Unit 1',
        semantic: { displacement: 0.2, embedding_dimension: 3072, source: 'gemini_embedding', model: 'gemini-embedding-2' },
        confidence: null,
        structural: null,
      },
      {
        unit_index: 2,
        text: 'Unit 2',
        semantic: { displacement: 0.8, embedding_dimension: 3072, source: 'gemini_embedding', model: 'gemini-embedding-2' },
        confidence: null,
        structural: null,
      },
    ];

    const feats = extractSampleFeatures('missing_struct_test', units);
    assert.strictEqual(feats.B.B_structural_mean, null);
    assert.strictEqual(feats.B.valid_structural_units, 0);
    assert.strictEqual(feats.normalization_status.structural.status, 'MISSING_SOURCE');
    assert.strictEqual(feats.unit_dynamics[1].raw_structural, null);
    assert.strictEqual(feats.R.relational_available, false);
  });

  await test('Computes R_composite = R_value(t) + lambda * R_direction(t) for configurable lambda', () => {
    const units: UnitSignals[] = [
      {
        unit_index: 0,
        text: 'U0',
        semantic: { displacement: null, embedding_dimension: 3072, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.2 },
      },
      {
        unit_index: 1,
        text: 'U1',
        semantic: { displacement: 0.2, embedding_dimension: 3072, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.9 },
      },
      {
        unit_index: 2,
        text: 'U2',
        semantic: { displacement: 0.8, embedding_dimension: 3072, source: 'gemini_embedding', model: 'test' },
        confidence: null,
        structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.1 },
      },
    ];

    const out = extractSampleFeatures('composite_test', units, { lambda: 2.5 });
    assert.strictEqual(out.relational_lambda, 2.5);
    assert.strictEqual(out.R.lambda, 2.5);
    // Unit 0 is boundary, Unit 1 has no prior semantic transition (S_0 = null), Unit 2 is valid
    assert.strictEqual(out.unit_dynamics[0].R_composite, null);
    assert.strictEqual(out.unit_dynamics[0].R_composite_status, 'BOUNDARY_UNIT_T0');
    assert.strictEqual(out.unit_dynamics[1].R_composite, null);
    assert.strictEqual(out.unit_dynamics[1].R_composite_status, 'BOUNDARY_NO_PRIOR_TRANSITION');

    const u2 = out.unit_dynamics[2];
    assert.strictEqual(u2.R_composite_status, 'VALID');
    const expected = parseFloat(((u2.R_mismatch as number) + 2.5 * (u2.R_directional_conflict as number)).toFixed(4));
    assert.ok(Math.abs((u2.R_composite as number) - expected) < 1e-6);
    assert.strictEqual(out.R.valid_composite_units, 1);
  });

  // 4. Multiline CSV, Deterministic Seeded Splitter, and Disk Persistence
  console.log('\n4. CSV Parsing, Deterministic Splitting & Persistence:');

  await test('RFC-4180 CSV parser preserves quoted multiline fields and escaped quotes', () => {
    const csv =
      'id,question,response,hallucinated\n' +
      'r1,"Explain ""AI""\nin detail","Line one.\nLine two, with comma.",0\n' +
      'r2,"Second question","Single line response",1\n';

    const parsed = parseDatasetFile(csv, 'multiline.csv');
    assert.strictEqual(parsed.format, 'csv');
    assert.strictEqual(parsed.rows.length, 2);
    assert.strictEqual(parsed.rows[0].question, 'Explain "AI"\nin detail');
    assert.strictEqual(parsed.rows[0].response, 'Line one.\nLine two, with comma.');
    assert.strictEqual(parsed.rows[1].hallucinated, '1');
  });

  await test('Grouped splitter produces distinct valid plans across different seeds without overwriting ratios', () => {
    const records: CanonicalSampleRecord[] = Array.from({ length: 18 }, (_, i) => ({
      sample_id: `s_${i}`,
      group_id: `grp_${Math.floor(i / 2)}`, // 9 distinct groups of 2 samples each
      response_text: `Distinct response text number ${i} with unique content ${i * 17}.`,
      hallucinated: i % 3 === 0 ? 1 : 0,
      dataset_id: 'test_split_ds',
      label_source: 'human_majority',
      label_definition: 'test',
      quality_flags: [],
    }));

    const plan42 = executeGroupedSplit(records, { dataset_id: 'test_split_ds', random_seed: 42 });
    const plan99 = executeGroupedSplit(records, { dataset_id: 'test_split_ds', random_seed: 99 });
    const plan42Repeat = executeGroupedSplit(records, { dataset_id: 'test_split_ds', random_seed: 42 });

    assert.strictEqual(plan42.split_id, plan42Repeat.split_id);
    assert.deepStrictEqual(plan42.partitions.train.sample_ids, plan42Repeat.partitions.train.sample_ids);
    assert.notStrictEqual(plan42.split_id, plan99.split_id);
    assert.strictEqual(plan42.group_leakage_detected, false);
    assert.strictEqual(plan99.group_leakage_detected, false);

    // Ensure train sample sets differ across seeds
    const sameOrder =
      JSON.stringify(plan42.partitions.train.sample_ids) ===
      JSON.stringify(plan99.partitions.train.sample_ids);
    assert.strictEqual(sameOrder, false);
  });

  await test('Imported datasets and split plans survive in-memory cache reset via disk persistence reload', () => {
    const customCsv =
      'id,question,response,hallucinated\n' +
      'p1,Q1,"Persisted answer one.",0\n' +
      'p2,Q2,"Persisted answer two.",1\n' +
      'p3,Q3,"Persisted answer three.",0\n';

    const { manifest } = importDatasetFromRawText({
      dataset_name: 'Phase6_Persistence_Test',
      raw_text: customCsv,
      filename_hint: 'persist.csv',
      adapter_type: 'custom',
      custom_mapping: {
        sample_id_col: 'id',
        group_id_col: 'question',
        response_text_col: 'response',
        hallucinated_col: 'hallucinated',
      },
    });

    try {
      const splitPlan = planDatasetSplit({ dataset_id: manifest.dataset_id, random_seed: 7 });
      assert.strictEqual(manifest.origin_type, 'custom_upload');

      // Simulate server restart
      resetInMemoryDatasetCache();
      assert.strictEqual(getDataset(manifest.dataset_id), undefined);

      const loaded = loadPersistedDatasetsFromDisk();
      assert.ok(loaded >= 1);
      seedDefaultBenchmarkDatasets();

      const reloaded = getDataset(manifest.dataset_id);
      assert.ok(reloaded, 'Persisted dataset should reload after restart');
      assert.strictEqual(reloaded.manifest.origin_type, 'custom_upload');
      assert.strictEqual(reloaded.splitPlan?.split_id, splitPlan.split_id);
      assert.ok(exportDataset(manifest.dataset_id, 'jsonl').includes('Persisted answer one.'));
    } finally {
      const dsDir = path.resolve(DATASETS_DIR, manifest.dataset_id);
      if (dsDir.startsWith(DATASETS_DIR + path.sep) && fs.existsSync(dsDir)) {
        fs.rmSync(dsDir, { recursive: true, force: true });
      }
      resetInMemoryDatasetCache();
      loadPersistedDatasetsFromDisk();
      seedDefaultBenchmarkDatasets();
    }
  });

  // 5. Real HTTP Express Route Boundary & Error Tests
  console.log('\n5. HTTP /api Boundary & Error Handling:');

  await test('Unmatched /api/* routes return HTTP 404 application/json (never HTML)', async () => {
    await withEphemeralServer(async (baseUrl) => {
      const res = await fetch(`${baseUrl}/api/nonexistent_endpoint`);
      assert.strictEqual(res.status, 404);
      const ct = (res.headers.get('content-type') || '').toLowerCase();
      assert.ok(ct.includes('application/json'), `Expected application/json, got ${ct}`);
      const body = await res.json();
      assert.strictEqual(body.error.code, 'API_ROUTE_NOT_FOUND');

      // Non-API routes still hit SPA HTML fallback cleanly
      const spaRes = await fetch(`${baseUrl}/dashboard/overview`);
      assert.strictEqual(spaRes.status, 200);
      assert.ok((spaRes.headers.get('content-type') || '').includes('text/html'));
    });
  });

  await test('Malformed JSON to /api/* returns HTTP 400 application/json INVALID_JSON', async () => {
    await withEphemeralServer(async (baseUrl) => {
      const res = await fetch(`${baseUrl}/api/features`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{"broken_json": ',
      });
      assert.strictEqual(res.status, 400);
      const ct = (res.headers.get('content-type') || '').toLowerCase();
      assert.ok(ct.includes('application/json'));
      const body = await res.json();
      assert.strictEqual(body.error.code, 'INVALID_JSON');
    });
  });

  await test('POST /api/features forwards preferred_config and lambda cleanly and rejects invalid inputs with 400 JSON', async () => {
    await withEphemeralServer(async (baseUrl) => {
      const units: UnitSignals[] = [
        {
          unit_index: 0,
          text: 'S0',
          semantic: { displacement: null, embedding_dimension: 3072, source: 'gemini_embedding', model: 'test' },
          confidence: { confidence_score: 0.9, mean_logprob: -0.1, min_logprob: -0.2, low_confidence_token_ratio: 0, aligned_token_count: 2, unaligned_token_count: 0, alignment_method: 'monotonic_offset_match', confidence_available: true, unavailable_reason: null },
          structural: { char_count: 10, word_count: 2, numeric_token_density: 0, entity_like_density: 0, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.2 },
        },
        {
          unit_index: 1,
          text: 'S1',
          semantic: { displacement: 0.3, embedding_dimension: 3072, source: 'gemini_embedding', model: 'test' },
          confidence: { confidence_score: 0.7, mean_logprob: -0.35, min_logprob: -0.5, low_confidence_token_ratio: 0, aligned_token_count: 2, unaligned_token_count: 0, alignment_method: 'monotonic_offset_match', confidence_available: true, unavailable_reason: null },
          structural: { char_count: 20, word_count: 4, numeric_token_density: 0.1, entity_like_density: 0.1, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.5 },
        },
        {
          unit_index: 2,
          text: 'S2',
          semantic: { displacement: 0.7, embedding_dimension: 3072, source: 'gemini_embedding', model: 'test' },
          confidence: { confidence_score: 0.4, mean_logprob: -0.9, min_logprob: -1.1, low_confidence_token_ratio: 0, aligned_token_count: 2, unaligned_token_count: 0, alignment_method: 'monotonic_offset_match', confidence_available: true, unavailable_reason: null },
          structural: { char_count: 30, word_count: 6, numeric_token_density: 0.2, entity_like_density: 0.2, vocabulary_repetition: 0, punctuation_density: 0.1, raw_metric_composite: 0.8 },
        },
      ];

      const res = await fetch(`${baseUrl}/api/features`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sample_id: 'http_feat_test',
          units,
          preferred_config: 'st',
          lambda: 3.0,
        }),
      });
      assert.strictEqual(res.status, 200);
      const body = await res.json();
      assert.strictEqual(body.config_id, 'st');
      assert.strictEqual(body.relational_lambda, 3.0);

      const badRes = await fetch(`${baseUrl}/api/features`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample_id: 'bad', units, preferred_config: 'invalid_cfg' }),
      });
      assert.strictEqual(badRes.status, 400);
      const badBody = await badRes.json();
      assert.strictEqual(badBody.error.code, 'INVALID_FEATURE_CONFIG');
    });
  });

  console.log(`\n========================================`);
  console.log(`Phase 6.0 Tests Finished: ${passedTests}/${totalTests} Passed.`);
  console.log(`========================================\n`);

  if (passedTests !== totalTests) {
    process.exit(1);
  }
}

runPhase60Tests().catch((err) => {
  console.error('Phase 6.0 tests failed:', err);
  process.exit(1);
});
