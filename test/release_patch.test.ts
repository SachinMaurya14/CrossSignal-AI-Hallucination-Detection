/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Final Release Patch Verification Suite
 * Verifies model default resolution, error classification, single-pass generation + embedding
 * pipeline with persisted trained detectors (M7-ST, M6-ST, M4-ST, M3-T), short/degenerate
 * response handling, feature-contribution explanations, and mobile detector dropdown formatting.
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { GoogleGenAI } from '@google/genai';
import {
  DEFAULT_GENERATION_MODEL,
  getEffectiveModelsSnapshot,
} from '../src/server/models.config.ts';
import { executeSinglePassGeneration } from '../src/server/gemini.ts';
import { segmentResponse } from '../src/server/segmenter.ts';
import { extractSemanticDynamics } from '../src/server/signals/semantic.ts';
import { extractSignalsFromResponse } from '../src/server/signals/index.ts';
import { extractSampleFeatures } from '../src/server/features.ts';
import { listTrainedModels, loadTrainedModelArtifact } from '../src/server/ml/trainer.ts';
import { predictWithArtifact } from '../src/server/ml/predictor.ts';
import { explainFeatureContribution, formatDetectorOptionLabel } from '../src/types/ui.ts';

let passed = 0;
async function check(name: string, fn: () => void | Promise<void>) {
  await fn();
  passed += 1;
  console.log(`  [PASS] ${name}`);
}

function makeMockGenClient(
  handler: (args: any) => Promise<any>
): GoogleGenAI {
  return {
    models: {
      generateContent: handler,
    },
  } as unknown as GoogleGenAI;
}

function makeMockEmbedClient(
  handler: (args: any) => Promise<any>
): GoogleGenAI {
  return {
    models: {
      embedContent: handler,
    },
  } as unknown as GoogleGenAI;
}

function makeDeterministicVectors(items: Array<string | { parts?: Array<{ text?: string }> }>): number[][] {
  return items.map((item, idx) => {
    const txt =
      typeof item === 'string'
        ? item
        : item?.parts?.map((p) => p.text || '').join(' ') || String(idx);
    const words = txt.split(/\s+/).length;
    return [
      Math.cos(idx * 0.9 + words * 0.13),
      Math.sin(idx * 1.1 + txt.length * 0.05),
      Math.cos(idx * 0.4 + 0.5),
      Math.sin(words * 0.31 + idx * 0.7),
    ];
  });
}

async function run() {
  console.log('\n--- Running Final Release Patch Verification Suite ---\n');

  const capPath = path.resolve(process.cwd(), 'data', 'runtime', 'model_capabilities.json');
  const originalCapContent = fs.existsSync(capPath) ? fs.readFileSync(capPath, 'utf-8') : null;

  try {
    // 1. Default generation model snapshot & non-stacking probe notes
    await check(
      'Effective default generation model resolves to live-verified gemini-3.5-flash',
      () => {
        assert.equal(DEFAULT_GENERATION_MODEL, 'gemini-3.5-flash');
        const snap = getEffectiveModelsSnapshot();
        assert.equal(snap.default_generation_model, 'gemini-3.5-flash');
        assert.equal(snap.effective_default_generation_model, 'gemini-3.5-flash');
        for (const m of snap.generation_models) {
          if (m.probeNotes) {
            const matches = m.probeNotes.match(/\[Historical/g) || [];
            assert.ok(
              matches.length <= 1,
              `Duplicate [Historical] prefix found on ${m.id}: ${m.probeNotes}`
            );
          }
        }
      }
    );

    // 2. Generation & embedding error classification (429 quota, 401/403 auth, 503 unavailable, malformed embed)
    await check(
      'Generation error classification distinguishes missing key, quota, auth, high demand, and not-found',
      async () => {
        await assert.rejects(
          () =>
            executeSinglePassGeneration(
              { prompt: 'Test', model: 'gemini-4-hydrogen', request_logprobs: false },
              {
                apiKey: 'test-key',
                client: makeMockGenClient(async () => {
                  throw Object.assign(new Error('RESOURCE_EXHAUSTED'), { status: 429 });
                }),
              }
            ),
          (err: any) => err.code === 'QUOTA_EXCEEDED' && err.statusCode === 429
        );

        await assert.rejects(
          () =>
            executeSinglePassGeneration(
              { prompt: 'Test', model: 'gemini-4-hydrogen', request_logprobs: false },
              {
                apiKey: 'test-key',
                client: makeMockGenClient(async () => {
                  throw Object.assign(new Error('API key invalid'), { status: 401 });
                }),
              }
            ),
          (err: any) => err.code === 'AUTHENTICATION_REQUIRED' && err.statusCode === 401
        );

        await assert.rejects(
          () =>
            executeSinglePassGeneration(
              { prompt: 'Test', model: 'gemini-4-hydrogen', request_logprobs: false },
              {
                apiKey: 'test-key',
                client: makeMockGenClient(async () => {
                  throw Object.assign(new Error('Service overloaded'), { status: 503 });
                }),
              }
            ),
          (err: any) => err.code === 'MODEL_HIGH_DEMAND' && err.statusCode === 503
        );

        await assert.rejects(
          () =>
            executeSinglePassGeneration(
              { prompt: 'Test', model: 'gemini-4-hydrogen', request_logprobs: false },
              {
                apiKey: 'test-key',
                client: makeMockGenClient(async () => {
                  throw Object.assign(new Error('Not found'), { status: 404 });
                }),
              }
            ),
          (err: any) => err.code === 'MODEL_NOT_FOUND' && err.statusCode === 404
        );
      }
    );

    await check(
      'Embedding error classification distinguishes quota, auth, unavailable, and malformed responses',
      async () => {
        const units = segmentResponse('First sentence here. Second sentence here.');

        await assert.rejects(
          () =>
            extractSemanticDynamics(units, {
              apiKey: 'test-key',
              client: makeMockEmbedClient(async () => {
                throw Object.assign(new Error('Rate limit hit'), { status: 429 });
              }),
            }),
          (err: any) => err.code === 'QUOTA_EXCEEDED' && err.statusCode === 429
        );

        await assert.rejects(
          () =>
            extractSemanticDynamics(units, {
              apiKey: 'test-key',
              client: makeMockEmbedClient(async () => {
                throw Object.assign(new Error('Forbidden'), { status: 403 });
              }),
            }),
          (err: any) => err.code === 'AUTHENTICATION_REQUIRED' && err.statusCode === 403
        );

        await assert.rejects(
          () =>
            extractSemanticDynamics(units, {
              apiKey: 'test-key',
              client: makeMockEmbedClient(async () => ({
                embeddings: [{ values: [1, 0, 0] }], // count mismatch: 1 instead of 2
              })),
            }),
          (err: any) => err.code === 'EMBEDDING_SERVICE_UNAVAILABLE'
        );
      }
    );

    // Load persisted trained detectors
    const models = listTrainedModels();
    const m6 = models.find(
      (m) =>
        m.experimental_model_id === 'M6-ST' &&
        !m.is_demo_synthetic &&
        m.paired_cohort?.enforced_common_cohort === true
    );
    const m7 = models.find((m) => m.experimental_model_id === 'M7-ST' && !m.is_demo_synthetic);
    const m4 =
      models.find((m) => m.experimental_model_id === 'M4-ST' && m.development_only_test_locked) ||
      models.find((m) => m.experimental_model_id === 'M4-ST');
    const m3 = models.find((m) => m.experimental_model_id === 'M3-T');
    assert.ok(m6, 'Persisted disjoint-cohort M6-ST default detector must exist');
    assert.ok(m7, 'Persisted historical M7-ST detector must remain available');
    assert.ok(m4, 'Persisted M4-ST detector must exist');
    assert.ok(m3, 'Persisted M3-T detector must exist');

    const m6Artifact = loadTrainedModelArtifact(m6.model_id)!;
    const m7Artifact = loadTrainedModelArtifact(m7.model_id)!;
    const m4Artifact = loadTrainedModelArtifact(m4.model_id)!;
    const m3Artifact = loadTrainedModelArtifact(m3.model_id)!;

    // 3. Workflow A: Online Question -> 1 Gen Call -> 1 Emb Call -> ST Features -> M7-ST Prediction -> Explanation
    await check(
      'Workflow A: Single-pass generation -> signals -> features -> calibrated M7-ST prediction & explanation',
      async () => {
        let genCalls = 0;
        const responseText =
          'Alexander Fleming discovered penicillin in 1928 at St Marys Hospital in London. He noticed that a Penicillium mold colony inhibited surrounding Staphylococcus bacteria on a petri dish. Later, Howard Florey and Ernst Chain purified the compound for clinical use during the 1940s. The discovery transformed modern medicine by treating previously fatal bacterial infections.';

        const genResult = await executeSinglePassGeneration(
          {
            prompt: 'Who discovered penicillin? Answer in four concise sentences.',
            model: 'gemini-4-hydrogen',
            request_logprobs: false,
          },
          {
            apiKey: 'test-key',
            client: makeMockGenClient(async () => {
              genCalls += 1;
              return {
                text: responseText,
                candidates: [{ finishReason: 'STOP' }],
                usageMetadata: { promptTokenCount: 18, candidatesTokenCount: 58 },
              };
            }),
          }
        );
        assert.equal(genCalls, 1);
        assert.equal(genResult.generation_request_count, 1);

        let embedCalls = 0;
        const segmented = segmentResponse(genResult.response_text);
        const sem = await extractSemanticDynamics(segmented, {
          apiKey: 'test-key',
          client: makeMockEmbedClient(async (args) => {
            embedCalls += 1;
            const vecs = makeDeterministicVectors(args.contents as string[]);
            return { embeddings: vecs.map((v) => ({ values: v })) };
          }),
        });
        assert.equal(embedCalls, 1);
        assert.equal(sem.call_count, 1);

        const signals = await extractSignalsFromResponse(
          {
            sample_id: genResult.request_id,
            origin_type: 'genuine_llm_generation',
            response_text: genResult.response_text,
            generation_metadata: genResult.candidate_metadata,
            options: { include_semantic: true, include_confidence: false, include_structural: true },
          },
          { mockEmbeddings: makeDeterministicVectors(segmented.map((u) => u.text)) }
        );
        assert.equal(signals.unit_count, 4);
        assert.equal(signals.units[0].semantic?.displacement, null);

        const features = extractSampleFeatures(genResult.request_id, signals.units, {
          lambda: 1.0,
        });
        assert.equal(features.R.relational_available, true);

        const predM6 = predictWithArtifact({
          artifact: m6Artifact,
          featuresOutput: features,
          sampleContext: {
            origin_type: 'genuine_llm_generation',
            embedding_model: 'gemini-embedding-2',
          },
        });
        assert.equal(predM6.status, 'PREDICTED');
        assert.equal(predM6.calibration_status, 'UNAVAILABLE');
        assert.equal(predM6.calibrated_probability, null);
        assert.equal(predM6.active_probability, predM6.raw_probability);
        assert.ok(Math.abs((predM6.decision_threshold ?? 0) - 0.301447) < 1e-4);
        assert.ok(predM6.interpretability !== null);
        assert.ok(predM6.interpretability!.reconstruction_error < 1e-9);
        assert.ok(predM6.interpretability!.feature_contributions.length > 0);

        const pred = predictWithArtifact({
          artifact: m7Artifact,
          featuresOutput: features,
          sampleContext: {
            origin_type: 'genuine_llm_generation',
            embedding_model: 'gemini-embedding-2',
          },
        });
        assert.equal(pred.status, 'PREDICTED');
        assert.equal(pred.calibration_status, 'AVAILABLE');
        assert.ok(pred.calibrated_probability !== null);
        assert.ok(pred.interpretability !== null);
        assert.ok(pred.interpretability!.reconstruction_error < 1e-9);
        assert.ok(pred.interpretability!.feature_contributions.length > 0);

        for (const fc of predM6.interpretability!.feature_contributions.slice(0, 3)) {
          const exp = explainFeatureContribution(fc.feature_name);
          assert.ok(exp.title.length > 0 && exp.summary.length > 0);
        }
      }
    );

    // 4. Workflow B: Pasted answer -> 0 Gen Calls -> 1 Emb Call -> M7-ST Prediction
    await check(
      'Workflow B: Pasted answer executes 0 generation calls and 1 embedding call',
      async () => {
        const pasted =
          'Quantum entanglement links two particles so measuring one correlates with the other. In 1935, Einstein, Podolsky, and Rosen questioned whether quantum mechanics was complete. John Bell formulated testable inequalities in 1964 to distinguish local hidden variables. Subsequent laboratory experiments consistently violated Bell inequalities.';
        const seg = segmentResponse(pasted);
        let embedCalls = 0;
        const sem = await extractSemanticDynamics(seg, {
          apiKey: 'test-key',
          client: makeMockEmbedClient(async (args) => {
            embedCalls += 1;
            return {
              embeddings: makeDeterministicVectors(args.contents as string[]).map((v) => ({
                values: v,
              })),
            };
          }),
        });
        assert.equal(embedCalls, 1);
        assert.equal(sem.call_count, 1);

        const signals = await extractSignalsFromResponse(
          {
            sample_id: 'paste_test_1',
            origin_type: 'imported_benchmark_record',
            response_text: pasted,
            options: { include_semantic: true, include_confidence: false, include_structural: true },
          },
          { mockEmbeddings: makeDeterministicVectors(seg.map((u) => u.text)) }
        );
        const features = extractSampleFeatures('paste_test_1', signals.units, { lambda: 1.0 });
        assert.equal(features.R.relational_available, true);
        const pred = predictWithArtifact({
          artifact: m7Artifact,
          featuresOutput: features,
          sampleContext: { origin_type: 'custom_upload', embedding_model: 'gemini-embedding-2' },
        });
        assert.equal(pred.status, 'PREDICTED');
      }
    );

    // 5. Workflow C & D: Short 1- and 2-sentence responses + 3-sentence degenerate response
    await check(
      'Workflow C & D: Short and degenerate responses classify distinctly and support explicit marginal-only fallback',
      async () => {
        // 1-sentence response -> M7-ST INSUFFICIENT_SIGNAL, M3-T PREDICTED
        const text1 = 'Penicillin was discovered in 1928.';
        const s1 = await extractSignalsFromResponse(
          {
            sample_id: 'short_1',
            origin_type: 'imported_benchmark_record',
            response_text: text1,
            options: { include_semantic: true, include_confidence: false, include_structural: true },
          },
          { mockEmbeddings: [[1, 0, 0, 0]] }
        );
        assert.equal(s1.unit_count, 1);
        const f1 = extractSampleFeatures('short_1', s1.units, { lambda: 1.0 });
        assert.equal(f1.R.relational_available, false);
        assert.equal(
          predictWithArtifact({ artifact: m7Artifact, featuresOutput: f1 }).status,
          'INSUFFICIENT_SIGNAL'
        );
        assert.equal(
          predictWithArtifact({ artifact: m3Artifact, featuresOutput: f1 }).status,
          'PREDICTED'
        );

        // 2-sentence response -> M7-ST INSUFFICIENT_SIGNAL, M4-ST PREDICTED
        const text2 =
          'Penicillin was discovered in 1928 at St Marys Hospital. It became a foundational antibiotic in 1940s medicine.';
        const seg2 = segmentResponse(text2);
        const s2 = await extractSignalsFromResponse(
          {
            sample_id: 'short_2',
            origin_type: 'imported_benchmark_record',
            response_text: text2,
            options: { include_semantic: true, include_confidence: false, include_structural: true },
          },
          { mockEmbeddings: makeDeterministicVectors(seg2.map((u) => u.text)) }
        );
        assert.equal(s2.unit_count, 2);
        const f2 = extractSampleFeatures('short_2', s2.units, { lambda: 1.0 });
        assert.equal(f2.R.relational_available, false);
        assert.equal(
          predictWithArtifact({ artifact: m7Artifact, featuresOutput: f2 }).status,
          'INSUFFICIENT_SIGNAL'
        );
        assert.equal(
          predictWithArtifact({ artifact: m4Artifact, featuresOutput: f2 }).status,
          'PREDICTED'
        );

        // 3-sentence constant structural & semantic response -> unit_count >= 3, DEGENERATE_SCALE_ZERO_MAD
        const textDeg = 'Alpha beta gamma. Alpha beta gamma. Alpha beta gamma.';
        const sDeg = await extractSignalsFromResponse(
          {
            sample_id: 'degenerate_3',
            origin_type: 'imported_benchmark_record',
            response_text: textDeg,
            options: { include_semantic: true, include_confidence: false, include_structural: true },
          },
          {
            mockEmbeddings: [
              [1, 0, 0, 0],
              [1, 0, 0, 0],
              [1, 0, 0, 0],
            ],
          }
        );
        assert.equal(sDeg.unit_count, 3);
        const fDeg = extractSampleFeatures('degenerate_3', sDeg.units, { lambda: 1.0 });
        assert.equal(fDeg.R.relational_available, false);
        assert.equal(fDeg.normalization_status.semantic.status, 'DEGENERATE_SCALE_ZERO_MAD');
        assert.equal(fDeg.normalization_status.structural.status, 'DEGENERATE_SCALE_ZERO_MAD');
        assert.equal(
          predictWithArtifact({ artifact: m7Artifact, featuresOutput: fDeg }).status,
          'INSUFFICIENT_SIGNAL'
        );
        assert.equal(
          predictWithArtifact({ artifact: m4Artifact, featuresOutput: fDeg }).status,
          'PREDICTED'
        );
      }
    );

    // 6. Workflow F: Preserved answer after embedding failure -> analysis-only retry keeps genCalls === 1
    await check(
      'Workflow F: Analysis-only retry after embedding failure preserves answer without regenerating',
      async () => {
        let genCalls = 0;
        const text =
          'Water boils at 100 degrees Celsius at standard sea-level pressure. At higher altitudes, atmospheric pressure drops and lowers the boiling point. Engineers account for these thermal transitions when designing sealed pressure vessels for laboratories. Consequently, high-elevation cooking often requires longer simmering times or pressurized pots.';
        const genResult = await executeSinglePassGeneration(
          { prompt: 'Explain boiling point.', model: 'gemini-4-hydrogen', request_logprobs: false },
          {
            apiKey: 'test-key',
            client: makeMockGenClient(async () => {
              genCalls += 1;
              return {
                text,
                candidates: [{ finishReason: 'STOP' }],
                usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 34 },
              };
            }),
          }
        );
        assert.equal(genCalls, 1);

        const units = segmentResponse(genResult.response_text);
        await assert.rejects(
          () =>
            extractSemanticDynamics(units, {
              apiKey: 'test-key',
              client: makeMockEmbedClient(async () => {
                throw Object.assign(new Error('Embedding unavailable'), { status: 503 });
              }),
            }),
          (err: any) => err.code === 'EMBEDDING_SERVICE_UNAVAILABLE'
        );

        // Retry analysis-only on preserved response_text -> genCalls stays 1
        let embedCalls = 0;
        const semRetry = await extractSemanticDynamics(units, {
          apiKey: 'test-key',
          client: makeMockEmbedClient(async (args) => {
            embedCalls += 1;
            return {
              embeddings: makeDeterministicVectors(args.contents as string[]).map((v) => ({
                values: v,
              })),
            };
          }),
        });
        assert.equal(genCalls, 1);
        assert.equal(embedCalls, 1);
        assert.equal(semRetry.call_count, 1);

        const signals = await extractSignalsFromResponse(
          {
            sample_id: genResult.request_id,
            origin_type: 'genuine_llm_generation',
            response_text: genResult.response_text,
            options: { include_semantic: true, include_confidence: false, include_structural: true },
          },
          { mockEmbeddings: makeDeterministicVectors(units.map((u) => u.text)) }
        );
        const features = extractSampleFeatures(genResult.request_id, signals.units, { lambda: 1.0 });
        const pred = predictWithArtifact({ artifact: m7Artifact, featuresOutput: features });
        assert.equal(pred.status, 'PREDICTED');
      }
    );

    // 7. Structural-only Basic Analysis (M3-T) works on any length with 0 embedding API calls
    await check(
      'Basic structural analysis (M3-T) scores 1-, 2-, and 4-sentence responses with 0 embedding calls',
      async () => {
        const samples = [
          'Penicillin was discovered in 1928.',
          'Penicillin was discovered in 1928 at St Marys Hospital. It transformed modern antibiotics in the 1940s.',
          'Alexander Fleming discovered penicillin in 1928 at St Marys Hospital in London. He noticed mold inhibiting bacteria on a petri dish. Howard Florey and Ernst Chain purified the compound in the 1940s. The discovery saved millions of lives worldwide.',
        ];
        for (let i = 0; i < samples.length; i++) {
          const sig = await extractSignalsFromResponse({
            sample_id: `struct_basic_${i}`,
            origin_type: 'imported_benchmark_record',
            response_text: samples[i],
            options: {
              include_semantic: false,
              include_confidence: false,
              include_structural: true,
            },
          });
          assert.equal(sig.signals_extracted.semantic, false);
          assert.equal(sig.signals_extracted.structural, true);
          assert.equal(sig.embedding_usage, undefined);
          const feat = extractSampleFeatures(`struct_basic_${i}`, sig.units, { lambda: 1.0 });
          assert.equal(feat.R.relational_available, false);
          const pred = predictWithArtifact({
            artifact: m3Artifact,
            featuresOutput: feat,
            sampleContext: { origin_type: 'custom_upload', embedding_model: null },
          });
          assert.equal(pred.status, 'PREDICTED');
          assert.equal(pred.experimental_model_id, 'M3-T');
          assert.equal(pred.calibration_status, 'UNAVAILABLE');
          assert.ok(pred.interpretability && pred.interpretability.reconstruction_error < 1e-9);
        }
      }
    );

    // 8. Mobile detector label formatting check
    await check('Detector dropdown option labels are concise and human-readable', () => {
      for (const m of models) {
        const label = formatDetectorOptionLabel(m);
        assert.ok(
          label.length <= 48,
          `Detector option label too wide for mobile select: "${label}"`
        );
        assert.ok(
          !label.includes('mdl_'),
          `Raw artifact ID should not appear in primary dropdown: "${label}"`
        );
      }
    });

    console.log(`\n=== All ${passed} Final Release Patch checks passed! ===\n`);
  } finally {
    if (originalCapContent !== null) {
      fs.writeFileSync(capPath, originalCapContent, 'utf-8');
    }
  }
}

run().catch((err) => {
  console.error('Final Release Patch Verification FAILED:', err);
  process.exit(1);
});
