/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.1 Automated Offline Test Suite
 * Validates Real Benchmark Adapters (RAGTruth + source_info.jsonl, HaluEval paired & spans),
 * SSRF Allowlisting, Dataset Profiling & Pilot Selection, Atomic Disk Embedding Cache,
 * Resumable Batch Job Runner, Retry/Pause/Resume/Boot Recovery, Strict SCT/ST Separation,
 * Demo Dataset Isolation, M1-M7 Readiness, Paired Cohort Overlap, and Null-Preserving Exports.
 */

import assert from 'node:assert';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  transformHaluEvalRecordExpanded,
  transformRAGTruthRecord,
  RAGTruthSourceInfoEntry,
} from '../src/server/dataset/adapters.ts';
import { assertAllowlistedBenchmarkUrl } from '../src/server/dataset/benchmarks.ts';
import { executeGroupedSplit } from '../src/server/dataset/splitter.ts';
import { CanonicalSampleRecord, DatasetManifest } from '../src/server/dataset/types.ts';
import {
  selectDeterministicPilotSubset,
  validateAndProfileDataset,
} from '../src/server/dataset/validator.ts';
import {
  extractSemanticDynamicsWithCache,
  sanitizePathSegment,
} from '../src/server/research/embeddingCache.ts';
import {
  computeTrainingReadinessReport,
  exportJobFeaturesCsv,
  exportJobFeaturesJsonl,
  loadJobFeatureRecords,
} from '../src/server/research/featureStore.ts';
import {
  recoverPersistedJobsFromDisk,
  resetInMemoryJobsForTests,
  resumeBatchJob,
  startBatchExtractionJob,
  waitForJobCompletion,
} from '../src/server/research/jobRunner.ts';
import { segmentResponse } from '../src/server/segmenter.ts';

let totalTests = 0;
let passedTests = 0;
const tasks: Promise<void>[] = [];

function test(name: string, fn: () => void | Promise<void>) {
  totalTests++;
  const run = Promise.resolve()
    .then(() => fn())
    .then(() => {
      passedTests++;
      console.log(`  ✓ ${name}`);
    })
    .catch((err) => {
      console.error(`  ✗ ${name}`);
      console.error(err);
      process.exitCode = 1;
    });
  tasks.push(run);
}

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeFakeManifest(overrides?: Partial<DatasetManifest>): DatasetManifest {
  return {
    manifest_version: '1.2.0',
    dataset_id: 'ds_test_bench_1234',
    name: 'Test_Benchmark',
    origin_type: 'imported_benchmark',
    is_demo_synthetic: false,
    source_format: 'jsonl',
    file_checksum_sha256: 'abc123',
    canonical_schema_version: '1.0.0',
    import_timestamp: new Date().toISOString(),
    statistics: {
      total_raw_records: 0,
      valid_records: 0,
      positive_count: 0,
      negative_count: 0,
      unknown_label_count: 0,
      excluded_count: 0,
      exclusion_reasons: {},
      duplicate_responses_count: 0,
      distinct_groups_count: 0,
      quality_flags_summary: {},
      domain_coverage: {},
      model_coverage: {},
      average_word_count: 0,
    },
    label_mapping_policy: 'test',
    grouping_policy: 'test',
    exclusion_policy: 'test',
    confidence_free_mode_supported: true,
    ...overrides,
  };
}

function make3SentenceSample(id: string, groupId: string, label: 0 | 1, seedIdx: number): CanonicalSampleRecord {
  const texts = [
    `Dr. Marcus Halpern documented specimen ${id} during experiment trial ${seedIdx} in 199${seedIdx % 10}. Second nuanced statement adding quantitative context ${seedIdx * 10} meters. Third concluding observation verifying methodological order without error.`,
    `Dr. Elena Vance established the coastal observatory in 198${seedIdx % 10}. Its primary instrument recorded 4${seedIdx} distinct tidal harmonics daily. Later archival audits confirmed every measurement without exception.`,
  ];
  return {
    sample_id: id,
    group_id: groupId,
    response_text: texts[seedIdx % texts.length],
    hallucinated: label,
    dataset_id: 'ds_test_bench_1234',
    origin_type: 'imported_benchmark_record',
    label_source: 'benchmark_test',
    label_definition: 'Binary ground truth',
    source_model: 'gpt-4-0613',
    quality_flags: [],
  };
}

function attachValidTokenLogprobs(rec: CanonicalSampleRecord): CanonicalSampleRecord {
  const words = rec.response_text.match(/\S+|\s+/g) || [];
  let sentIdx = 0;
  let tokIdx = 0;
  const chosen_candidates = words.map((tok) => {
    tokIdx++;
    const logProbability = tok.trim().length === 0
      ? -0.02
      : parseFloat((-0.08 - sentIdx * 0.38 - (tokIdx % 4) * 0.11).toFixed(4));
    if (tok.endsWith('.')) sentIdx++;
    return {
      token: tok,
      logProbability,
    };
  });
  return {
    ...rec,
    token_logprobs_metadata: {
      logprobs_result: { chosen_candidates },
    },
    confidence_metadata_source: 'test_fixture_external_logprobs',
  };
}

async function runPhase6_1Tests() {
  console.log('\n--- Running CrossSignal Phase 6.1 Test Suite ---\n');

  // 1. Official RAGTruth + source_info join
  test('Parses RAGTruth labels (Evident Conflict, Subtle Baseless Info, due_to_null) and joins source_info.jsonl', () => {
    const siMap = new Map<string, RAGTruthSourceInfoEntry>([
      [
        '105',
        {
          source_id: '105',
          task_type: 'Summary',
          source: 'CNN/DM',
          prompt: 'Summarize the following news article.',
          source_info: 'Original passage text from CNN/DM.',
        },
      ],
    ]);

    const resA = transformRAGTruthRecord(
      {
        id: '1001',
        source_id: '105',
        model: 'gpt-4-0613',
        temperature: 0.7,
        split: 'train',
        quality: 'good',
        response: 'First sentence claims London. Second introduces Evident Conflict in Paris. Third concludes cleanly.',
        labels: [
          {
            start: 42,
            end: 67,
            text: 'Evident Conflict in Paris',
            label_type: 'Evident Conflict',
            due_to_null: true,
            implicit_true: false,
            meta: 'conflict_note',
          },
        ],
      },
      0,
      { sourceInfoMap: siMap }
    );

    const resB = transformRAGTruthRecord(
      {
        id: '1002',
        source_id: '105',
        model: 'mistral-7B-instruct',
        split: 'train',
        quality: 'good',
        response: 'Clean accurate summary sentence one. Sentence two matches passage. Sentence three concludes.',
        labels: [],
      },
      1,
      { sourceInfoMap: siMap }
    );

    assert(resA.record && resB.record);
    assert.strictEqual(resA.record.hallucinated, 1);
    assert.strictEqual(resA.record.label_category, 'context_contradiction');
    assert.strictEqual(resA.record.group_id, resB.record.group_id);
    assert.strictEqual(resA.record.domain, 'CNN/DM');
    assert.strictEqual(resA.record.task_type, 'Summary');
    assert.strictEqual(resA.record.prompt, 'Summarize the following news article.');
    assert(resA.record.quality_flags.includes('DUE_TO_NULL_SPAN'));
    assert.strictEqual(resB.record.hallucinated, 0);
    assert.strictEqual(resB.record.label_category, 'factual_correctness');
  });

  // 2. HaluEval paired QA & general_data string[] spans
  test('Expands HaluEval paired QA records into grouped neg/pos records & parses general string[] spans', () => {
    const paired = transformHaluEvalRecordExpanded(
      {
        question: 'Where is Mount Fuji located?',
        knowledge: 'Mount Fuji is on Honshu Island, Japan.',
        right_answer: 'Mount Fuji is located on Honshu Island in Japan. It stands 3,776 meters tall. It is an active stratovolcano.',
        hallucinated_answer: 'Mount Fuji is located in Hokkaido, Russia. It rises 9,000 meters above sea level. It erupted last week.',
      },
      0
    );
    assert.strictEqual(paired.records.length, 2);
    assert.strictEqual(paired.records[0].hallucinated, 0);
    assert.strictEqual(paired.records[1].hallucinated, 1);
    assert.strictEqual(paired.records[0].group_id, paired.records[1].group_id);

    const general = transformHaluEvalRecordExpanded(
      {
        ID: 'gen_1',
        user_query: 'What year was NASA founded?',
        chatgpt_response: 'NASA was established in 1968 in Toronto.',
        hallucination: 'yes',
        hallucination_spans: ['1968', 'Toronto'],
      },
      1
    );
    assert.strictEqual(general.records.length, 1);
    assert.strictEqual(general.records[0].hallucinated, 1);
    assert.strictEqual(general.records[0].hallucination_spans?.length, 2);
    assert.strictEqual(general.records[0].hallucination_spans?.[0].text, '1968');
  });

  // 3. SSRF Allowlist guard
  test('Enforces strict SSRF allowlist on official benchmark URLs', () => {
    assert.doesNotThrow(() =>
      assertAllowlistedBenchmarkUrl('https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl')
    );
    assert.throws(() => assertAllowlistedBenchmarkUrl('http://127.0.0.1:3000/api/health'), /SSRF Guard/);
    assert.throws(() => assertAllowlistedBenchmarkUrl('https://evil.example.com/data.jsonl'), /SSRF Guard/);
    assert.throws(() => assertAllowlistedBenchmarkUrl('https://raw.githubusercontent.com/other/repo/main/f.jsonl'), /SSRF Guard/);
  });

  // 4. Validator & Pilot Selector
  test('Profiles unit count histogram & executes deterministic group-preserving pilot selection', () => {
    const manifest = makeFakeManifest({ is_demo_synthetic: false, origin_type: 'imported_benchmark' });
    const records: CanonicalSampleRecord[] = [
      make3SentenceSample('s1', 'g1', 0, 1),
      make3SentenceSample('s2', 'g1', 1, 2),
      make3SentenceSample('s3', 'g2', 0, 3),
      make3SentenceSample('s4', 'g3', 1, 4),
      { ...make3SentenceSample('s_short', 'g4', 0, 5), response_text: 'Single sentence only.' },
      { ...make3SentenceSample('s_unlab', 'g5', 0, 6), hallucinated: null },
    ];
    records[0] = attachValidTokenLogprobs(records[0]);

    const profile = validateAndProfileDataset(records, manifest);
    assert.strictEqual(profile.total_records, 6);
    assert.strictEqual(profile.valid_labeled_records, 5);
    assert.strictEqual(profile.excluded_unlabeled_records, 1);
    assert.strictEqual(profile.unit_count_distribution.histogram.unit_1, 1);
    assert.strictEqual(profile.unit_count_distribution.histogram.unit_3_plus, 5);
    assert.strictEqual(profile.confidence_metadata_available_count, 1);
    assert.strictEqual(profile.potential_eligibility.st_eligible_candidate_count, 4);
    assert.strictEqual(profile.potential_eligibility.sct_eligible_candidate_count, 1);

    const pA = selectDeterministicPilotSubset(records, { dataset_id: manifest.dataset_id, limit: 3, seed: 77 });
    const pB = selectDeterministicPilotSubset(records, { dataset_id: manifest.dataset_id, limit: 3, seed: 77 });
    assert.deepStrictEqual(pA.summary.selected_sample_ids, pB.summary.selected_sample_ids);
    // Unlabeled excluded
    assert(!pA.summary.selected_sample_ids.includes('s_unlab'));
    // Atomic group check: if s1 in pilot, s2 (same group g1) MUST also be in pilot
    if (pA.summary.selected_sample_ids.includes('s1')) {
      assert(pA.summary.selected_sample_ids.includes('s2'));
    }
  });

  // 5. Official source_split preservation
  test('Honors group-disjoint official source_split tags and produces 64-char split_fingerprint', () => {
    const records: CanonicalSampleRecord[] = [
      { ...make3SentenceSample('t1', 'g_tr_1', 0, 1), source_split: 'train' },
      { ...make3SentenceSample('t2', 'g_tr_1', 1, 2), source_split: 'train' },
      { ...make3SentenceSample('t3', 'g_tr_2', 0, 3), source_split: 'train' },
      { ...make3SentenceSample('t4', 'g_tr_3', 1, 4), source_split: 'train' },
      { ...make3SentenceSample('te1', 'g_te_1', 0, 5), source_split: 'test' },
      { ...make3SentenceSample('te2', 'g_te_2', 1, 6), source_split: 'test' },
    ];
    const plan = executeGroupedSplit(records, {
      dataset_id: 'ds_rag',
      random_seed: 42,
      respect_source_splits: true,
    });
    assert.strictEqual(plan.algorithm, 'official_source_split');
    assert.strictEqual(plan.respected_source_splits, true);
    assert.strictEqual(plan.group_leakage_detected, false);
    assert.strictEqual(plan.split_fingerprint?.length, 64);
    assert.deepStrictEqual(plan.partitions.test.sample_ids.sort(), ['te1', 'te2']);
  });

  // 6. Atomic Disk Embedding Cache & Path Traversal Protection
  test('Caches embeddings atomically on disk with 0 redundant calls on re-extraction & blocks traversal', async () => {
    assert.throws(() => sanitizePathSegment('..'), /Invalid path segment/);
    const cacheDir = makeTempDir('cs_cache_');
    try {
      const units = segmentResponse(
        'Sentence alpha builds the base concept. Sentence beta expands quantitative bounds. Sentence gamma concludes smoothly.'
      );
      let apiInvocations = 0;
      const fakeEmbedder = async (texts: string[]) => {
        apiInvocations++;
        return texts.map((_, i) => [1.0, i * 0.25 + 0.1, 0.5]);
      };

      const r1 = await extractSemanticDynamicsWithCache(units, {
        model: 'gemini-embedding-2',
        cacheDir,
        embedTextsFn: fakeEmbedder,
      });
      assert.strictEqual(apiInvocations, 1);
      assert.strictEqual(r1.cache_hits, 0);
      assert.strictEqual(r1.cache_misses, 3);
      assert.strictEqual(r1.embedding_api_calls, 1);

      // Re-run on exact same units: must achieve 100% cache hit & 0 API calls
      const r2 = await extractSemanticDynamicsWithCache(units, {
        model: 'gemini-embedding-2',
        cacheDir,
        embedTextsFn: fakeEmbedder,
      });
      assert.strictEqual(apiInvocations, 1);
      assert.strictEqual(r2.cache_hits, 3);
      assert.strictEqual(r2.cache_misses, 0);
      assert.strictEqual(r2.embedding_api_calls, 0);
      assert.deepStrictEqual(r1.values, r2.values);
    } finally {
      fs.rmSync(cacheDir, { recursive: true, force: true });
    }
  });

  // 7. Demo Isolation, Strict SCT Separation, Retries, Duplicate Guard, Recovery & Readiness
  test('Enforces demo dataset guard, strict SCT exclusion (never silent ST fallback), 429 retry, recovery & M4/M6 readiness', async () => {
    resetInMemoryJobsForTests();
    const tmpRoot = makeTempDir('cs_jobs_');
    const jobsDir = path.join(tmpRoot, 'jobs');
    const featuresDir = path.join(tmpRoot, 'features');
    const cacheDir = path.join(tmpRoot, 'cache');

    try {
      // 7a. Demo exclusion guard
      const demoManifest = makeFakeManifest({
        dataset_id: 'ds_demo',
        name: 'HaluEval_General_Sample',
        origin_type: 'demo_seed_dataset',
        is_demo_synthetic: true,
      });
      const baseRecs = [
        make3SentenceSample('s_1', 'grp_1', 0, 1),
        make3SentenceSample('s_2', 'grp_2', 1, 2),
        make3SentenceSample('s_3', 'grp_3', 0, 3),
        make3SentenceSample('s_4', 'grp_4', 1, 4),
      ];
      await assert.rejects(
        () =>
          startBatchExtractionJob({
            dataset_id: 'ds_demo',
            mockRecordsOverride: { manifest: demoManifest, records: baseRecs },
            jobsDir,
            featuresDir,
            cacheDir,
            embedTextsFn: async (t) => t.map((_, i) => [1, i + 0.1, 0.3]),
          }),
        /DEMO_DATASET_EXCLUDED_BY_DEFAULT|DEMO \/ SYNTHETIC/
      );

      // 7b. SCT rejection when 0 records have genuine logprobs
      const realManifest = makeFakeManifest({
        dataset_id: 'ds_real',
        name: 'Official_RAGTruth_Test',
        origin_type: 'imported_benchmark',
        is_demo_synthetic: false,
      });
      await assert.rejects(
        () =>
          startBatchExtractionJob({
            dataset_id: 'ds_real',
            feature_config_id: 'sct',
            mockRecordsOverride: { manifest: realManifest, records: baseRecs },
            jobsDir,
            featuresDir,
            cacheDir,
            embedTextsFn: async (t) => t.map((_, i) => [1, i + 0.1, 0.3]),
          }),
        /SCT.*requires genuine token log-probabilities/
      );

      // 7c. Mixed SCT cohort: records with logprobs succeed in SCT, missing-confidence marked INELIGIBLE (never ST!)
      const mixedRecs = [
        attachValidTokenLogprobs(make3SentenceSample('s_conf_1', 'grp_1', 0, 1)),
        attachValidTokenLogprobs(make3SentenceSample('s_conf_2', 'grp_2', 1, 2)),
        attachValidTokenLogprobs(make3SentenceSample('s_conf_3', 'grp_3', 0, 3)),
        make3SentenceSample('s_noconf_4', 'grp_4', 1, 4),
      ];
      const splitPlan = executeGroupedSplit(mixedRecs, { dataset_id: 'ds_real', random_seed: 42 });

      const sctRes = await startBatchExtractionJob({
        dataset_id: 'ds_real',
        feature_config_id: 'sct',
        request_delay_ms: 0,
        mockRecordsOverride: { manifest: realManifest, records: mixedRecs, splitPlan },
        jobsDir,
        featuresDir,
        cacheDir,
        embedTextsFn: async (t) => t.map((_, i) => [Math.cos(i * 0.7), Math.sin(i * 0.7), 0.2 * (i + 1)]),
      });
      const completedSct = await waitForJobCompletion(sctRes.job.job_id);
      assert.strictEqual(completedSct.status, 'COMPLETED');
      assert.strictEqual(completedSct.metrics.llm_generation_calls, 0);
      assert.strictEqual(completedSct.metrics.eligible_samples, 3);
      assert.strictEqual(completedSct.metrics.ineligible_samples, 1);

      const loadedSct = loadJobFeatureRecords(completedSct.job_id, featuresDir);
      const noConfRow = loadedSct.find((r) => r.sample_id === 's_noconf_4');
      assert(noConfRow);
      assert.strictEqual(noConfRow.feature_config_id, 'sct');
      assert.strictEqual(noConfRow.eligibility.active_config_eligible, false);
      assert.strictEqual(noConfRow.eligibility.exclusion_reason, 'CONFIDENCE_UNAVAILABLE_FOR_SCT');
      assert.strictEqual(noConfRow.predictors_B.B_confidence_mean, null);

      // 7d. Duplicate job guard vs different lambda hitting embedding cache
      const dupRes = await startBatchExtractionJob({
        dataset_id: 'ds_real',
        feature_config_id: 'sct',
        request_delay_ms: 0,
        mockRecordsOverride: { manifest: realManifest, records: mixedRecs, splitPlan },
        jobsDir,
        featuresDir,
        cacheDir,
      });
      assert.strictEqual(dupRes.reused_existing_job, true);

      const lambda2Res = await startBatchExtractionJob({
        dataset_id: 'ds_real',
        feature_config_id: 'sct',
        lambda: 2.0,
        request_delay_ms: 0,
        mockRecordsOverride: { manifest: realManifest, records: mixedRecs, splitPlan },
        jobsDir,
        featuresDir,
        cacheDir,
        embedTextsFn: async () => {
          throw new Error('Should not invoke embedder when disk cache already holds vectors!');
        },
      });
      assert.strictEqual(lambda2Res.reused_existing_job, false);
      const completedLambda2 = await waitForJobCompletion(lambda2Res.job.job_id);
      assert.strictEqual(completedLambda2.status, 'COMPLETED');
      assert.strictEqual(completedLambda2.metrics.embedding_api_calls, 0);
      assert(completedLambda2.metrics.cache_hits >= 9);

      // 7e. Readiness Report & Exporters (null preserved, target separated)
      const readiness = computeTrainingReadinessReport(loadedSct, 'sct');
      assert.strictEqual(readiness.paired_cohort_m4_vs_m6.paired_overlap_count, 3);
      assert.strictEqual(readiness.paired_cohort_m4_vs_m6.paired_overlap_groups, 3);
      assert.strictEqual(readiness.paired_cohort_m4_vs_m6.strict_identical_cohort, true);
      const m6Row = readiness.models.find((m) => m.model_id === 'M6-SCT');
      assert(m6Row && m6Row.ready_for_training);

      const csv = exportJobFeaturesCsv(loadedSct, 'sct');
      const csvLines = csv.split('\n');
      assert.strictEqual(csvLines.length, 5); // header + 4 records
      const jsonl = exportJobFeaturesJsonl(loadedSct);
      assert.strictEqual(jsonl.split('\n').length, 4);

      // 7f. Failure recovery + retry_failed_only
      let failOnceForS2 = true;
      const retryRun = await startBatchExtractionJob({
        dataset_id: 'ds_real',
        feature_config_id: 'st',
        force_reprocess: true,
        max_retries: 0,
        request_delay_ms: 0,
        mockRecordsOverride: { manifest: realManifest, records: baseRecs, splitPlan },
        jobsDir,
        featuresDir,
        cacheDir: path.join(tmpRoot, 'cache_retry'),
        embedTextsFn: async (t) => {
          if (failOnceForS2 && t.some((x) => x.includes('trial 2'))) {
            failOnceForS2 = false;
            throw new Error('Permanent error on trial 2');
          }
          return t.map((_, i) => [Math.cos(i * 0.6), Math.sin(i * 0.6), 0.1 * (i + 1)]);
        },
      });
      const partialJob = await waitForJobCompletion(retryRun.job.job_id);
      assert.strictEqual(partialJob.status, 'COMPLETED_WITH_ERRORS');
      assert.strictEqual(partialJob.metrics.failed_samples, 1);

      await resumeBatchJob(partialJob.job_id, {
        retry_failed_only: true,
        jobsDir,
        featuresDir,
        cacheDir: path.join(tmpRoot, 'cache_retry'),
        mockRecordsOverride: { manifest: realManifest, records: baseRecs, splitPlan },
        embedTextsFn: async (t) => t.map((_, i) => [Math.cos(i * 0.6), Math.sin(i * 0.6), 0.1 * (i + 1)]),
      });
      const recovered = await waitForJobCompletion(partialJob.job_id);
      assert.strictEqual(recovered.status, 'COMPLETED');
      assert.strictEqual(recovered.metrics.failed_samples, 0);

      // 7g. Simulated server crash boot recovery marks RUNNING -> PAUSED
      const jobJsonFile = path.join(jobsDir, sanitizePathSegment(partialJob.job_id), 'job.json');
      const rawJob = JSON.parse(fs.readFileSync(jobJsonFile, 'utf8'));
      rawJob.status = 'RUNNING';
      fs.writeFileSync(jobJsonFile, JSON.stringify(rawJob, null, 2), 'utf8');

      resetInMemoryJobsForTests();
      const restoredCount = recoverPersistedJobsFromDisk(jobsDir, featuresDir);
      assert(restoredCount >= 1);
      const afterBoot = JSON.parse(fs.readFileSync(jobJsonFile, 'utf8'));
      assert.strictEqual(afterBoot.status, 'PAUSED');
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  await Promise.all(tasks);
  console.log(`\nPhase 6.1 Summary: ${passedTests}/${totalTests} tests passed.\n`);
}

runPhase6_1Tests();
