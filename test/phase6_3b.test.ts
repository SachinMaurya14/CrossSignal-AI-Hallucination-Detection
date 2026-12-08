/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3B Automated Offline Test Suite
 * Validates:
 * 1. Artifact-aware batch reconciliation (89 COMPLETED claiming only 25 valid JSON files -> 25 completed/eligible, 64 RECOVERY_REQUIRED, corrupt JSON detection)
 * 2. Offline cache & sibling-job reconstruction (recoverJobArtifactsFromCache reconstructs missing records with 0 API calls)
 * 3. Portable ZIP backup export + SHA-256 inventory manifest + secret exclusion (never exports .env* / keys)
 * 4. Portable ZIP backup import restoration + skip_existing conflict safety + checksum tamper rejection + zip-slip traversal rejection
 * 5. Relational Math R-V1..R-V4: R-V1 baseline untouched, soft d2 bounded monotonic on opp-sign, weighted D2 scaling, strict lagged Pearson n>=5 & zero-var guards
 * 6. R-V5 Training-Reference Normalizer: fitted strictly on split="train", LEAKAGE_VIOLATION guard, zero-MAD guard, preserves S_0=null, resolves 3-unit ±0.6745 collapse
 * 7. Training-only feature pruning: LEAKAGE_VIOLATION on non-train, removes R_directional_conflict_rate in R-V2 ST while preserving R-V1 verbatim, detects zero-variance
 * 8. Development-only training guardrails: BLOCKED cleanly on single-class validation cohort; succeeds with locked held-out test partition + paired M4/M6 verification
 */

import assert from 'node:assert';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { CanonicalSampleRecord, DatasetManifest } from '../src/server/dataset/types.ts';
import { extractSampleFeatures } from '../src/server/features.ts';
import { verifyPairedModelComparison } from '../src/server/ml/pairedComparison.ts';
import {
  evaluateModelOnTestPartition,
  loadTrainedModelArtifact,
  resetTrainingStateForTests,
  startTrainingJob,
  waitForTrainingJob,
} from '../src/server/ml/trainer.ts';
import {
  createZipArchive,
  exportResearchBackupArchive,
  importResearchBackupArchive,
  parseZipArchive,
} from '../src/server/research/backup.ts';
import { computeFeatureDiagnostics } from '../src/server/research/diagnostics.ts';
import { computeTextSha256, writeCachedEmbedding } from '../src/server/research/embeddingCache.ts';
import {
  buildPersistedFeatureRecord,
  PersistedFeatureRecord,
  savePersistedFeatureRecord,
} from '../src/server/research/featureStore.ts';
import {
  BatchJobRecord,
  getBatchJob,
  JobSampleState,
  recoverJobArtifactsFromCache,
  recoverPersistedJobsFromDisk,
  resetInMemoryJobsForTests,
} from '../src/server/research/jobRunner.ts';
import {
  computeStrictLaggedPearson,
  extractVersionedSampleFeatures,
  fitTrainingFeaturePruningPolicy,
  fitTrainingReferenceNormalizer,
  getVersionedPredictorColumns,
  recomputePersistedRecordWithVersion,
  softBoundedDistance,
  weightedDirectionalConflict,
} from '../src/server/research/relationalMath.ts';
import { segmentResponse } from '../src/server/segmenter.ts';
import { extractStructuralDynamics } from '../src/server/signals/structural.ts';
import type { UnitSignals } from '../src/server/types.ts';

function makeDeterministicVector(seedStr: string, dim: number = 12): number[] {
  const hash = crypto.createHash('sha256').update(seedStr).digest();
  const vec: number[] = [];
  for (let i = 0; i < dim; i++) {
    vec.push((hash[i % hash.length] / 255) * 2 - 1);
  }
  const norm = Math.sqrt(vec.reduce((a, b) => a + b * b, 0)) || 1;
  return vec.map((x) => x / norm);
}

function makeRecordFromText(params: {
  sample_id: string;
  group_id: string;
  split: 'train' | 'validation' | 'test';
  label: 0 | 1;
  text: string;
  job_id?: string;
  dataset_id?: string;
  displacements?: number[];
  structuralOverrides?: number[];
}): { canon: CanonicalSampleRecord; featRec: PersistedFeatureRecord } {
  const segs = segmentResponse(params.text);
  const struct = extractStructuralDynamics(segs);
  const canon: CanonicalSampleRecord = {
    sample_id: params.sample_id,
    dataset_id: params.dataset_id || 'ds_test_63b',
    source_record_id: params.sample_id,
    group_id: params.group_id,
    prompt: `Explain topic ${params.group_id}`,
    response_text: params.text,
    hallucinated: params.label,
    label_source: 'benchmark_ground_truth',
    label_definition: 'Binary hallucination label',
    origin_type: 'imported_benchmark_record',
    quality_flags: [],
  };

  const units: UnitSignals[] = segs.map((su, idx) => {
    const sDisp =
      idx === 0
        ? null
        : params.displacements && params.displacements[idx] !== undefined
        ? params.displacements[idx]
        : parseFloat((0.18 + 0.09 * ((idx + (params.label ? 2 : 0)) % 5) + (idx % 2) * 0.04).toFixed(4));
    const stObj = { ...struct[idx] };
    if (params.structuralOverrides && params.structuralOverrides[idx] !== undefined) {
      stObj.raw_metric_composite = params.structuralOverrides[idx];
    }
    return {
      unit_index: su.unit_index,
      text: su.text,
      semantic:
        sDisp === null
          ? null
          : {
              displacement: sDisp,
              embedding_dimension: 12,
              source: 'gemini_embedding',
              model: 'gemini-embedding-2',
            },
      confidence: {
        confidence_score: null,
        mean_logprob: null,
        min_logprob: null,
        low_confidence_token_ratio: null,
        aligned_token_count: 0,
        unaligned_token_count: 0,
        alignment_coverage: 0,
        alignment_method: 'none',
        confidence_available: false,
        unavailable_reason: 'ST offline fixture',
      },
      structural: stObj,
    };
  });

  const features = extractSampleFeatures(params.sample_id, units, {
    preferred_config: 'st',
    lambda: 1.0,
  });

  const manifest: DatasetManifest = {
    manifest_version: '1.0.0',
    dataset_id: canon.dataset_id,
    name: 'Test_63B_Dataset',
    origin_type: 'imported_benchmark',
    is_demo_synthetic: false,
    source_format: 'jsonl',
    file_checksum_sha256: 'test_checksum',
    canonical_schema_version: '1.0.0',
    research_schema_version: '1.1.0',
    import_timestamp: new Date().toISOString(),
    label_mapping_policy: 'explicit_binary',
    grouping_policy: 'group_id',
    exclusion_policy: 'strict',
    confidence_free_mode_supported: true,
    statistics: {
      total_raw_records: 30,
      valid_records: 30,
      positive_count: 15,
      negative_count: 15,
      unknown_label_count: 0,
      excluded_count: 0,
      exclusion_reasons: {},
      duplicate_responses_count: 0,
      distinct_groups_count: 15,
      quality_flags_summary: {},
      domain_coverage: {},
      model_coverage: {},
      average_word_count: 35,
    },
  };

  const featRec = buildPersistedFeatureRecord({
    job_id: params.job_id || 'job_test_63b',
    record: canon,
    manifest,
    split_assignment: params.split,
    config_id: 'st',
    embedding_model: 'gemini-embedding-2',
    units,
    features,
  });

  return { canon, featRec };
}

function createTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

async function runTests(): Promise<void> {
  console.log('=== CrossSignal Phase 6.3B Offline Verification Tests ===\n');

  const tempRoots: string[] = [];

  try {
    // -------------------------------------------------------------------------
    // Test 1: Artifact-aware reconciliation & corrupt JSON detection
    // -------------------------------------------------------------------------
    {
      const tmp = createTempDir('cs_63b_reconcile_');
      tempRoots.push(tmp);
      const jobsDir = path.join(tmp, 'jobs');
      const featuresDir = path.join(tmp, 'features');
      const cacheDir = path.join(tmp, 'cache');
      const jobId = 'job_reconcile_demo';
      fs.mkdirSync(path.join(jobsDir, jobId), { recursive: true });
      fs.mkdirSync(path.join(featuresDir, jobId), { recursive: true });

      const sampleTexts = [
        'Alpha report opens cleanly here. In 2024 Berlin and Paris recorded 14 updates cleanly. Gamma section summarizes details clearly. Fourth note mentions 3 Tokyo metrics and Tokyo benchmarks carefully.',
        'One intro clause sits cleanly here. In 1998 Geneva tracked 22 systems carefully. Third unit notes London results.',
      ];

      // Build 10 target states claiming 8 COMPLETED, 1 FAILED, 1 PENDING,
      // while disk actually has ONLY 3 valid JSON feature files + 1 corrupt JSON file.
      const states: JobSampleState[] = [];
      for (let i = 0; i < 10; i++) {
        const sid = `s_${i}`;
        const st: JobSampleState = {
          sample_id: sid,
          group_id: `g_${Math.floor(i / 2)}`,
          split_assignment: i < 6 ? 'train' : i < 8 ? 'validation' : 'test',
          status: i < 8 ? 'COMPLETED' : i === 8 ? 'FAILED' : 'PENDING',
          attempts: 1,
          last_error: i === 8 ? 'API_TIMEOUT' : null,
          exclusion_reason: null,
          embedding_api_calls: 1,
          cache_hits: 0,
          cache_misses: 1,
          updated_at: new Date().toISOString(),
        };
        states.push(st);

        if (i < 3) {
          const { featRec } = makeRecordFromText({
            sample_id: sid,
            group_id: st.group_id,
            split: st.split_assignment as 'train' | 'validation' | 'test',
            label: (i % 2) as 0 | 1,
            text: sampleTexts[i % sampleTexts.length],
            job_id: jobId,
          });
          savePersistedFeatureRecord(featRec, featuresDir);
        } else if (i === 3) {
          // Deliberate corrupt JSON artifact
          fs.writeFileSync(path.join(featuresDir, jobId, `${sid}.json`), '{ "corrupt": ', 'utf8');
        }
      }

      const staleJob: BatchJobRecord = {
        job_id: jobId,
        job_signature: 'sig_reconcile',
        dataset_id: 'ds_missing_for_reconcile',
        dataset_name: 'ReconcileTest',
        split_id: null,
        split_fingerprint: null,
        feature_config_id: 'st',
        embedding_model: 'gemini-embedding-2',
        relational_lambda: 1.0,
        is_demo_dataset: false,
        allow_demo_dataset: false,
        pilot_limit: 10,
        pilot_seed: 42,
        concurrency: 1,
        request_delay_ms: 0,
        max_retries: 1,
        status: 'PAUSED',
        created_at: new Date().toISOString(),
        started_at: new Date().toISOString(),
        finished_at: null,
        updated_at: new Date().toISOString(),
        error_summary: null,
        audit_notes: [],
        metrics: {
          total_target_samples: 10,
          processed_samples: 8,
          completed_samples: 8,
          eligible_samples: 8,
          ineligible_samples: 0,
          failed_samples: 1,
          skipped_samples: 0,
          pending_samples: 1,
          progress_percent: 80,
          retry_attempts_total: 0,
          reconciled_outcome_sum: 10,
          estimated_embedding_calls: 10,
          estimated_units: 30,
          embedding_api_calls: 8,
          cache_hits: 0,
          cache_misses: 8,
          units_embedded: 24,
          retries_executed: 0,
          llm_generation_calls: 0,
        },
      };

      fs.writeFileSync(path.join(jobsDir, jobId, 'job.json'), JSON.stringify(staleJob, null, 2));
      fs.writeFileSync(path.join(jobsDir, jobId, 'sample_states.json'), JSON.stringify(states, null, 2));

      resetInMemoryJobsForTests();
      const loaded = recoverPersistedJobsFromDisk(jobsDir, featuresDir, cacheDir);
      assert.strictEqual(loaded, 1);

      const loadedEntry = getBatchJob(jobId);
      assert.ok(loadedEntry);
      assert.strictEqual(loadedEntry!.job.metrics.eligible_samples, 3);
      assert.strictEqual(loadedEntry!.job.metrics.completed_samples, 3);
      assert.strictEqual(loadedEntry!.job.metrics.artifact_validated_samples, 3);
      assert.strictEqual(loadedEntry!.job.metrics.corrupt_artifact_samples, 1);
      assert.strictEqual(loadedEntry!.job.metrics.recovery_required_samples, 5); // s_3..s_7
      assert.strictEqual(loadedEntry!.job.metrics.failed_samples, 1);
      assert.strictEqual(loadedEntry!.job.metrics.pending_samples, 1);
      assert.strictEqual(loadedEntry!.job.metrics.reconciled_outcome_sum, 10);
      assert.strictEqual(loadedEntry!.job.status, 'RECOVERY_REQUIRED');
      assert.strictEqual(loadedEntry!.sample_states[3].status, 'RECOVERY_REQUIRED');

      console.log('✓ Test 1 passed: Artifact-aware reconciliation caught missing + corrupt JSON without fake completions');
    }

    // -------------------------------------------------------------------------
    // Test 2: Strictly offline cache & sibling-job reconstruction (0 API calls)
    // -------------------------------------------------------------------------
    {
      const tmp = createTempDir('cs_63b_cache_rec_');
      tempRoots.push(tmp);
      const jobsDir = path.join(tmp, 'jobs');
      const featuresDir = path.join(tmp, 'features');
      const cacheDir = path.join(tmp, 'cache');
      const jobId = 'job_cache_recover';
      fs.mkdirSync(path.join(jobsDir, jobId), { recursive: true });
      fs.mkdirSync(path.join(featuresDir, jobId), { recursive: true });

      const text0 =
        'First observational claim sits cleanly here. In 2023 Rome and Oslo logged 19 signals cleanly. Third sentence extends quantitative nuance carefully.';
      const { canon: c0 } = makeRecordFromText({
        sample_id: 'rec_from_cache',
        group_id: 'g0',
        split: 'train',
        label: 1,
        text: text0,
        job_id: jobId,
      });

      // Populate embedding disk cache for each unit of c0
      for (const su of segmentResponse(text0)) {
        const vec = makeDeterministicVector(su.text, 12);
        writeCachedEmbedding(
          {
            cache_schema_version: '1.0.0',
            model: 'gemini-embedding-2',
            text_sha256: computeTextSha256(su.text),
            dimension: vec.length,
            vector: vec,
            cached_at: new Date().toISOString(),
          },
          cacheDir
        );
      }

      const text1 =
        'Sibling statement establishes baseline structure cleanly. Next Zurich and Vienna logged 15 entries in 2022 clearly. Closing unit adds extra clauses to differentiate cadence.';
      const { canon: c1, featRec: siblingRec } = makeRecordFromText({
        sample_id: 'rec_from_sibling',
        group_id: 'g1',
        split: 'validation',
        label: 0,
        text: text1,
        job_id: 'job_other_sibling',
      });
      savePersistedFeatureRecord(siblingRec, featuresDir);

      const text2 = 'Missing uncached sentence starts. Ends without cache.';
      const { canon: c2 } = makeRecordFromText({
        sample_id: 'still_missing',
        group_id: 'g2',
        split: 'test',
        label: 0,
        text: text2,
        job_id: jobId,
      });

      const jobRec: BatchJobRecord = {
        job_id: jobId,
        job_signature: 'sig_recover',
        dataset_id: 'ds_test_63b',
        dataset_name: 'Test_63B_Dataset',
        split_id: null,
        split_fingerprint: null,
        feature_config_id: 'st',
        embedding_model: 'gemini-embedding-2',
        relational_lambda: 1.0,
        is_demo_dataset: false,
        allow_demo_dataset: false,
        pilot_limit: 3,
        pilot_seed: 42,
        concurrency: 1,
        request_delay_ms: 0,
        max_retries: 1,
        status: 'RECOVERY_REQUIRED',
        created_at: new Date().toISOString(),
        started_at: new Date().toISOString(),
        finished_at: null,
        updated_at: new Date().toISOString(),
        error_summary: null,
        audit_notes: [],
        metrics: {
          total_target_samples: 3,
          processed_samples: 0,
          completed_samples: 0,
          eligible_samples: 0,
          ineligible_samples: 0,
          recovery_required_samples: 3,
          failed_samples: 0,
          skipped_samples: 0,
          pending_samples: 0,
          progress_percent: 0,
          retry_attempts_total: 0,
          reconciled_outcome_sum: 3,
          estimated_embedding_calls: 3,
          estimated_units: 8,
          embedding_api_calls: 0,
          cache_hits: 0,
          cache_misses: 0,
          units_embedded: 0,
          retries_executed: 0,
          llm_generation_calls: 0,
        },
      };

      const states: JobSampleState[] = [
        {
          sample_id: 'rec_from_cache',
          group_id: 'g0',
          split_assignment: 'train',
          status: 'RECOVERY_REQUIRED',
          attempts: 1,
          last_error: 'Missing artifact',
          exclusion_reason: null,
          embedding_api_calls: 1,
          cache_hits: 0,
          cache_misses: 1,
          updated_at: new Date().toISOString(),
        },
        {
          sample_id: 'rec_from_sibling',
          group_id: 'g1',
          split_assignment: 'validation',
          status: 'RECOVERY_REQUIRED',
          attempts: 1,
          last_error: 'Missing artifact',
          exclusion_reason: null,
          embedding_api_calls: 1,
          cache_hits: 0,
          cache_misses: 1,
          updated_at: new Date().toISOString(),
        },
        {
          sample_id: 'still_missing',
          group_id: 'g2',
          split_assignment: 'test',
          status: 'RECOVERY_REQUIRED',
          attempts: 1,
          last_error: 'Missing artifact',
          exclusion_reason: null,
          embedding_api_calls: 1,
          cache_hits: 0,
          cache_misses: 1,
          updated_at: new Date().toISOString(),
        },
      ];

      fs.writeFileSync(path.join(jobsDir, jobId, 'job.json'), JSON.stringify(jobRec, null, 2));
      fs.writeFileSync(path.join(jobsDir, jobId, 'sample_states.json'), JSON.stringify(states, null, 2));

      resetInMemoryJobsForTests();
      recoverPersistedJobsFromDisk(jobsDir, featuresDir, cacheDir);

      const recReport = recoverJobArtifactsFromCache(jobId, {
        jobsDir,
        featuresDir,
        cacheDir,
        mockRecordsOverride: {
          manifest: {
            manifest_version: '1.0.0',
            dataset_id: 'ds_test_63b',
            name: 'Test_63B_Dataset',
            origin_type: 'imported_benchmark',
            is_demo_synthetic: false,
            source_format: 'jsonl',
            file_checksum_sha256: 'test_checksum',
            canonical_schema_version: '1.0.0',
            research_schema_version: '1.1.0',
            import_timestamp: new Date().toISOString(),
            label_mapping_policy: 'explicit_binary',
            grouping_policy: 'group_id',
            exclusion_policy: 'strict',
            confidence_free_mode_supported: true,
            statistics: {
              total_raw_records: 3,
              valid_records: 3,
              positive_count: 1,
              negative_count: 2,
              unknown_label_count: 0,
              excluded_count: 0,
              exclusion_reasons: {},
              duplicate_responses_count: 0,
              distinct_groups_count: 3,
              quality_flags_summary: {},
              domain_coverage: {},
              model_coverage: {},
              average_word_count: 20,
            },
          },
          records: [c0, c1, c2],
        },
      });

      assert.strictEqual(recReport.recovered_count, 2);
      assert.deepStrictEqual(recReport.recovered_from_embedding_cache, ['rec_from_cache']);
      assert.deepStrictEqual(recReport.recovered_from_sibling_job, ['rec_from_sibling']);
      assert.strictEqual(recReport.remaining_recovery_required, 1);
      assert.strictEqual(recReport.llm_generation_calls, 0);
      assert.strictEqual(recReport.embedding_api_calls, 0);
      assert.ok(fs.existsSync(path.join(featuresDir, jobId, 'rec_from_cache.json')));
      assert.ok(fs.existsSync(path.join(featuresDir, jobId, 'rec_from_sibling.json')));

      console.log('✓ Test 2 passed: Offline cache & sibling-job recovery rebuilt 2 missing artifacts with 0 API calls');
    }

    // -------------------------------------------------------------------------
    // Tests 3 & 4: Portable ZIP Backup Export, Secret Exclusion, Restore, & Security Guards
    // -------------------------------------------------------------------------
    {
      const srcData = createTempDir('cs_63b_bkp_src_');
      const dstData = createTempDir('cs_63b_bkp_dst_');
      tempRoots.push(srcData, dstData);

      fs.mkdirSync(path.join(srcData, 'datasets', 'ds_1'), { recursive: true });
      fs.mkdirSync(path.join(srcData, 'research', 'models'), { recursive: true });
      fs.writeFileSync(
        path.join(srcData, 'datasets', 'ds_1', 'manifest.json'),
        JSON.stringify({ dataset_id: 'ds_1', name: 'BackupDS' }, null, 2)
      );
      fs.writeFileSync(
        path.join(srcData, 'research', 'models', 'mdl_1.json'),
        JSON.stringify({ model_id: 'mdl_1' }, null, 2)
      );
      // Secret traps that MUST NEVER be exported
      fs.writeFileSync(path.join(srcData, '.env'), 'GEMINI_API_KEY=SECRET_DO_NOT_LEAK\n');
      fs.writeFileSync(
        path.join(srcData, 'research', 'models', 'api_secret.json'),
        '{"secret":"nope"}'
      );

      const exported = exportResearchBackupArchive({
        dataRootDir: srcData,
        extraVirtualJsonFiles: [
          {
            archivePath: 'research/diagnostics/diag_sample.json',
            category: 'diagnostics',
            json: { ok: true },
          },
        ],
      });

      assert.strictEqual(exported.manifest.total_files, 3);
      assert.ok(!exported.zipBuffer.toString('utf8').includes('SECRET_DO_NOT_LEAK'));
      const parsedEntries = parseZipArchive(exported.zipBuffer);
      assert.ok(parsedEntries.has('backup_manifest.json'));
      assert.ok(parsedEntries.has('datasets/ds_1/manifest.json'));
      assert.ok(parsedEntries.has('research/models/mdl_1.json'));
      assert.ok(parsedEntries.has('research/diagnostics/diag_sample.json'));
      assert.ok(!parsedEntries.has('research/models/api_secret.json'));

      // Restore into clean dstData
      const res1 = importResearchBackupArchive(exported.zipBuffer, { targetDataDir: dstData });
      assert.strictEqual(res1.status, 'RESTORED');
      assert.strictEqual(res1.restored_count, 3);
      assert.strictEqual(res1.checksum_verified_entries, 3);
      assert.ok(fs.existsSync(path.join(dstData, 'datasets', 'ds_1', 'manifest.json')));

      // Non-destructive re-import (skip_existing)
      const res2 = importResearchBackupArchive(exported.zipBuffer, {
        targetDataDir: dstData,
        conflictPolicy: 'skip_existing',
      });
      assert.strictEqual(res2.restored_count, 0);
      assert.strictEqual(res2.skipped_existing_count, 3);

      // Tamper rejection (same byte length to trigger SHA-256 CHECKSUM_MISMATCH)
      const tamperTmp = createTempDir('cs_63b_tamper_');
      tempRoots.push(tamperTmp);
      const tamperedEntries = Array.from(parsedEntries.entries()).map(([k, v]) => ({
        archivePath: k,
        data:
          k === 'research/models/mdl_1.json'
            ? Buffer.from(JSON.stringify({ model_id: 'xdl_1' }, null, 2), 'utf8')
            : v,
      }));
      const tamperedZip = createZipArchive(tamperedEntries);
      assert.throws(
        () => importResearchBackupArchive(tamperedZip, { targetDataDir: tamperTmp }),
        /CHECKSUM_MISMATCH/
      );

      // Zip-slip path traversal rejection (both builder and importer reject traversal paths)
      assert.throws(
        () =>
          createZipArchive([
            { archivePath: 'backup_manifest.json', data: parsedEntries.get('backup_manifest.json')! },
            { archivePath: '../../evil.json', data: Buffer.from('{}') },
          ]),
        /ARCHIVE_SECURITY_ERROR/
      );
      const safeSlipSeed = createZipArchive([
        { archivePath: 'backup_manifest.json', data: parsedEntries.get('backup_manifest.json')! },
        { archivePath: 'datasets/x.json', data: Buffer.from('{}') },
      ]);
      const maliciousSlipZip = Buffer.from(
        safeSlipSeed.toString('latin1').replaceAll('datasets/x.json', '../../evil.json'),
        'latin1'
      );
      assert.throws(
        () => importResearchBackupArchive(maliciousSlipZip, { targetDataDir: dstData }),
        /ARCHIVE_SECURITY_ERROR/
      );

      console.log('✓ Tests 3 & 4 passed: Portable ZIP export, secret exclusion, SHA-256 tamper & zip-slip blocking');
    }

    // -------------------------------------------------------------------------
    // Test 5: Relational Math Versions (R-V1..R-V4)
    // -------------------------------------------------------------------------
    {
      // Soft bounded mismatch d2 monotonic on opposite signs
      assert.ok(Math.abs(softBoundedDistance(1, -1) - 2 / 3) < 1e-12);
      assert.ok(Math.abs(softBoundedDistance(2, -2) - 4 / 5) < 1e-12);
      assert.ok(softBoundedDistance(2, -2) > softBoundedDistance(1, -1));
      assert.ok(softBoundedDistance(1, -1) < 1.0);

      // Weighted directional conflict D2
      const smallOpp = weightedDirectionalConflict(0.2, -0.2); // q=0.04 => 0.03846
      const largeOpp = weightedDirectionalConflict(2.0, -2.0); // q=4.0 => 0.8
      assert.strictEqual(weightedDirectionalConflict(1.5, 0.5), 0);
      assert.ok(smallOpp > 0 && smallOpp < 0.05);
      assert.ok(Math.abs(largeOpp - 0.8) < 1e-12);
      assert.ok(largeOpp > smallOpp);

      // Strict lagged Pearson guards (<5 pairs -> null, zero variance -> null, >=5 valid -> exact)
      const shortLag = computeStrictLaggedPearson([null, 1, 2, 3, 4], [5, 4, 3, 2, 1], 0);
      assert.strictEqual(shortLag.r, null);
      assert.strictEqual(shortLag.status, 'INSUFFICIENT_PAIRS');

      const constLag = computeStrictLaggedPearson([null, 1, 1, 1, 1, 1], [1, 2, 3, 4, 5, 6], 0);
      assert.strictEqual(constLag.r, null);
      assert.strictEqual(constLag.status, 'DEGENERATE_ZERO_VARIANCE');

      const perfCorr = computeStrictLaggedPearson([null, 1, 2, 3, 4, 5], [0, 2, 4, 6, 8, 10], 0);
      assert.strictEqual(perfCorr.status, 'VALID');
      assert.strictEqual(perfCorr.pair_count, 5);
      assert.ok(Math.abs(perfCorr.r! - 1.0) < 1e-6);

      // Verify R-V1 stays bit-identical to legacy extractSampleFeatures
      const sampleUnits: UnitSignals[] = [
        {
          unit_index: 0,
          text: 'Unit zero.',
          semantic: null,
          confidence: { confidence_score: null, mean_logprob: null, min_logprob: null, low_confidence_token_ratio: null, aligned_token_count: 0, unaligned_token_count: 0, alignment_coverage: 0, alignment_method: 'none', confidence_available: false, unavailable_reason: 'none' },
          structural: { word_count: 5, char_count: 25, numeric_token_density: 0, entity_like_density: 0.1, vocabulary_repetition: 0, punctuation_density: 0.04, raw_metric_composite: 0.2 },
        },
        {
          unit_index: 1,
          text: 'Unit one.',
          semantic: { displacement: 0.3, embedding_dimension: 12, source: 'gemini_embedding', model: 'gemini-embedding-2' },
          confidence: { confidence_score: null, mean_logprob: null, min_logprob: null, low_confidence_token_ratio: null, aligned_token_count: 0, unaligned_token_count: 0, alignment_coverage: 0, alignment_method: 'none', confidence_available: false, unavailable_reason: 'none' },
          structural: { word_count: 8, char_count: 45, numeric_token_density: 0, entity_like_density: 0.2, vocabulary_repetition: 0.1, punctuation_density: 0.04, raw_metric_composite: 0.5 },
        },
        {
          unit_index: 2,
          text: 'Unit two.',
          semantic: { displacement: 0.6, embedding_dimension: 12, source: 'gemini_embedding', model: 'gemini-embedding-2' },
          confidence: { confidence_score: null, mean_logprob: null, min_logprob: null, low_confidence_token_ratio: null, aligned_token_count: 0, unaligned_token_count: 0, alignment_coverage: 0, alignment_method: 'none', confidence_available: false, unavailable_reason: 'none' },
          structural: { word_count: 10, char_count: 55, numeric_token_density: 0.1, entity_like_density: 0.1, vocabulary_repetition: 0.05, punctuation_density: 0.04, raw_metric_composite: 0.35 },
        },
        {
          unit_index: 3,
          text: 'Unit three.',
          semantic: { displacement: 0.15, embedding_dimension: 12, source: 'gemini_embedding', model: 'gemini-embedding-2' },
          confidence: { confidence_score: null, mean_logprob: null, min_logprob: null, low_confidence_token_ratio: null, aligned_token_count: 0, unaligned_token_count: 0, alignment_coverage: 0, alignment_method: 'none', confidence_available: false, unavailable_reason: 'none' },
          structural: { word_count: 14, char_count: 75, numeric_token_density: 0.15, entity_like_density: 0.25, vocabulary_repetition: 0.2, punctuation_density: 0.04, raw_metric_composite: 0.8 },
        },
      ];
      const legacy = extractSampleFeatures('s_v1_check', sampleUnits, { preferred_config: 'st', lambda: 1.0 });
      const rv1Out = extractVersionedSampleFeatures('s_v1_check', sampleUnits, { version_id: 'rv1', preferred_config: 'st' });
      assert.strictEqual(rv1Out.R.R_mismatch_mean, legacy.R.R_mismatch_mean);
      assert.strictEqual(rv1Out.R.R_composite_mean, legacy.R.R_composite_mean);
      assert.deepStrictEqual(rv1Out.B, legacy.B);

      const rv3dOut = extractVersionedSampleFeatures('s_v1_check', sampleUnits, { version_id: 'rv3_cand_d', preferred_config: 'st' });
      assert.ok(rv3dOut.R.R_mismatch_max! < 1.0, 'R-V3 Cand D mismatch should remain strictly < 1.0');

      console.log('✓ Test 5 passed: R-V1..R-V4 math invariants & lagged correlation guards verified');
    }

    // -------------------------------------------------------------------------
    // Test 6 & 7: R-V5 Training-Reference Normalizer & Training-Only Pruning
    // -------------------------------------------------------------------------
    {
      const fourUnitText =
        'Anchor clause initiates reasoning. Second sentence jumps cleanly. Third unit shifts rhythm and depth. Fourth sentence wraps the synthesis.';
      const threeUnitText =
        'Short intro sentence opens here. Second middle sentence introduces an abrupt point. Final closing sentence finishes.';

      const trainA = makeRecordFromText({
        sample_id: 'tr_a',
        group_id: 'ga',
        split: 'train',
        label: 0,
        text: fourUnitText,
        displacements: [0, 0.12, 0.45, 0.78],
        structuralOverrides: [0.15, 0.35, 0.65, 0.90],
      }).featRec;
      const trainB = makeRecordFromText({
        sample_id: 'tr_b',
        group_id: 'gb',
        split: 'train',
        label: 1,
        text: fourUnitText,
        displacements: [0, 0.25, 0.60, 0.30],
        structuralOverrides: [0.22, 0.48, 0.52, 0.77],
      }).featRec;
      const shortVal = makeRecordFromText({
        sample_id: 'va_short',
        group_id: 'gc',
        split: 'validation',
        label: 1,
        text: threeUnitText,
        displacements: [0, 0.18, 0.72],
        structuralOverrides: [0.20, 0.40, 0.85],
      }).featRec;

      // Non-train must throw LEAKAGE_VIOLATION
      assert.throws(
        () => fitTrainingReferenceNormalizer([trainA, shortVal], 'st'),
        /LEAKAGE_VIOLATION/
      );

      const normRef = fitTrainingReferenceNormalizer([trainA, trainB], 'st');
      assert.strictEqual(normRef.fitted_on_split, 'train');
      assert.strictEqual(normRef.signals.semantic.status, 'VALID');
      assert.strictEqual(normRef.signals.structural.status, 'VALID');
      assert.strictEqual(normRef.signals.semantic.observation_count, 6); // 3 transitions each * 2

      // Compare R-V1 vs R-V5 on 3-unit shortVal:
      // In R-V1, U_S falls on ±0.6745 collapse; in R-V5, t=0 stays null and t=1,2 take distinct continuous values
      assert.strictEqual(shortVal.features.unit_dynamics[0].U_semantic, null);
      assert.ok(
        Math.abs(Math.abs(shortVal.features.unit_dynamics[1].U_semantic!) - 0.6745) < 0.01
      );

      const shortValRv5 = recomputePersistedRecordWithVersion(shortVal, 'rv5_train_ref', {
        training_reference: normRef,
      });
      assert.strictEqual(shortValRv5.features.unit_dynamics[0].U_semantic, null);
      assert.notStrictEqual(
        Math.abs(shortValRv5.features.unit_dynamics[1].U_semantic!),
        Math.abs(shortValRv5.features.unit_dynamics[2].U_semantic!)
      );

      // Pruning policy: rejects validation split & removes R_directional_conflict_rate on rv2_cand_b ST
      assert.throws(
        () => fitTrainingFeaturePruningPolicy([trainA, shortVal], 'rv2_cand_b', 'st'),
        /LEAKAGE_VIOLATION/
      );

      const rv1Schema = getVersionedPredictorColumns('st', 'rv1');
      assert.ok(rv1Schema.r_columns.includes('R_directional_conflict_rate'));
      const rv2Pruning = fitTrainingFeaturePruningPolicy([trainA, trainB], 'rv2_cand_b', 'st');
      assert.ok(!rv2Pruning.retained_columns.includes('R_directional_conflict_rate'));
      assert.ok(
        rv2Pruning.removed_columns.some(
          (rc) =>
            rc.column === 'R_directional_conflict_rate' &&
            rc.category === 'static_mathematical_duplicate'
        )
      );

      console.log('✓ Tests 6 & 7 passed: R-V5 training-reference normalizer & training-only pruning verified');
    }

    // -------------------------------------------------------------------------
    // Test 8: Development-Only Training Guardrails, Test Lock & Paired M4 vs M6
    // -------------------------------------------------------------------------
    {
      const tmp = createTempDir('cs_63b_devtrain_');
      tempRoots.push(tmp);
      const featuresDir = path.join(tmp, 'features');
      const modelsDir = path.join(tmp, 'models');
      const trainingJobsDir = path.join(tmp, 'training_jobs');
      const normArtifactsDir = path.join(tmp, 'norm_artifacts');

      // Case A: Single-class validation split MUST return TRAINING_BLOCKED cleanly under development_only: true
      const singleClassValRecords: PersistedFeatureRecord[] = [];
      for (let i = 0; i < 12; i++) {
        const split: 'train' | 'validation' | 'test' = i < 8 ? 'train' : i < 10 ? 'validation' : 'test';
        const label: 0 | 1 = split === 'validation' ? 0 : ((i % 2) as 0 | 1);
        const { featRec } = makeRecordFromText({
          sample_id: `sc_${i}`,
          group_id: `g_${i}`,
          split,
          label,
          text: 'Initial claim opens cleanly here. Second point shifts to Berlin and Madrid in 2024 with 12 metrics. Third unit presents structured details cleanly. Fourth unit cites 4 Paris reports in Paris.',
          structuralOverrides: [0.15, 0.45, 0.25, 0.72],
        });
        singleClassValRecords.push(featRec);
      }

      const dummyJob: BatchJobRecord = {
        job_id: 'job_dev_blocked',
        job_signature: 'sig_dev_blocked',
        dataset_id: 'ds_dev',
        dataset_name: 'DevCohort',
        split_id: 'sp_dev',
        split_fingerprint: 'fp_dev',
        feature_config_id: 'st',
        embedding_model: 'gemini-embedding-2',
        relational_lambda: 1.0,
        is_demo_dataset: false,
        allow_demo_dataset: false,
        pilot_limit: null,
        pilot_seed: 42,
        concurrency: 1,
        request_delay_ms: 0,
        max_retries: 1,
        status: 'COMPLETED',
        created_at: new Date().toISOString(),
        started_at: new Date().toISOString(),
        finished_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
        error_summary: null,
        audit_notes: [],
        metrics: {
          total_target_samples: 12,
          processed_samples: 12,
          completed_samples: 12,
          eligible_samples: 12,
          ineligible_samples: 0,
          failed_samples: 0,
          skipped_samples: 0,
          pending_samples: 0,
          progress_percent: 100,
          retry_attempts_total: 0,
          reconciled_outcome_sum: 12,
          estimated_embedding_calls: 0,
          estimated_units: 48,
          embedding_api_calls: 0,
          cache_hits: 12,
          cache_misses: 0,
          units_embedded: 48,
          retries_executed: 0,
          llm_generation_calls: 0,
        },
      };

      resetTrainingStateForTests();
      let blockedErr: any = null;
      try {
        await startTrainingJob({
          extraction_job_id: 'job_dev_blocked',
          relational_version_id: 'rv3_cand_d',
          development_only: true,
          featuresDir,
          modelsDir,
          trainingJobsDir,
          normArtifactsDir,
          readinessOverride: { job: dummyJob, records: singleClassValRecords },
        });
      } catch (err) {
        blockedErr = err;
      }
      assert.ok(blockedErr, 'Single-class validation cohort must be blocked in development_only mode');
      assert.strictEqual(blockedErr.code, 'TRAINING_BLOCKED');

      // Case B: Balanced cohort (train/val/test have both H=0 and H=1 across 7 sentences so lag 0, +1, -1 all have >=5 pairs!)
      const devRecords: PersistedFeatureRecord[] = [];
      for (let i = 0; i < 24; i++) {
        const split: 'train' | 'validation' | 'test' =
          i < 12 ? 'train' : i < 18 ? 'validation' : 'test';
        const label: 0 | 1 = (i % 2) as 0 | 1;
        const { featRec } = makeRecordFromText({
          sample_id: `dev_${i}`,
          group_id: `grp_${i}`,
          split,
          label,
          text:
            label === 1
              ? 'First sentence makes bold assertion. Second sentence drifts far sideways cleanly. Third sentence inserts abrupt figures 42 and 99 rapidly! Fourth clause spirals unpredictably. Fifth unit pivots again? Sixth unit cites Zurich 88 unexpectedly! Seventh unit ends abruptly.'
              : 'Opening sentence anchors factual context steadily. Second sentence elaborates consistent evidence! Third sentence maintains balanced syntactic structure cleanly. Fourth unit connects logic clearly. Fifth sentence summarizes facts reliably. Sixth line cites Rome 2024 smoothly. Seventh concluding line aligns smoothly.',
          displacements:
            label === 1
              ? [0, 0.15 + (i % 3) * 0.05, 0.75 + (i % 4) * 0.04, 0.20, 0.82, 0.30, 0.88]
              : [0, 0.18 + (i % 3) * 0.02, 0.22 + (i % 2) * 0.03, 0.25, 0.21, 0.24, 0.27],
          structuralOverrides:
            label === 1
              ? [0.15, 0.80, 0.20, 0.85, 0.18, 0.78, 0.22]
              : [0.22, 0.28, 0.31, 0.35, 0.30, 0.34, 0.37],
        });
        devRecords.push(featRec);
      }

      // Compute diagnostics across rv1 vs rv5_train_ref
      const diagRv5 = computeFeatureDiagnostics({
        records: devRecords,
        job: dummyJob,
        eligibleOnly: true,
        versionId: 'rv5_train_ref',
      });
      assert.ok(diagRv5.baseline_comparison_rv1);
      assert.ok(diagRv5.training_reference_info);
      assert.strictEqual(diagRv5.training_reference_info!.fitted_on_split, 'train');

      resetTrainingStateForTests();
      const { training_job } = await startTrainingJob({
        extraction_job_id: 'job_dev_ok',
        model_ids: ['M4-ST', 'M6-ST'],
        relational_version_id: 'rv5_train_ref',
        development_only: true,
        force_retrain: true,
        featuresDir,
        modelsDir,
        trainingJobsDir,
        normArtifactsDir,
        readinessOverride: {
          job: { ...dummyJob, job_id: 'job_dev_ok' },
          records: devRecords,
        },
      });

      const finishedJob = await waitForTrainingJob(training_job.training_job_id, 15000);
      assert.strictEqual(finishedJob.status, 'COMPLETED');
      assert.strictEqual(finishedJob.llm_generation_calls, 0);
      assert.strictEqual(finishedJob.embedding_api_calls, 0);
      assert.ok(finishedJob.paired_m4_m6_verification?.verified);
      assert.strictEqual(finishedJob.paired_m4_m6_verification?.comparative_conclusions_allowed, true);

      const m4Art = loadTrainedModelArtifact(finishedJob.trained_model_ids[0], modelsDir)!;
      const m6Art = loadTrainedModelArtifact(finishedJob.trained_model_ids[1], modelsDir)!;
      assert.strictEqual(m4Art.relational_version_id, 'rv5_train_ref');
      assert.strictEqual(m6Art.relational_version_id, 'rv5_train_ref');
      assert.strictEqual(m4Art.development_only_test_locked, true);
      assert.strictEqual(m6Art.development_only_test_locked, true);
      assert.strictEqual(m4Art.test_evaluation_separated.evaluated, false);
      assert.strictEqual(m6Art.test_evaluation_separated.evaluated, false);
      assert.ok(m6Art.training_reference_norm_artifact_id);
      assert.ok(verifyPairedModelComparison(m4Art, m6Art).verified);

      // Held-out test evaluation MUST be blocked on development_only models
      assert.throws(
        () => evaluateModelOnTestPartition(m6Art.model_id, { modelsDir, recordsOverride: devRecords }),
        (err: any) =>
          err?.code === 'TEST_PARTITION_LOCKED_DEVELOPMENT_ONLY' &&
          /held-out test partition is locked/i.test(String(err?.message || ''))
      );

      console.log('✓ Test 8 passed: Development-only blocking, test lock, R-V5 training & paired verification passed');
    }

    console.log('\nALL PHASE 6.3B TESTS PASSED (8/8 suites).');
  } finally {
    for (const d of tempRoots) {
      fs.rmSync(d, { recursive: true, force: true });
    }
  }
}

runTests().catch((err) => {
  console.error('Phase 6.3B test suite failed:', err);
  process.exit(1);
});
