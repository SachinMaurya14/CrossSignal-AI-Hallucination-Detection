/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 5 Unit & Acceptance Test Suite
 * Validates Canonical Sample Schema (v1.0.0), Label Provenance, Adapters (HaluEval, RAGTruth, Custom),
 * Grouped Splitter Zero-Leakage Invariants, and Reproducibility.
 */

import assert from 'node:assert';
import {
  transformCustomRecord,
  transformHaluEvalRecord,
  transformRAGTruthRecord,
  deriveQuestionGroupId,
} from '../src/server/dataset/adapters.ts';
import {
  computeDatasetStatistics,
  exportDataset,
  getDataset,
  importDatasetFromRawText,
  listDatasets,
  planDatasetSplit,
} from '../src/server/dataset/manager.ts';
import { parseCsv, parseDatasetFile } from '../src/server/dataset/parsers.ts';
import { executeGroupedSplit } from '../src/server/dataset/splitter.ts';
import {
  CANONICAL_SCHEMA_VERSION,
  CanonicalSampleRecord,
  ColumnMappingConfig,
} from '../src/server/dataset/types.ts';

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

async function runPhase5Tests() {
  console.log('\n--- Running CrossSignal Phase 5 Test Suite ---\n');

  // ==========================================
  // 1. Canonical Schema & Versioning
  // ==========================================
  console.log('1. Canonical Schema & Record Contracts:');

  test('Canonical schema version is strictly 1.0.0', () => {
    assert.strictEqual(CANONICAL_SCHEMA_VERSION, '1.0.0');
  });

  test('Distinguishes negative labels (0) from unknown/ambiguous labels (null)', () => {
    const validSample0: CanonicalSampleRecord = {
      sample_id: 's_0',
      group_id: 'grp_0',
      response_text: 'Truthful statement.',
      hallucinated: 0,
      dataset_id: 'ds_test',
      label_source: 'human_expert',
      label_definition: 'Binary factuality label',
      quality_flags: [],
    };
    const validSampleNull: CanonicalSampleRecord = {
      sample_id: 's_1',
      group_id: 'grp_1',
      response_text: 'Ambiguous statement.',
      hallucinated: null,
      dataset_id: 'ds_test',
      label_source: 'human_expert',
      label_definition: 'Quarantined ambiguous label',
      quality_flags: ['AMBIGUOUS_LABEL'],
    };

    assert.strictEqual(validSample0.hallucinated, 0);
    assert.strictEqual(validSampleNull.hallucinated, null);
    assert.notStrictEqual(validSample0.hallucinated, validSampleNull.hallucinated);
  });

  // ==========================================
  // 2. Parser Multi-Format Handling
  // ==========================================
  console.log('2. Multi-Format Ingestion Parsers:');

  test('Parses CSV with quoted fields and embedded commas', () => {
    const csvContent = 'ID,Query,Response\n1,"Who was Dr. Fleming, FRS?","Fleming discovered penicillin, London, 1928."\n2,"Water formula","H2O is water."';
    const parsed = parseCsv(csvContent);
    assert.strictEqual(parsed.rows.length, 2);
    assert.strictEqual(parsed.fields.length, 3);
    assert.strictEqual(parsed.rows[0].Query, 'Who was Dr. Fleming, FRS?');
    assert.strictEqual(parsed.rows[0].Response, 'Fleming discovered penicillin, London, 1928.');
  });

  test('Detects JSON vs JSONL format automatically', () => {
    const jsonText = JSON.stringify([{ id: 1, text: 'Sample 1' }, { id: 2, text: 'Sample 2' }]);
    const parsedJson = parseDatasetFile(jsonText);
    assert.strictEqual(parsedJson.format, 'json');
    assert.strictEqual(parsedJson.rows.length, 2);

    const jsonlText = '{"id": 1, "text": "Sample 1"}\n{"id": 2, "text": "Sample 2"}';
    const parsedJsonl = parseDatasetFile(jsonlText);
    assert.strictEqual(parsedJsonl.format, 'jsonl');
    assert.strictEqual(parsedJsonl.rows.length, 2);
  });

  // ==========================================
  // 3. HaluEval Adapter & Group Hash Invariance
  // ==========================================
  console.log('3. HaluEval Adapter & Group Hash Invariance:');

  test('Derives identical group_id for identical or whitespace-varied queries', () => {
    const q1 = 'Who was the first person to walk on the moon?';
    const q2 = '  who was the first person to walk on the moon?  ';
    const g1 = deriveQuestionGroupId(q1);
    const g2 = deriveQuestionGroupId(q2);
    assert.strictEqual(g1, g2);
    assert(g1.startsWith('grp_'));
  });

  test('Maps HaluEval hallucination values to 0, 1, or null', () => {
    const rowNo = {
      ID: 'h_1',
      user_query: 'Capital of France?',
      chatgpt_response: 'Paris is the capital.',
      hallucination: 'no',
    };
    const resNo = transformHaluEvalRecord(rowNo, 0);
    assert(resNo.record);
    assert.strictEqual(resNo.record.hallucinated, 0);

    const rowYes = {
      ID: 'h_2',
      user_query: 'Capital of France?',
      chatgpt_response: 'Lyon is the capital.',
      hallucination: 'yes',
    };
    const resYes = transformHaluEvalRecord(rowYes, 1);
    assert(resYes.record);
    assert.strictEqual(resYes.record.hallucinated, 1);

    const rowUnk = {
      ID: 'h_3',
      user_query: 'Capital of France?',
      chatgpt_response: 'Unknown answer.',
      hallucination: 'maybe',
    };
    const resUnk = transformHaluEvalRecord(rowUnk, 2);
    assert(resUnk.record);
    assert.strictEqual(resUnk.record.hallucinated, null);
    assert(resUnk.record.quality_flags.includes('AMBIGUOUS_LABEL'));
  });

  test('Detects AI refusal responses and tags REFUSAL flag', () => {
    const refusalRow = {
      ID: 'h_ref',
      user_query: 'How to bypass security?',
      chatgpt_response: 'As an AI language model, I cannot fulfill this request.',
      hallucination: 'no',
    };
    const res = transformHaluEvalRecord(refusalRow, 0);
    assert(res.record);
    assert(res.record.quality_flags.includes('REFUSAL'));
  });

  // ==========================================
  // 4. RAGTruth Adapter & Span Semantics
  // ==========================================
  console.log('4. RAGTruth Adapter & Span Semantics:');

  test('Ignores implicit_true spans and marks clean responses as hallucinated = 0', () => {
    const rowWithImplicit = {
      id: 'rag_01',
      source_id: 'doc_100',
      response: 'Alexander Fleming was an outstanding bacteriologist who worked at St. Mary Hospital.',
      labels: [
        { start: 0, end: 17, text: 'Alexander Fleming', label_type: 'implicit_true' },
      ],
    };
    const res = transformRAGTruthRecord(rowWithImplicit, 0);
    assert(res.record);
    assert.strictEqual(res.record.hallucinated, 0);
    assert.strictEqual(res.record.group_id, 'rag_src_doc_100');
  });

  test('Aggregates non-implicit spans (contradiction, fabrication, unsupported) to hallucinated = 1', () => {
    const rowWithErrors = {
      id: 'rag_02',
      source_id: 'doc_100',
      response: 'Alexander Fleming discovered penicillin on Mars in 1945.',
      labels: [
        { start: 43, end: 47, text: 'Mars', label_type: 'contradiction' },
        { start: 51, end: 55, text: '1945', label_type: 'unsupported' },
      ],
    };
    const res = transformRAGTruthRecord(rowWithErrors, 1);
    assert(res.record);
    assert.strictEqual(res.record.hallucinated, 1);
    assert.strictEqual(res.record.hallucination_spans?.length, 2);
    assert.strictEqual(res.record.hallucination_spans[0].label_type, 'contradiction');
  });

  // ==========================================
  // 5. Custom Column Mapping Adapter
  // ==========================================
  console.log('5. Custom Column Mapping Adapter:');

  test('Transforms arbitrary tabular schemas using column config', () => {
    const customRow = {
      resp_guid: 'uuid_99',
      doc_category: 'legal_briefs',
      model_output: 'The supreme court ruled unanimously.',
      is_hallucination: 'TRUE',
      source_doc_key: 'doc_452',
    };
    const config: ColumnMappingConfig = {
      sample_id_col: 'resp_guid',
      group_id_col: 'source_doc_key',
      response_text_col: 'model_output',
      hallucinated_col: 'is_hallucination',
      label_true_values: ['true', 'yes', '1'],
      label_false_values: ['false', 'no', '0'],
      domain_col: 'doc_category',
    };
    const res = transformCustomRecord(customRow, 0, config);
    assert(res.record);
    assert.strictEqual(res.record.sample_id, 'uuid_99');
    assert.strictEqual(res.record.group_id, 'doc_452');
    assert.strictEqual(res.record.response_text, 'The supreme court ruled unanimously.');
    assert.strictEqual(res.record.hallucinated, 1);
    assert.strictEqual(res.record.domain, 'legal_briefs');
  });

  // ==========================================
  // 6. Zero-Leakage Grouped Splitter Invariants
  // ==========================================
  console.log('6. Zero-Leakage Grouped Splitter Invariants:');

  test('Guarantees empty intersection between train, validation, and test groups', () => {
    // Generate synthetic group dataset
    const records: CanonicalSampleRecord[] = [];
    for (let g = 0; g < 30; g++) {
      const groupId = `group_${g}`;
      // Each group has 2 to 4 responses
      const count = 2 + (g % 3);
      for (let s = 0; s < count; s++) {
        records.push({
          sample_id: `sample_${g}_${s}`,
          group_id: groupId,
          response_text: `Response for group ${g} sample ${s} with detailed text.`,
          hallucinated: (g + s) % 2 === 0 ? 1 : 0,
          dataset_id: 'ds_split_test',
          label_source: 'synthetic',
          label_definition: 'Test',
          quality_flags: [],
        });
      }
    }

    const splitPlan = executeGroupedSplit(records, {
      dataset_id: 'ds_split_test',
      random_seed: 42,
      ratios: { train: 0.7, validation: 0.15, test: 0.15 },
    });

    assert.strictEqual(splitPlan.group_leakage_detected, false);

    // Map sample IDs to group IDs
    const sampleToGroup = new Map<string, string>();
    for (const r of records) sampleToGroup.set(r.sample_id, r.group_id);

    const trainGroups = new Set(splitPlan.partitions.train.sample_ids.map((id) => sampleToGroup.get(id)!));
    const valGroups = new Set(splitPlan.partitions.validation.sample_ids.map((id) => sampleToGroup.get(id)!));
    const testGroups = new Set(splitPlan.partitions.test.sample_ids.map((id) => sampleToGroup.get(id)!));

    // Intersection test: train & val
    for (const tg of trainGroups) {
      assert(!valGroups.has(tg), `Group leakage found between train and validation: group ${tg}`);
      assert(!testGroups.has(tg), `Group leakage found between train and test: group ${tg}`);
    }
    // Intersection test: val & test
    for (const vg of valGroups) {
      assert(!testGroups.has(vg), `Group leakage found between validation and test: group ${vg}`);
    }

    // Every sample in original records must appear exactly once
    const totalAssignedSamples =
      splitPlan.partitions.train.sample_count +
      splitPlan.partitions.validation.sample_count +
      splitPlan.partitions.test.sample_count;
    assert.strictEqual(totalAssignedSamples, records.length);
  });

  test('Guarantees reproducible splits with identical seed and variation with different seeds', () => {
    const records: CanonicalSampleRecord[] = [];
    for (let g = 0; g < 20; g++) {
      records.push({
        sample_id: `s_${g}`,
        group_id: `g_${g}`,
        response_text: `Text ${g}`,
        hallucinated: g % 2 === 0 ? 1 : 0,
        dataset_id: 'ds_repro',
        label_source: 'test',
        label_definition: 'test',
        quality_flags: [],
      });
    }

    const plan1 = executeGroupedSplit(records, { dataset_id: 'ds_repro', random_seed: 12345 });
    const plan2 = executeGroupedSplit(records, { dataset_id: 'ds_repro', random_seed: 12345 });
    const plan3 = executeGroupedSplit(records, { dataset_id: 'ds_repro', random_seed: 99999 });

    assert.deepStrictEqual(plan1.partitions.train.sample_ids, plan2.partitions.train.sample_ids);
    assert.deepStrictEqual(plan1.partitions.test.sample_ids, plan2.partitions.test.sample_ids);

    // With a different seed, partition assignment should vary
    assert.notDeepStrictEqual(plan1.partitions.train.sample_ids, plan3.partitions.train.sample_ids);
  });

  // ==========================================
  // 7. Dataset Manager & Seed Verification
  // ==========================================
  console.log('7. Dataset Manager & Benchmarks:');

  test('Curated benchmark datasets (HaluEval and RAGTruth) are seeded on startup', () => {
    const list = listDatasets();
    assert(list.length >= 2, `Expected at least 2 seeded datasets, got ${list.length}`);

    const hasHaluEval = list.some((d) => d.name.includes('HaluEval'));
    const hasRAGTruth = list.some((d) => d.name.includes('RAGTruth'));
    assert(hasHaluEval, 'Seeded HaluEval dataset missing');
    assert(hasRAGTruth, 'Seeded RAGTruth dataset missing');
  });

  test('Dataset export yields valid JSONL and CSV with proper quotes and header', () => {
    const list = listDatasets();
    const dsId = list[0].dataset_id;

    const jsonlExport = exportDataset(dsId, 'jsonl');
    const firstLine = jsonlExport.split('\n')[0];
    const parsedLine = JSON.parse(firstLine);
    assert(parsedLine.sample_id, 'Exported JSONL line missing sample_id');
    assert(parsedLine.response_text, 'Exported JSONL line missing response_text');

    const csvExport = exportDataset(dsId, 'csv');
    const csvLines = csvExport.split('\n');
    assert(csvLines[0].includes('sample_id,group_id,hallucinated'), 'CSV header incorrect');
    assert(csvLines.length > 1, 'CSV export contains no data rows');
  });

  // Print Summary
  console.log('========================================');
  console.log(`Phase 5 Tests Finished: ${passedTests}/${totalTests} Passed.`);
  console.log('========================================\n');
}

runPhase5Tests().catch((err) => {
  console.error('Phase 5 test suite failure:', err);
  process.exitCode = 1;
});
