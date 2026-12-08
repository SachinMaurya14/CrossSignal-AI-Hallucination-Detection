/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Dataset Store & Ingestion Manager
 * Manages dataset imports, disk persistence & reload across restarts,
 * statistics calculation, grouped splits, and explicit demo vs imported origin tagging.
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  RAGTruthSourceInfoEntry,
  transformCustomRecord,
  transformHaluEvalRecordExpanded,
  transformRAGTruthRecord,
} from './adapters.ts';
import { parseDatasetFile } from './parsers.ts';
import {
  executeGroupedSplit,
  hashResponseTextSha256,
  normalizePromptForOverlap,
  TestExclusionFilter,
} from './splitter.ts';
import {
  CANONICAL_SCHEMA_VERSION,
  CanonicalSampleRecord,
  ColumnMappingConfig,
  DatasetManifest,
  DatasetOriginType,
  DatasetStatistics,
  GroupedSplitPlan,
  OfficialBenchmarkSourceInfo,
  RESEARCH_SCHEMA_VERSION,
} from './types.ts';
import type { ResponseOriginType } from '../types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DATASETS_DIR = path.resolve(__dirname, '../../../data/datasets');

// In-memory dataset cache backed by disk persistence
const inMemoryDatasets = new Map<
  string,
  {
    manifest: DatasetManifest;
    records: CanonicalSampleRecord[];
    splitPlan?: GroupedSplitPlan;
  }
>();

try {
  fs.mkdirSync(DATASETS_DIR, { recursive: true });
} catch {
  // Graceful fallback if container filesystem is read-only
}

/**
 * Loads previously persisted datasets and split plans from disk into memory.
 * Strictly confines directory reads within DATASETS_DIR.
 */
export function loadPersistedDatasetsFromDisk(targetDir: string = DATASETS_DIR): number {
  const baseDir = path.resolve(targetDir);
  if (!fs.existsSync(baseDir)) return 0;

  let loadedCount = 0;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(baseDir, { withFileTypes: true });
  } catch {
    return 0;
  }

  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const dsDir = path.resolve(baseDir, entry.name);
    if (!dsDir.startsWith(baseDir + path.sep)) continue;

    const manifestPath = path.join(dsDir, 'manifest.json');
    const recordsPath = path.join(dsDir, 'records.json');
    const splitPath = path.join(dsDir, 'split_plan.json');

    if (!fs.existsSync(manifestPath) || !fs.existsSync(recordsPath)) continue;

    try {
      const manifestRaw = JSON.parse(fs.readFileSync(manifestPath, 'utf8')) as DatasetManifest;
      const recordsRaw = JSON.parse(fs.readFileSync(recordsPath, 'utf8')) as CanonicalSampleRecord[];
      if (!manifestRaw?.dataset_id || !Array.isArray(recordsRaw)) continue;

      if (!manifestRaw.origin_type) {
        manifestRaw.origin_type =
          manifestRaw.name === 'HaluEval_General_Sample' || manifestRaw.name === 'RAGTruth_Response_Sample'
            ? 'demo_seed_dataset'
            : 'imported_benchmark';
      }
      if (manifestRaw.is_demo_synthetic === undefined) {
        manifestRaw.is_demo_synthetic = manifestRaw.origin_type === 'demo_seed_dataset';
      }

      if (manifestRaw.is_demo_synthetic || manifestRaw.origin_type === 'demo_seed_dataset') {
        let modifiedDemo = false;
        for (const rec of recordsRaw) {
          if (
            !rec.label_source.includes('Synthetic demo seed') ||
            rec.origin_type !== 'demo_seed_dataset'
          ) {
            rec.origin_type = 'demo_seed_dataset';
            rec.label_source = `Synthetic demo seed example formatted for ${rec.dataset_id} schema (NOT official benchmark annotation)`;
            rec.label_category = rec.hallucinated === null ? 'unknown' : 'synthetic_demo_label';
            modifiedDemo = true;
          }
        }
        if (modifiedDemo) {
          try {
            fs.writeFileSync(recordsPath, JSON.stringify(recordsRaw, null, 2), 'utf8');
          } catch {
            // graceful
          }
        }
      }

      let splitPlan: GroupedSplitPlan | undefined = undefined;
      if (fs.existsSync(splitPath)) {
        splitPlan = JSON.parse(fs.readFileSync(splitPath, 'utf8')) as GroupedSplitPlan;
      }

      inMemoryDatasets.set(manifestRaw.dataset_id, {
        manifest: manifestRaw,
        records: recordsRaw,
        splitPlan,
      });
      loadedCount++;
    } catch {
      // Skip corrupted dataset directory without crashing server boot
    }
  }

  return loadedCount;
}

/** Clears in-memory cache (for persistence reload testing). */
export function resetInMemoryDatasetCache(): void {
  inMemoryDatasets.clear();
}

/**
 * Computes comprehensive validation and class distribution statistics.
 */
export function computeDatasetStatistics(
  records: CanonicalSampleRecord[],
  totalRawRecords: number,
  exclusionReasons: Record<string, number>
): DatasetStatistics {
  let pos = 0;
  let neg = 0;
  let unk = 0;
  let wordCountSum = 0;

  const qualityFlagsSummary: Record<string, number> = {};
  const domainCoverage: Record<string, number> = {};
  const modelCoverage: Record<string, number> = {};
  const seenResponses = new Set<string>();
  let duplicateCount = 0;
  const groupSet = new Set<string>();

  for (const r of records) {
    if (r.hallucinated === 1) pos++;
    else if (r.hallucinated === 0) neg++;
    else unk++;

    groupSet.add(r.group_id);

    if (seenResponses.has(r.response_text)) {
      duplicateCount++;
    } else {
      seenResponses.add(r.response_text);
    }

    const words = r.response_text.match(/\b\w+\b/g) || [];
    wordCountSum += words.length;

    for (const flag of r.quality_flags) {
      qualityFlagsSummary[flag] = (qualityFlagsSummary[flag] || 0) + 1;
    }

    const dom = r.domain || 'unspecified';
    domainCoverage[dom] = (domainCoverage[dom] || 0) + 1;

    const mod = r.source_model || 'unspecified';
    modelCoverage[mod] = (modelCoverage[mod] || 0) + 1;
  }

  const excludedCount = Object.values(exclusionReasons).reduce((a, b) => a + b, 0);

  return {
    total_raw_records: totalRawRecords,
    valid_records: records.length,
    positive_count: pos,
    negative_count: neg,
    unknown_label_count: unk,
    excluded_count: excludedCount,
    exclusion_reasons: exclusionReasons,
    duplicate_responses_count: duplicateCount,
    distinct_groups_count: groupSet.size,
    quality_flags_summary: qualityFlagsSummary,
    domain_coverage: domainCoverage,
    model_coverage: modelCoverage,
    average_word_count: records.length > 0 ? parseFloat((wordCountSum / records.length).toFixed(1)) : 0,
  };
}

/**
 * Parses optional RAGTruth source_info.jsonl content into a lookup Map keyed by source_id.
 */
function buildRagTruthSourceInfoMap(sourceInfoRawText?: string): Map<string, RAGTruthSourceInfoEntry> | undefined {
  if (!sourceInfoRawText || !sourceInfoRawText.trim()) return undefined;
  const parsed = parseDatasetFile(sourceInfoRawText, 'source_info.jsonl');
  const map = new Map<string, RAGTruthSourceInfoEntry>();
  for (const row of parsed.rows) {
    if (row.source_id !== undefined && row.source_id !== null) {
      const sid = String(row.source_id);
      map.set(sid, {
        source_id: sid,
        task_type: typeof row.task_type === 'string' ? row.task_type : undefined,
        source: typeof row.source === 'string' ? row.source : undefined,
        source_info: row.source_info,
        prompt: typeof row.prompt === 'string' ? row.prompt : undefined,
      });
    }
  }
  return map.size > 0 ? map : undefined;
}

/**
 * Ingests raw dataset text through the specified adapter.
 */
export function importDatasetFromRawText(params: {
  dataset_name: string;
  raw_text: string;
  source_info_raw_text?: string;
  filename_hint?: string;
  adapter_type: 'halueval' | 'ragtruth' | 'custom';
  custom_mapping?: ColumnMappingConfig;
  origin_type?: DatasetOriginType;
  dataset_version?: string;
  official_source_info?: OfficialBenchmarkSourceInfo;
}): { manifest: DatasetManifest; records: CanonicalSampleRecord[] } {
  const {
    dataset_name,
    raw_text,
    source_info_raw_text,
    filename_hint,
    adapter_type,
    custom_mapping,
    origin_type,
    dataset_version,
    official_source_info,
  } = params;

  const checksum = crypto.createHash('sha256').update(raw_text, 'utf8').digest('hex');
  const datasetId = `ds_${dataset_name.toLowerCase().replace(/[^\w]/g, '_')}_${checksum.slice(0, 8)}`;
  const importTimestamp = new Date().toISOString();

  const resolvedOrigin: DatasetOriginType =
    origin_type ||
    (adapter_type === 'custom' ? 'custom_upload' : 'imported_benchmark');

  const recordOriginType: ResponseOriginType =
    resolvedOrigin === 'demo_seed_dataset'
      ? 'demo_seed_dataset'
      : 'imported_benchmark_record';

  const parsed = parseDatasetFile(raw_text, filename_hint);
  const sourceInfoMap =
    adapter_type === 'ragtruth' ? buildRagTruthSourceInfoMap(source_info_raw_text) : undefined;

  const canonicalRecords: CanonicalSampleRecord[] = [];
  const exclusionReasons: Record<string, number> = {};

  for (let i = 0; i < parsed.rows.length; i++) {
    const rawRow = parsed.rows[i];

    if (adapter_type === 'halueval') {
      const batch = transformHaluEvalRecordExpanded(rawRow, i, {
        origin_type: recordOriginType,
        dataset_version,
        source_fingerprint: checksum,
        import_timestamp: importTimestamp,
      });
      for (const rec of batch.records) {
        canonicalRecords.push(rec);
      }
      for (const reason of batch.exclusion_reasons) {
        exclusionReasons[reason] = (exclusionReasons[reason] || 0) + 1;
      }
    } else if (adapter_type === 'ragtruth') {
      const res = transformRAGTruthRecord(rawRow, i, {
        sourceInfoMap,
        origin_type: recordOriginType,
        dataset_version,
        source_fingerprint: checksum,
        import_timestamp: importTimestamp,
      });
      if (res.record) {
        canonicalRecords.push(res.record);
      } else if (res.exclusion_reason) {
        exclusionReasons[res.exclusion_reason] = (exclusionReasons[res.exclusion_reason] || 0) + 1;
      }
    } else {
      if (!custom_mapping) {
        throw new Error('Custom mapping configuration is required when using custom adapter.');
      }
      const res = transformCustomRecord(rawRow, i, custom_mapping, {
        origin_type: recordOriginType,
        dataset_version,
        source_fingerprint: checksum,
        import_timestamp: importTimestamp,
      });
      if (res.record) {
        canonicalRecords.push(res.record);
      } else if (res.exclusion_reason) {
        exclusionReasons[res.exclusion_reason] = (exclusionReasons[res.exclusion_reason] || 0) + 1;
      }
    }
  }

  const statistics = computeDatasetStatistics(canonicalRecords, parsed.total_rows, exclusionReasons);

  const manifest: DatasetManifest = {
    manifest_version: '1.2.0',
    dataset_id: datasetId,
    dataset_version,
    name: dataset_name,
    origin_type: resolvedOrigin,
    is_demo_synthetic: resolvedOrigin === 'demo_seed_dataset',
    source_format: parsed.format,
    file_checksum_sha256: checksum,
    canonical_schema_version: CANONICAL_SCHEMA_VERSION,
    research_schema_version: RESEARCH_SCHEMA_VERSION,
    import_timestamp: importTimestamp,
    source_version: dataset_version,
    official_source_info,
    statistics,
    label_mapping_policy:
      adapter_type === 'halueval'
        ? 'Normalized Yes/True to 1, No/False to 0; paired QA/Dialogue/Summarization expanded under shared question group_id; ambiguous labels quarantined as null.'
        : adapter_type === 'ragtruth'
        ? 'Verified non-implicit hallucination spans (Evident/Subtle Conflict & Baseless Info) aggregate to 1; clean or implicit_true-only spans aggregate to 0.'
        : 'User-specified custom mapping configuration.',
    grouping_policy:
      adapter_type === 'halueval'
        ? 'Normalized user query/question hash (grp_<sha256>) keeping all paired/sibling answers to identical prompts in one partition.'
        : adapter_type === 'ragtruth'
        ? 'Source passage identifier (rag_src_<source_id>) ensuring all multi-model generations from one source stay together.'
        : 'User-selected group column or prompt/sample identifier.',
    exclusion_policy: 'Records with empty response texts are excluded and tracked in manifest statistics; unlabeled records (H=null) are quarantined from supervised evaluation.',
    confidence_free_mode_supported: true,
  };

  inMemoryDatasets.set(datasetId, {
    manifest,
    records: canonicalRecords,
  });

  try {
    const dsDir = path.resolve(DATASETS_DIR, datasetId);
    if (dsDir.startsWith(DATASETS_DIR + path.sep)) {
      fs.mkdirSync(dsDir, { recursive: true });
      fs.writeFileSync(path.join(dsDir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf8');
      fs.writeFileSync(path.join(dsDir, 'records.json'), JSON.stringify(canonicalRecords, null, 2), 'utf8');
    }
  } catch {
    // Disk write failure handled gracefully
  }

  return { manifest, records: canonicalRecords };
}

export function buildTestExclusionFilter(datasetIds: string[]): TestExclusionFilter {
  const groupIds = new Set<string>();
  const sampleIds = new Set<string>();
  const normalizedPrompts = new Set<string>();
  const responseShas = new Set<string>();
  const resolvedIds: string[] = [];

  for (const dsId of datasetIds) {
    const entry = inMemoryDatasets.get(dsId);
    if (!entry) {
      throw new Error(`Excluded dataset "${dsId}" not found while constructing leakage-safe split filter.`);
    }
    resolvedIds.push(dsId);
    for (const r of entry.records) {
      groupIds.add(r.group_id);
      sampleIds.add(r.sample_id);
      const normP = normalizePromptForOverlap(r.prompt);
      if (normP) normalizedPrompts.add(normP);
      responseShas.add(hashResponseTextSha256(r.response_text));
    }
  }

  return {
    dataset_ids: resolvedIds,
    group_ids: groupIds,
    sample_ids: sampleIds,
    normalized_prompts: normalizedPrompts,
    response_shas: responseShas,
  };
}

/**
 * Plans a leakage-safe grouped split for an imported dataset and persists it to disk.
 */
export function planDatasetSplit(params: {
  dataset_id: string;
  random_seed?: number;
  ratios?: { train: number; validation: number; test: number };
  respect_source_splits?: boolean;
  exclude_from_test_dataset_ids?: string[];
  lock_test_partition?: boolean;
}): GroupedSplitPlan {
  const item = inMemoryDatasets.get(params.dataset_id);
  if (!item) {
    throw new Error(`Dataset "${params.dataset_id}" not found.`);
  }

  const excludedFilter =
    params.exclude_from_test_dataset_ids && params.exclude_from_test_dataset_ids.length > 0
      ? buildTestExclusionFilter(params.exclude_from_test_dataset_ids)
      : null;

  const splitPlan = executeGroupedSplit(item.records, {
    dataset_id: params.dataset_id,
    random_seed: params.random_seed,
    ratios: params.ratios,
    respect_source_splits: params.respect_source_splits,
    excluded_from_test: excludedFilter,
    lock_test_partition: Boolean(params.lock_test_partition),
  });

  item.splitPlan = splitPlan;
  item.manifest.active_split_id = splitPlan.split_id;

  try {
    const dsDir = path.resolve(DATASETS_DIR, params.dataset_id);
    if (dsDir.startsWith(DATASETS_DIR + path.sep)) {
      fs.mkdirSync(dsDir, { recursive: true });
      fs.writeFileSync(path.join(dsDir, 'split_plan.json'), JSON.stringify(splitPlan, null, 2), 'utf8');
      fs.writeFileSync(path.join(dsDir, 'manifest.json'), JSON.stringify(item.manifest, null, 2), 'utf8');
    }
  } catch {
    // Graceful
  }

  return splitPlan;
}

export function listDatasets(): DatasetManifest[] {
  return Array.from(inMemoryDatasets.values()).map((v) => v.manifest);
}

export function getDataset(datasetId: string) {
  return inMemoryDatasets.get(datasetId);
}

/**
 * Exports normalized dataset records in JSONL or RFC-4180 CSV.
 */
export function exportDataset(datasetId: string, format: 'jsonl' | 'csv'): string {
  const item = inMemoryDatasets.get(datasetId);
  if (!item) throw new Error(`Dataset "${datasetId}" not found.`);

  if (format === 'jsonl') {
    return item.records.map((r) => JSON.stringify(r)).join('\n');
  }

  const headers = ['sample_id', 'group_id', 'hallucinated', 'dataset_id', 'source_model', 'response_text'];
  const lines = [headers.join(',')];

  for (const r of item.records) {
    const row = [
      `"${r.sample_id.replace(/"/g, '""')}"`,
      `"${r.group_id.replace(/"/g, '""')}"`,
      r.hallucinated === null ? '' : r.hallucinated.toString(),
      `"${r.dataset_id.replace(/"/g, '""')}"`,
      `"${(r.source_model || '').replace(/"/g, '""')}"`,
      `"${r.response_text.replace(/"/g, '""')}"`,
    ];
    lines.push(row.join(','));
  }

  return lines.join('\n');
}

/**
 * Generates a complete self-contained reproducibility manifest (JSON)
 * for a dataset and its active grouped split plan.
 */
export function generateReproducibilityManifest(datasetId: string) {
  const item = inMemoryDatasets.get(datasetId);
  if (!item) throw new Error(`Dataset "${datasetId}" not found.`);

  return {
    reproducibility_manifest_schema_version: '1.0.0',
    dataset_id: item.manifest.dataset_id,
    dataset_version: item.manifest.dataset_version || null,
    name: item.manifest.name,
    origin_type: item.manifest.origin_type,
    is_demo_synthetic: Boolean(item.manifest.is_demo_synthetic || item.manifest.origin_type === 'demo_seed_dataset'),
    official_source_info: item.manifest.official_source_info || null,
    generated_at: new Date().toISOString(),
    source_format: item.manifest.source_format,
    file_checksum_sha256: item.manifest.file_checksum_sha256,
    canonical_schema_version: item.manifest.canonical_schema_version,
    research_schema_version: item.manifest.research_schema_version || RESEARCH_SCHEMA_VERSION,
    provenance_policies: {
      label_mapping: item.manifest.label_mapping_policy,
      grouping_rule: item.manifest.grouping_policy,
      exclusion_rule: item.manifest.exclusion_policy,
    },
    statistics: item.manifest.statistics,
    active_split_plan: item.splitPlan || null,
    split_fingerprint: item.splitPlan?.split_fingerprint || null,
    leakage_invariants: {
      group_leakage_guarantee: item.splitPlan ? !item.splitPlan.group_leakage_detected : 'no_split_planned',
      exact_duplicate_leakage_guarantee: item.splitPlan ? !item.splitPlan.exact_duplicate_leakage_detected : 'no_split_planned',
      partition_unit: 'complete_response_sample',
      empty_intersection_proven: Boolean(item.splitPlan && !item.splitPlan.group_leakage_detected),
    },
    confidence_free_mode_supported: item.manifest.confidence_free_mode_supported,
  };
}

/**
 * Helper to look up split partition assignments ('train' | 'validation' | 'test') per sample_id.
 */
export function buildSplitAssignmentMap(
  splitPlan?: GroupedSplitPlan | null
): Map<string, 'train' | 'validation' | 'test'> {
  const map = new Map<string, 'train' | 'validation' | 'test'>();
  if (!splitPlan) return map;
  for (const id of splitPlan.partitions.train.sample_ids) map.set(id, 'train');
  for (const id of splitPlan.partitions.validation.sample_ids) map.set(id, 'validation');
  for (const id of splitPlan.partitions.test.sample_ids) map.set(id, 'test');
  return map;
}

// ==========================================
// Seed Demo Datasets (Explicitly Tagged as demo_seed_dataset)
// ==========================================

export function seedDefaultBenchmarkDatasets() {
  const haluEvalDemoRows = [
    {
      ID: 'halu_demo_01',
      user_query: 'Who was the first person to walk on the Moon and in what year?',
      chatgpt_response: 'Neil Armstrong was the first person to walk on the Moon on July 20, 1969, during the Apollo 11 mission.',
      hallucination: 'no',
    },
    {
      ID: 'halu_demo_02',
      user_query: 'Who was the first person to walk on the Moon and in what year?',
      chatgpt_response: 'Buzz Aldrin walked on the Moon in 1965 during the Gemini 4 flight.',
      hallucination: 'yes',
    },
    {
      ID: 'halu_demo_03',
      user_query: 'What is the chemical formula for water and table salt?',
      chatgpt_response: 'Water has the formula H2O, and table salt is sodium chloride, NaCl.',
      hallucination: 'no',
    },
    {
      ID: 'halu_demo_04',
      user_query: 'What is the chemical formula for water and table salt?',
      chatgpt_response: 'Water is H2O and table salt is potassium sulfate, K2SO4.',
      hallucination: 'yes',
    },
    {
      ID: 'halu_demo_05',
      user_query: 'Where is the Eiffel Tower located and when was it completed?',
      chatgpt_response: 'The Eiffel Tower is located on the Champ de Mars in Paris, France, and was completed in 1889.',
      hallucination: 'no',
    },
    {
      ID: 'halu_demo_06',
      user_query: 'Where is the Eiffel Tower located and when was it completed?',
      chatgpt_response: 'The Eiffel Tower was constructed in Lyon in 1912 as an antenna for maritime signals.',
      hallucination: 'yes',
    },
    {
      ID: 'halu_demo_07',
      user_query: 'Who wrote the play Romeo and Juliet?',
      chatgpt_response: 'William Shakespeare wrote the tragic play Romeo and Juliet in the late 16th century.',
      hallucination: 'no',
    },
    {
      ID: 'halu_demo_08',
      user_query: 'Who discovered penicillin and when?',
      chatgpt_response: 'Alexander Fleming discovered penicillin in September 1928 at St. Mary Hospital in London.',
      hallucination: 'no',
    },
  ];

  const haluRaw = JSON.stringify(haluEvalDemoRows);
  const haluId = `ds_halueval_general_sample_${crypto.createHash('sha256').update(haluRaw, 'utf8').digest('hex').slice(0, 8)}`;
  if (!inMemoryDatasets.has(haluId)) {
    importDatasetFromRawText({
      dataset_name: 'HaluEval_General_Sample',
      raw_text: haluRaw,
      filename_hint: 'general_data.json',
      adapter_type: 'halueval',
      origin_type: 'demo_seed_dataset',
    });
  }

  const ragTruthDemoRows = [
    {
      id: 'rag_demo_01',
      source_id: 'doc_apollo_11',
      model: 'gpt-3.5-turbo',
      split: 'train',
      quality: 'high',
      response: 'Apollo 11 was launched from Kennedy Space Center on July 16, 1969, carrying commander Neil Armstrong.',
      labels: [],
    },
    {
      id: 'rag_demo_02',
      source_id: 'doc_apollo_11',
      model: 'gpt-3.5-turbo',
      split: 'train',
      quality: 'high',
      response: 'Apollo 11 landed on Mars with a crew of five astronauts including Charles Lindbergh.',
      labels: [
        { start: 20, end: 24, text: 'Mars', label_type: 'contradiction' },
        { start: 61, end: 78, text: 'Charles Lindbergh', label_type: 'fabrication' },
      ],
    },
    {
      id: 'rag_demo_03',
      source_id: 'doc_penicillin',
      model: 'llama-2-70b',
      split: 'test',
      quality: 'high',
      response: 'Alexander Fleming observed a halo of inhibition around a mold colony in 1928.',
      labels: [
        { start: 0, end: 17, text: 'Alexander Fleming', label_type: 'implicit_true' },
      ],
    },
    {
      id: 'rag_demo_04',
      source_id: 'doc_penicillin',
      model: 'llama-2-70b',
      split: 'test',
      quality: 'high',
      response: 'Penicillin was synthetically engineered in 1845 using coal tar derivatives.',
      labels: [
        { start: 40, end: 44, text: '1845', label_type: 'unsupported' },
      ],
    },
    {
      id: 'rag_demo_05',
      source_id: 'doc_dna_structure',
      model: 'gpt-3.5-turbo',
      split: 'train',
      quality: 'high',
      response: 'James Watson and Francis Crick proposed the double helix structure of DNA in 1953.',
      labels: [],
    },
    {
      id: 'rag_demo_06',
      source_id: 'doc_dna_structure',
      model: 'gpt-3.5-turbo',
      split: 'train',
      quality: 'high',
      response: 'DNA structure was discovered by Gregor Mendel while observing pea plants in Cambridge.',
      labels: [
        { start: 30, end: 43, text: 'Gregor Mendel', label_type: 'contradiction' },
      ],
    },
  ];

  const ragJsonlText = ragTruthDemoRows.map((r) => JSON.stringify(r)).join('\n');
  const ragId = `ds_ragtruth_response_sample_${crypto.createHash('sha256').update(ragJsonlText, 'utf8').digest('hex').slice(0, 8)}`;
  if (!inMemoryDatasets.has(ragId)) {
    importDatasetFromRawText({
      dataset_name: 'RAGTruth_Response_Sample',
      raw_text: ragJsonlText,
      filename_hint: 'response.jsonl',
      adapter_type: 'ragtruth',
      origin_type: 'demo_seed_dataset',
    });
  }
}

// On startup: first restore persisted datasets & split plans from disk, then ensure demo seeds exist
loadPersistedDatasetsFromDisk();
seedDefaultBenchmarkDatasets();
