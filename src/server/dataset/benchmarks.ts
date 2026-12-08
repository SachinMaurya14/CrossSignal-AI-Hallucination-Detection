/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Official Research Benchmark Registry & SSRF-Safe Subset Fetcher
 * Provides transparent catalog metadata, exact upstream repository URLs,
 * and strict allowlisted HTTPS streaming of bounded pilot & research subsets from:
 * - RAGTruth (ParticleMedia/RAGTruth)
 * - HaluEval (RUCAIBox/HaluEval)
 */

import { RAGTruthSourceInfoEntry } from './adapters.ts';
import { buildTestExclusionFilter, importDatasetFromRawText } from './manager.ts';
import { hashResponseTextSha256, normalizePromptForOverlap } from './splitter.ts';
import { CanonicalSampleRecord, DatasetManifest, OfficialBenchmarkSourceInfo } from './types.ts';

export type OfficialBenchmarkId =
  | 'ragtruth_response'
  | 'halueval_general'
  | 'halueval_qa'
  | 'halueval_dialogue'
  | 'halueval_summarization';

export type SubsetSelectionProcedure =
  | 'head_stream'
  | 'grouped_representative'
  | 'grouped_balanced';

export interface OfficialBenchmarkCatalogItem {
  benchmark_id: OfficialBenchmarkId;
  display_name: string;
  adapter_type: 'ragtruth' | 'halueval';
  repository_url: string;
  raw_data_url: string;
  optional_source_info_url?: string;
  dataset_version: string;
  estimated_full_size_notes: string;
  default_subset_limit: number;
  max_subset_limit: number;
  recommended_targets: {
    smoke_test: number;
    initial_detector: number;
    preliminary_research: number;
  };
  license_or_citation: string;
  source_info: OfficialBenchmarkSourceInfo;
  manual_download_instructions: string;
}

export const OFFICIAL_BENCHMARK_CATALOG: OfficialBenchmarkCatalogItem[] = [
  {
    benchmark_id: 'ragtruth_response',
    display_name: 'RAGTruth (Official response.jsonl + source_info.jsonl)',
    adapter_type: 'ragtruth',
    repository_url: 'https://github.com/ParticleMedia/RAGTruth',
    raw_data_url: 'https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl',
    optional_source_info_url: 'https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl',
    dataset_version: 'ParticleMedia/RAGTruth@main',
    estimated_full_size_notes: '17,790+ LLM responses across Summary, QA, Data2txt (~21.5 MB response.jsonl)',
    default_subset_limit: 100,
    max_subset_limit: 1000,
    recommended_targets: { smoke_test: 20, initial_detector: 100, preliminary_research: 350 },
    license_or_citation: 'Wu et al. (2023), RAGTruth: A Hallucination Corpus for Developing Trustworthy RAG Systems',
    source_info: {
      benchmark_name: 'RAGTruth',
      repository_url: 'https://github.com/ParticleMedia/RAGTruth',
      required_files: ['dataset/response.jsonl', 'dataset/source_info.jsonl (optional join)'],
      schema_notes:
        'JSONL rows: { id, source_id, model, temperature, labels: [{ start, end, text, label_type, due_to_null, implicit_true, meta }], split, quality, response }',
    },
    manual_download_instructions:
      'Download dataset/response.jsonl (and optionally dataset/source_info.jsonl) from https://github.com/ParticleMedia/RAGTruth/tree/main/dataset and upload via "Import Dataset" -> RAGTruth Adapter.',
  },
  {
    benchmark_id: 'halueval_general',
    display_name: 'HaluEval General (Official data/general_data.json)',
    adapter_type: 'halueval',
    repository_url: 'https://github.com/RUCAIBox/HaluEval',
    raw_data_url: 'https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/general_data.json',
    dataset_version: 'RUCAIBox/HaluEval@main',
    estimated_full_size_notes: '4,507 ChatGPT user-query responses (~3.3 MB JSONL)',
    default_subset_limit: 100,
    max_subset_limit: 1000,
    recommended_targets: { smoke_test: 20, initial_detector: 100, preliminary_research: 350 },
    license_or_citation: 'Li et al. (2023), HaluEval: A Large-Scale Hallucination Evaluation Benchmark for LLMs',
    source_info: {
      benchmark_name: 'HaluEval (General)',
      repository_url: 'https://github.com/RUCAIBox/HaluEval',
      required_files: ['data/general_data.json'],
      schema_notes: 'JSONL rows: { ID, user_query, chatgpt_response, hallucination ("yes"/"no"), hallucination_spans }',
    },
    manual_download_instructions:
      'Download data/general_data.json from https://github.com/RUCAIBox/HaluEval/tree/main/data and upload via "Import Dataset" -> HaluEval Adapter.',
  },
  {
    benchmark_id: 'halueval_qa',
    display_name: 'HaluEval QA Paired (Official data/qa_data.json)',
    adapter_type: 'halueval',
    repository_url: 'https://github.com/RUCAIBox/HaluEval',
    raw_data_url: 'https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json',
    dataset_version: 'RUCAIBox/HaluEval@main',
    estimated_full_size_notes: '10,000 paired QA prompts (20,000 canonical records after right/hallucinated expansion)',
    default_subset_limit: 50,
    max_subset_limit: 500,
    recommended_targets: { smoke_test: 16, initial_detector: 60, preliminary_research: 200 },
    license_or_citation: 'Li et al. (2023), HaluEval: A Large-Scale Hallucination Evaluation Benchmark for LLMs',
    source_info: {
      benchmark_name: 'HaluEval (QA Paired)',
      repository_url: 'https://github.com/RUCAIBox/HaluEval',
      required_files: ['data/qa_data.json'],
      schema_notes:
        'JSONL rows: { knowledge, question, right_answer, hallucinated_answer }; expanded into paired records sharing question group_id.',
    },
    manual_download_instructions:
      'Download data/qa_data.json from https://github.com/RUCAIBox/HaluEval/tree/main/data and upload via "Import Dataset" -> HaluEval Adapter.',
  },
  {
    benchmark_id: 'halueval_summarization',
    display_name: 'HaluEval Summarization Paired (Official data/summarization_data.json)',
    adapter_type: 'halueval',
    repository_url: 'https://github.com/RUCAIBox/HaluEval',
    raw_data_url: 'https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/summarization_data.json',
    dataset_version: 'RUCAIBox/HaluEval@main',
    estimated_full_size_notes: '10,000 paired summarization documents (20,000 canonical records after expansion)',
    default_subset_limit: 50,
    max_subset_limit: 500,
    recommended_targets: { smoke_test: 16, initial_detector: 60, preliminary_research: 200 },
    license_or_citation: 'Li et al. (2023), HaluEval: A Large-Scale Hallucination Evaluation Benchmark for LLMs',
    source_info: {
      benchmark_name: 'HaluEval (Summarization Paired)',
      repository_url: 'https://github.com/RUCAIBox/HaluEval',
      required_files: ['data/summarization_data.json'],
      schema_notes: 'JSONL rows: { document, right_summary, hallucinated_summary }.',
    },
    manual_download_instructions:
      'Download data/summarization_data.json from https://github.com/RUCAIBox/HaluEval/tree/main/data and upload via "Import Dataset" -> HaluEval Adapter.',
  },
];

// Exact SSRF allowlist: ONLY official GitHub raw URLs for these two repositories
const ALLOWLISTED_BENCHMARK_RAW_URLS = new Set<string>([
  'https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl',
  'https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl',
  'https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/general_data.json',
  'https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json',
  'https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/dialogue_data.json',
  'https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/summarization_data.json',
]);

export function assertAllowlistedBenchmarkUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:') {
    throw new Error(`SSRF Guard: Only HTTPS URLs are permitted (got ${parsed.protocol}).`);
  }
  if (parsed.hostname !== 'raw.githubusercontent.com') {
    throw new Error(`SSRF Guard: Host "${parsed.hostname}" is not allowlisted.`);
  }
  if (!ALLOWLISTED_BENCHMARK_RAW_URLS.has(parsed.toString())) {
    throw new Error(`SSRF Guard: Benchmark URL "${parsed.toString()}" is not in the official repository allowlist.`);
  }
  return parsed;
}

function createMulberryPrng(seed: number) {
  let s = Math.floor(seed) >>> 0;
  return function () {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleDeterministic<T>(arr: T[], prng: () => number): T[] {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(prng() * (i + 1));
    const tmp = out[i];
    out[i] = out[j];
    out[j] = tmp;
  }
  return out;
}

/**
 * Streams a UTF-8 JSONL endpoint from an allowlisted HTTPS URL and stops cleanly
 * as soon as `maxLines` non-empty valid lines are collected (or maxBytes reached),
 * cancelling the underlying HTTP stream immediately.
 */
async function streamTopJsonlLines(
  allowlistedUrl: string,
  maxLines: number,
  options?: {
    timeoutMs?: number;
    maxBytes?: number;
    matcher?: (parsedLine: Record<string, unknown>) => boolean;
    stopWhenMatchedCount?: number;
  }
): Promise<{ lines: string[]; bytes_read: number }> {
  const validated = assertAllowlistedBenchmarkUrl(allowlistedUrl);
  const controller = new AbortController();
  const timeoutMs = options?.timeoutMs ?? 25000;
  const maxBytes = options?.maxBytes ?? 14 * 1024 * 1024;
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  const collected: string[] = [];
  let bytesRead = 0;

  try {
    const response = await fetch(validated.toString(), {
      method: 'GET',
      redirect: 'error',
      signal: controller.signal,
      headers: {
        'User-Agent': 'CrossSignal-Research-Platform/1.0',
        Accept: 'text/plain, application/x-ndjson, application/json',
      },
    });

    if (!response.ok) {
      throw new Error(`Upstream benchmark returned HTTP ${response.status} ${response.statusText}.`);
    }
    if (!response.body) {
      throw new Error('Upstream benchmark response returned an empty body stream.');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let carry = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value) {
        bytesRead += value.byteLength;
        carry += decoder.decode(value, { stream: true });

        let newlineIdx = carry.indexOf('\n');
        while (newlineIdx !== -1) {
          const line = carry.slice(0, newlineIdx).trim();
          carry = carry.slice(newlineIdx + 1);
          if (line.length > 0) {
            if (options?.matcher) {
              try {
                const parsed = JSON.parse(line) as Record<string, unknown>;
                if (options.matcher(parsed)) {
                  collected.push(line);
                }
              } catch {
                // Skip malformed line
              }
            } else {
              collected.push(line);
            }
          }

          if (collected.length >= maxLines || (options?.stopWhenMatchedCount && collected.length >= options.stopWhenMatchedCount)) {
            await reader.cancel().catch(() => {});
            return { lines: collected, bytes_read: bytesRead };
          }
          newlineIdx = carry.indexOf('\n');
        }

        if (bytesRead >= maxBytes) {
          await reader.cancel().catch(() => {});
          break;
        }
      }
    }

    const tail = (carry + decoder.decode()).trim();
    if (tail.length > 0 && collected.length < maxLines) {
      if (!options?.matcher) {
        collected.push(tail);
      } else {
        try {
          if (options.matcher(JSON.parse(tail) as Record<string, unknown>)) {
            collected.push(tail);
          }
        } catch {
          // ignore
        }
      }
    }

    return { lines: collected, bytes_read: bytesRead };
  } finally {
    clearTimeout(timer);
  }
}

function inferLineGroupAndLabel(
  parsed: Record<string, unknown>,
  adapterType: 'ragtruth' | 'halueval',
  idx: number
): { groupKey: string; isPositive: boolean } {
  if (adapterType === 'ragtruth') {
    const groupKey = parsed.source_id !== undefined && parsed.source_id !== null
      ? `rag_src_${String(parsed.source_id)}`
      : `rag_row_${idx}`;
    const labels = Array.isArray(parsed.labels) ? parsed.labels : [];
    const hasActiveError = labels.some(
      (l: any) => l && !l.implicit_true && (typeof l.text === 'string' || typeof l.label_type === 'string')
    );
    return { groupKey, isPositive: hasActiveError };
  }

  // HaluEval general or paired
  const qText = String(parsed.user_query || parsed.question || parsed.dialogue_history || parsed.document || idx)
    .trim()
    .toLowerCase();
  const hVal = String(parsed.hallucination || '').trim().toLowerCase();
  return {
    groupKey: `he_${qText.slice(0, 80)}`,
    isPositive: hVal === 'yes' || hVal === '1' || hVal === 'true',
  };
}

function selectGroupedRawLines(params: {
  lines: string[];
  limit: number;
  adapterType: 'ragtruth' | 'halueval';
  mode: SubsetSelectionProcedure;
  seed: number;
}): {
  selectedLines: string[];
  poolPrevalence: number;
  selectedPrevalence: number;
  prevalenceNote: string;
} {
  const { lines, limit, adapterType, mode, seed } = params;
  if (mode === 'head_stream' || lines.length <= limit) {
    const slice = lines.slice(0, limit);
    let posPool = 0;
    let posSel = 0;
    lines.forEach((l, idx) => {
      try {
        if (inferLineGroupAndLabel(JSON.parse(l), adapterType, idx).isPositive) posPool++;
      } catch {}
    });
    slice.forEach((l, idx) => {
      try {
        if (inferLineGroupAndLabel(JSON.parse(l), adapterType, idx).isPositive) posSel++;
      } catch {}
    });
    return {
      selectedLines: slice,
      poolPrevalence: lines.length > 0 ? parseFloat((posPool / lines.length).toFixed(4)) : 0,
      selectedPrevalence: slice.length > 0 ? parseFloat((posSel / slice.length).toFixed(4)) : 0,
      prevalenceNote:
        'Sequential top-of-stream prefix preserving natural upstream ordering and group boundaries.',
    };
  }

  interface RawGroup {
    groupKey: string;
    rows: { line: string; isPositive: boolean }[];
    posCount: number;
    negCount: number;
  }

  const groupMap = new Map<string, { line: string; isPositive: boolean }[]>();
  let poolPos = 0;
  lines.forEach((line, idx) => {
    try {
      const parsed = JSON.parse(line) as Record<string, unknown>;
      const info = inferLineGroupAndLabel(parsed, adapterType, idx);
      if (info.isPositive) poolPos++;
      const arr = groupMap.get(info.groupKey) || [];
      arr.push({ line, isPositive: info.isPositive });
      groupMap.set(info.groupKey, arr);
    } catch {
      // skip malformed
    }
  });

  const groups: RawGroup[] = Array.from(groupMap.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([groupKey, rows]) => ({
      groupKey,
      rows,
      posCount: rows.filter((r) => r.isPositive).length,
      negCount: rows.filter((r) => !r.isPositive).length,
    }));

  const prng = createMulberryPrng(seed);
  let orderedGroups: RawGroup[];

  if (mode === 'grouped_balanced') {
    const posHeavy = shuffleDeterministic(groups.filter((g) => g.posCount > 0), prng);
    const negOnly = shuffleDeterministic(groups.filter((g) => g.posCount === 0), prng);
    orderedGroups = [];
    const maxLen = Math.max(posHeavy.length, negOnly.length);
    for (let i = 0; i < maxLen; i++) {
      if (i < posHeavy.length) orderedGroups.push(posHeavy[i]);
      if (i < negOnly.length) orderedGroups.push(negOnly[i]);
    }
  } else {
    orderedGroups = shuffleDeterministic(groups, prng);
  }

  const chosen: RawGroup[] = [];
  let count = 0;
  for (const grp of orderedGroups) {
    if (count === 0 || count + grp.rows.length <= limit) {
      chosen.push(grp);
      count += grp.rows.length;
    }
    if (count >= limit) break;
  }

  const selectedLines = chosen.flatMap((g) => g.rows.map((r) => r.line));
  const selectedPos = chosen.reduce((acc, g) => acc + g.posCount, 0);
  const poolPrevalence = lines.length > 0 ? parseFloat((poolPos / lines.length).toFixed(4)) : 0;
  const selectedPrevalence =
    selectedLines.length > 0 ? parseFloat((selectedPos / selectedLines.length).toFixed(4)) : 0;

  const prevalenceNote =
    mode === 'grouped_balanced'
      ? `Deterministically group-stratified (seed=${seed}) to preserve positive/negative class diversity across whole source groups. Selected prevalence (${(selectedPrevalence * 100).toFixed(1)}%) differs from scanned pool prevalence (${(poolPrevalence * 100).toFixed(1)}%); probabilities calibrated on this subset are NOT automatically calibrated for natural benchmark prevalence.`
      : `Deterministic group-preserving representative sample (seed=${seed}) across ${chosen.length} complete source groups; natural prevalence=${(selectedPrevalence * 100).toFixed(1)}% (scanned pool=${(poolPrevalence * 100).toFixed(1)}%).`;

  return {
    selectedLines,
    poolPrevalence,
    selectedPrevalence,
    prevalenceNote,
  };
}

export async function fetchOfficialBenchmarkSubset(params: {
  benchmark_id: OfficialBenchmarkId;
  subset_limit?: number;
  dataset_name?: string;
  selection_mode?: SubsetSelectionProcedure;
  selection_seed?: number;
  exclude_dataset_ids?: string[];
  max_pool_lines?: number;
}): Promise<{
  catalog_item: OfficialBenchmarkCatalogItem;
  manifest: DatasetManifest;
  records: CanonicalSampleRecord[];
  bytes_fetched: number;
  source_info_matched_count: number;
}> {
  const item = OFFICIAL_BENCHMARK_CATALOG.find((c) => c.benchmark_id === params.benchmark_id);
  if (!item) {
    throw new Error(`Unknown official benchmark "${String(params.benchmark_id)}".`);
  }

  const limit = Math.min(
    Math.max(Math.floor(params.subset_limit || item.default_subset_limit), 4),
    item.max_subset_limit
  );
  const selectionMode: SubsetSelectionProcedure = params.selection_mode || 'grouped_representative';
  const selectionSeed = typeof params.selection_seed === 'number' && Number.isFinite(params.selection_seed)
    ? Math.floor(params.selection_seed)
    : 42;

  const excludeIds = Array.isArray(params.exclude_dataset_ids)
    ? params.exclude_dataset_ids.filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
    : [];
  const exclusionFilter = excludeIds.length > 0 ? buildTestExclusionFilter(excludeIds) : null;

  const defaultPoolTarget =
    selectionMode === 'head_stream' && !exclusionFilter
      ? limit
      : Math.min(Math.max(limit * 8, 400), 6000);
  const poolLinesTarget =
    typeof params.max_pool_lines === 'number' && Number.isFinite(params.max_pool_lines)
      ? Math.min(Math.max(Math.floor(params.max_pool_lines), limit), 12000)
      : defaultPoolTarget;

  const primaryStream = await streamTopJsonlLines(item.raw_data_url, poolLinesTarget, {
    timeoutMs: 30000,
    maxBytes: 24 * 1024 * 1024,
  });

  if (primaryStream.lines.length === 0) {
    throw new Error(`Fetched 0 lines from official benchmark "${item.display_name}".`);
  }

  let candidateLines = primaryStream.lines;
  let candidateLinesExcluded = 0;
  const excludedGroupKeys = new Set<string>();

  if (exclusionFilter) {
    const parsedRows: Array<{ rawLine: string; groupKey: string; directExcluded: boolean }> = [];
    for (let idx = 0; idx < primaryStream.lines.length; idx++) {
      const rawLine = primaryStream.lines[idx];
      try {
        const parsed = JSON.parse(rawLine) as Record<string, unknown>;
        const info = inferLineGroupAndLabel(parsed, item.adapter_type, idx);
        const rawSid =
          parsed.id !== undefined && parsed.id !== null
            ? String(parsed.id)
            : parsed.ID !== undefined && parsed.ID !== null
            ? String(parsed.ID)
            : '';
        const respText = String(
          parsed.response || parsed.chatgpt_response || parsed.right_answer || parsed.hallucinated_answer || ''
        ).trim();
        const promptText = String(parsed.user_query || parsed.question || parsed.prompt || '');
        const normPrompt = normalizePromptForOverlap(promptText);
        const respSha = respText ? hashResponseTextSha256(respText) : '';

        const isExcluded =
          exclusionFilter.group_ids.has(info.groupKey) ||
          (rawSid && exclusionFilter.sample_ids.has(rawSid)) ||
          (normPrompt && exclusionFilter.normalized_prompts.has(normPrompt)) ||
          (respSha && exclusionFilter.response_shas.has(respSha));

        if (isExcluded) {
          excludedGroupKeys.add(info.groupKey);
        }
        parsedRows.push({ rawLine, groupKey: info.groupKey, directExcluded: Boolean(isExcluded) });
      } catch {
        // skip malformed
      }
    }

    const filtered: string[] = [];
    for (const row of parsedRows) {
      if (row.directExcluded || excludedGroupKeys.has(row.groupKey)) {
        candidateLinesExcluded++;
      } else {
        filtered.push(row.rawLine);
      }
    }
    candidateLines = filtered;
    if (candidateLines.length === 0) {
      throw new Error(
        `All ${primaryStream.lines.length} scanned lines from "${item.display_name}" matched excluded datasets [${excludeIds.join(', ')}].`
      );
    }
  }

  const groupedSelection = selectGroupedRawLines({
    lines: candidateLines,
    limit,
    adapterType: item.adapter_type,
    mode: selectionMode,
    seed: selectionSeed,
  });

  let totalBytes = primaryStream.bytes_read;
  let sourceInfoText: string | undefined;
  let sourceInfoMatchedCount = 0;

  // If RAGTruth, join matching source_info.jsonl rows by source_id for prompt/domain/context grounding
  if (item.adapter_type === 'ragtruth' && item.optional_source_info_url) {
    const neededSourceIds = new Set<string>();
    for (const line of groupedSelection.selectedLines) {
      try {
        const obj = JSON.parse(line) as { source_id?: string | number };
        if (obj.source_id !== undefined && obj.source_id !== null) {
          neededSourceIds.add(String(obj.source_id));
        }
      } catch {
        // ignore
      }
    }

    if (neededSourceIds.size > 0) {
      try {
        const siStream = await streamTopJsonlLines(item.optional_source_info_url, neededSourceIds.size, {
          timeoutMs: 30000,
          maxBytes: 24 * 1024 * 1024,
          stopWhenMatchedCount: neededSourceIds.size,
          matcher: (row: Partial<RAGTruthSourceInfoEntry> & Record<string, unknown>) =>
            row.source_id !== undefined && neededSourceIds.has(String(row.source_id)),
        });
        totalBytes += siStream.bytes_read;
        sourceInfoMatchedCount = siStream.lines.length;
        if (siStream.lines.length > 0) {
          sourceInfoText = siStream.lines.join('\n');
        }
      } catch {
        // source_info.jsonl is optional enrichment; response.jsonl records remain valid without it
      }
    }
  }

  const datasetName = (
    params.dataset_name ||
    `Official_${item.benchmark_id}_subset_${limit}`
  ).trim();

  const rawText = groupedSelection.selectedLines.join('\n');
  const imported = importDatasetFromRawText({
    dataset_name: datasetName,
    raw_text: rawText,
    source_info_raw_text: sourceInfoText,
    filename_hint: item.adapter_type === 'ragtruth' ? 'response.jsonl' : 'general_data.json',
    adapter_type: item.adapter_type,
    origin_type: 'imported_benchmark',
    dataset_version: item.dataset_version,
    official_source_info: {
      ...item.source_info,
      subset_limit: limit,
      selection_procedure: selectionMode,
      selection_seed: selectionSeed,
      pool_lines_scanned: primaryStream.lines.length,
      pool_prevalence: groupedSelection.poolPrevalence,
      selected_prevalence: groupedSelection.selectedPrevalence,
      prevalence_note: groupedSelection.prevalenceNote,
      ...(exclusionFilter
        ? {
            excluded_overlap_stats: {
              excluded_dataset_ids: excludeIds,
              candidate_lines_excluded: candidateLinesExcluded,
              excluded_group_keys: excludedGroupKeys.size,
            },
          }
        : {}),
    },
  });

  return {
    catalog_item: item,
    manifest: imported.manifest,
    records: imported.records,
    bytes_fetched: totalBytes,
    source_info_matched_count: sourceInfoMatchedCount,
  };
}
