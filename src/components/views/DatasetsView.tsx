/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Datasets View — Clean dataset inventory, truthful extraction coverage, import/download actions, and expandable advanced split details.
 */

import React from 'react';
import { Download, Search } from 'lucide-react';
import type {
  CanonicalSampleRecord,
  DatasetManifest,
  DatasetProfileReport,
  GroupedSplitPlan,
} from '../../server/dataset/types.ts';
import {
  formatDatasetDisplayName,
  type DatasetCoverageSummary,
  type NavTab,
} from '../../types/ui.ts';

interface DatasetsViewProps {
  datasetsList: DatasetManifest[];
  datasetCoverage: DatasetCoverageSummary[];
  selectedDatasetId: string;
  onSelectDataset: (id: string) => void;
  activeDatasetManifest: DatasetManifest | null;
  activeDatasetProfile: DatasetProfileReport | null;
  activeDatasetSamples: CanonicalSampleRecord[];
  activeSplitPlan: GroupedSplitPlan | null;
  datasetLabelFilter: 'all' | '1' | '0' | 'null';
  onFilterChange: (f: 'all' | '1' | '0' | 'null') => void;
  searchSampleQuery: string;
  onSearchQueryChange: (q: string) => void;
  onOpenImportModal: () => void;
  onOpenOfficialModal: () => void;
  onInspectSample: (s: CanonicalSampleRecord) => void;
  onAnalyzeSample: (s: CanonicalSampleRecord) => void;
  onDownloadFile: (url: string, fallbackFilename: string) => void;
  onNavigate: (tab: NavTab) => void;
  // Split controls inside Advanced Details
  trainRatio: number;
  valRatio: number;
  testRatio: number;
  splitSeed: number;
  respectSourceSplits: boolean;
  onTrainRatioChange: (v: number) => void;
  onValRatioChange: (v: number) => void;
  onTestRatioChange: (v: number) => void;
  onSplitSeedChange: (v: number) => void;
  onRespectSourceSplitsChange: (v: boolean) => void;
  onComputeSplit: () => void;
  isComputingSplit: boolean;
  splitFeedback: string | null;
}

export function DatasetsView(props: DatasetsViewProps) {
  const {
    datasetsList,
    datasetCoverage,
    selectedDatasetId,
    onSelectDataset,
    activeDatasetManifest,
    activeDatasetProfile,
    activeDatasetSamples,
    activeSplitPlan,
    datasetLabelFilter,
    onFilterChange,
    searchSampleQuery,
    onSearchQueryChange,
    onOpenImportModal,
    onOpenOfficialModal,
    onInspectSample,
    onAnalyzeSample,
    onDownloadFile,
    onNavigate,
    trainRatio,
    valRatio,
    testRatio,
    splitSeed,
    respectSourceSplits,
    onTrainRatioChange,
    onValRatioChange,
    onTestRatioChange,
    onSplitSeedChange,
    onRespectSourceSplitsChange,
    onComputeSplit,
    isComputingSplit,
    splitFeedback,
  } = props;

  const covMap = new Map<string, DatasetCoverageSummary>(
    datasetCoverage.map((c) => [c.dataset_id, c])
  );

  const filteredSamples = activeDatasetSamples.filter((s) => {
    if (!searchSampleQuery.trim()) return true;
    const q = searchSampleQuery.toLowerCase();
    return (
      s.sample_id.toLowerCase().includes(q) ||
      s.group_id.toLowerCase().includes(q) ||
      s.response_text.toLowerCase().includes(q)
    );
  });

  return (
    <div className="space-y-6 min-w-0">
      {/* Header & Simple Actions */}
      <section className="cs-card p-4 sm:p-5 flex flex-wrap items-center justify-between gap-4 min-w-0">
        <div className="min-w-0">
          <h2 className="text-base font-semibold text-[#162638]">Datasets</h2>
          <p className="text-xs text-[#64748B] mt-0.5">
            Official benchmark subsets and demonstration fixtures with verified feature extraction
            counts.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={onOpenOfficialModal}
            className="cs-btn-primary px-3.5 py-2 cursor-pointer"
          >
            Import official benchmark
          </button>
          <button
            type="button"
            onClick={onOpenImportModal}
            className="cs-btn-secondary px-3.5 py-2 cursor-pointer"
          >
            Import custom file
          </button>
          <button
            type="button"
            onClick={() => onNavigate('advanced')}
            className="cs-btn-secondary px-3.5 py-2 cursor-pointer"
          >
            Extract features
          </button>
          {selectedDatasetId && (
            <button
              type="button"
              onClick={() =>
                onDownloadFile(
                  `/api/datasets/${selectedDatasetId}/export?format=csv`,
                  `${selectedDatasetId}.csv`
                )
              }
              className="cs-btn-secondary px-3 py-2 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download data</span>
            </button>
          )}
        </div>
      </section>

      {/* Dataset Summary: Mobile Card List (< sm) + Desktop Table (>= sm) */}
      <section className="cs-card overflow-hidden min-w-0">
        <div className="px-4 sm:px-5 py-3 border-b border-[#DCE2E8] bg-[#F4F6F9]">
          <h3 className="text-xs font-semibold text-[#162638]">Available Datasets</h3>
        </div>

        {/* Mobile Cards (< sm) — zero horizontal scrolling */}
        <div className="sm:hidden divide-y divide-[#DCE2E8]">
          {datasetsList.map((ds) => {
            const cov = covMap.get(ds.dataset_id);
            const isSelected = ds.dataset_id === selectedDatasetId;
            const isDemo = Boolean(
              ds.is_demo_synthetic || ds.origin_type === 'demo_seed_dataset'
            );
            const total = ds.statistics.valid_records;
            const extracted = cov?.extracted_samples ?? 0;
            const eligible = cov?.eligible_samples ?? 0;

            return (
              <div
                key={ds.dataset_id}
                className={`p-4 space-y-2 text-xs min-w-0 ${
                  isSelected ? 'bg-[#F4F6F9]' : 'bg-[#FFFFFF]'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="font-medium text-[#162638] break-words min-w-0">
                    {formatDatasetDisplayName(ds.name)}
                  </div>
                  <button
                    type="button"
                    onClick={() => onSelectDataset(ds.dataset_id)}
                    className={`px-2.5 py-1 rounded text-xs shrink-0 cursor-pointer ${
                      isSelected
                        ? 'bg-[#244E7A] text-[#FFFFFF]'
                        : 'border border-[#DCE2E8] bg-[#FFFFFF] text-[#162638]'
                    }`}
                  >
                    {isSelected ? 'Selected' : 'Select'}
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-1.5 text-[11px] text-[#64748B] tabular-nums">
                  <div>
                    Responses: <span className="text-[#162638] font-medium">{total}</span>
                  </div>
                  <div>
                    H=1 / H=0:{' '}
                    <span className="text-[#162638]">
                      {ds.statistics.positive_count} / {ds.statistics.negative_count}
                    </span>
                  </div>
                  <div className="col-span-2">
                    Extracted:{' '}
                    <span className="text-[#162638]">
                      {extracted > 0
                        ? `${extracted} / ${total} (${eligible} usable)`
                        : `0 / ${total}`}
                    </span>
                  </div>
                  <div className="col-span-2">
                    Provenance:{' '}
                    <span className="text-[#162638]">
                      {isDemo
                        ? 'Demo seed (non-research)'
                        : ds.origin_type === 'imported_benchmark'
                        ? 'Official benchmark'
                        : 'Custom upload'}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        <div className="hidden sm:block overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#DCE2E8] text-[#64748B]">
              <tr>
                <th className="px-4 py-2.5 font-medium">Dataset name</th>
                <th className="px-4 py-2.5 font-medium">Responses</th>
                <th className="px-4 py-2.5 font-medium">Hallucinated / Faithful</th>
                <th className="px-4 py-2.5 font-medium">Feature extraction availability</th>
                <th className="px-4 py-2.5 font-medium">Provenance</th>
                <th className="px-4 py-2.5 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DCE2E8]">
              {datasetsList.map((ds) => {
                const cov = covMap.get(ds.dataset_id);
                const isSelected = ds.dataset_id === selectedDatasetId;
                const isDemo = Boolean(
                  ds.is_demo_synthetic || ds.origin_type === 'demo_seed_dataset'
                );
                const total = ds.statistics.valid_records;
                const extracted = cov?.extracted_samples ?? 0;
                const eligible = cov?.eligible_samples ?? 0;

                return (
                  <tr
                    key={ds.dataset_id}
                    className={isSelected ? 'bg-[#F4F6F9]' : 'bg-[#FFFFFF] hover:bg-[#F4F6F9]'}
                  >
                    <td className="px-4 py-3 font-medium text-[#162638] break-words max-w-[220px]">
                      {formatDatasetDisplayName(ds.name)}
                    </td>
                    <td className="px-4 py-3 text-[#162638] tabular-nums">{total}</td>
                    <td className="px-4 py-3 text-[#64748B] tabular-nums">
                      {ds.statistics.positive_count} / {ds.statistics.negative_count}
                    </td>
                    <td className="px-4 py-3 text-[#162638] tabular-nums">
                      {extracted > 0 ? (
                        <span>
                          {extracted} / {total} extracted ({eligible} usable)
                        </span>
                      ) : (
                        <span className="text-[#64748B]">0 / {total} extracted</span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-[#64748B]">
                      {isDemo
                        ? 'Demo seed (non-research)'
                        : ds.origin_type === 'imported_benchmark'
                        ? 'Official benchmark'
                        : 'Custom upload'}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => onSelectDataset(ds.dataset_id)}
                        className={`px-3 py-1 rounded text-xs cursor-pointer ${
                          isSelected
                            ? 'bg-[#244E7A] text-[#FFFFFF]'
                            : 'border border-[#DCE2E8] bg-[#FFFFFF] text-[#162638] hover:bg-[#F4F6F9]'
                        }`}
                      >
                        {isSelected ? 'Selected' : 'Select'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Active Dataset Details & Records Browser */}
      {activeDatasetManifest && (
        <section className="cs-card p-4 sm:p-5 space-y-4 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#DCE2E8] pb-3">
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-[#162638] break-words">
                {formatDatasetDisplayName(activeDatasetManifest.name)} — Sample Records
              </h3>
              <p className="text-xs text-[#64748B] mt-0.5 tabular-nums">
                {activeDatasetManifest.statistics.valid_records} responses across{' '}
                {activeDatasetManifest.statistics.distinct_groups_count} prompt groups
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
              <div className="inline-flex flex-wrap border border-[#DCE2E8] rounded bg-[#F4F6F9] p-0.5 text-xs">
                {(['all', '1', '0', 'null'] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    onClick={() => onFilterChange(f)}
                    className={`px-2.5 py-1 rounded-sm cursor-pointer ${
                      datasetLabelFilter === f
                        ? 'bg-[#FFFFFF] text-[#162638] border border-[#DCE2E8] font-medium'
                        : 'text-[#64748B] border border-transparent'
                    }`}
                  >
                    {f === 'all'
                      ? 'All'
                      : f === '1'
                      ? 'Hallucinated'
                      : f === '0'
                      ? 'Faithful'
                      : 'Excluded'}
                  </button>
                ))}
              </div>

              <div className="relative flex-1 sm:flex-initial min-w-0">
                <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-2.5 top-2" />
                <input
                  type="text"
                  value={searchSampleQuery}
                  onChange={(e) => onSearchQueryChange(e.target.value)}
                  placeholder="Search responses..."
                  className="bg-[#FFFFFF] border border-[#DCE2E8] rounded pl-8 pr-3 py-1 text-xs text-[#162638] w-full sm:w-48 focus:outline-none focus:border-[#244E7A]"
                />
              </div>
            </div>
          </div>

          <div className="space-y-2.5 max-h-[28rem] overflow-y-auto pr-1">
            {filteredSamples.slice(0, 25).map((sample) => (
              <div
                key={sample.sample_id}
                className="p-3.5 border border-[#DCE2E8] rounded bg-[#FFFFFF] space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-[#162638] tabular-nums">
                    Sample {sample.sample_id}
                    {sample.source_model ? ` — ${sample.source_model}` : ''}
                  </span>
                  <span
                    className={`font-medium ${
                      sample.hallucinated === 1
                        ? 'text-[#B91C1C]'
                        : sample.hallucinated === 0
                        ? 'text-[#328467]'
                        : 'text-[#64748B]'
                    }`}
                  >
                    {sample.hallucinated === 1
                      ? 'Hallucinated (H = 1)'
                      : sample.hallucinated === 0
                      ? 'Faithful (H = 0)'
                      : 'Excluded (H = null)'}
                  </span>
                </div>

                <p className="text-xs text-[#162638] leading-relaxed line-clamp-3 break-words">
                  {sample.response_text}
                </p>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <span className="text-[11px] text-[#64748B] break-words">{sample.label_source}</span>
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => onInspectSample(sample)}
                      className="cs-btn-secondary px-2.5 py-1 cursor-pointer"
                    >
                      Inspect record
                    </button>
                    <button
                      type="button"
                      onClick={() => onAnalyzeSample(sample)}
                      className="cs-btn-primary px-2.5 py-1 cursor-pointer"
                    >
                      Analyse in detector
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {/* Expandable Advanced Details: Split Planner, Eligibility Profile, Checksums */}
          <details className="border-t border-[#DCE2E8] pt-3">
            <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
              Advanced Details (Data Splits, Eligibility &amp; Provenance Metadata)
            </summary>

            <div className="mt-4 space-y-4 text-xs">
              {/* Metadata summary */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 font-mono text-[11px]">
                <div className="p-3 bg-[#F4F6F9] border border-[#DCE2E8] rounded break-all">
                  <div className="text-[#64748B] mb-1">Dataset ID</div>
                  <div className="text-[#162638]">{activeDatasetManifest.dataset_id}</div>
                </div>
                <div className="p-3 bg-[#F4F6F9] border border-[#DCE2E8] rounded break-all">
                  <div className="text-[#64748B] mb-1">SHA-256 Checksum</div>
                  <div className="text-[#162638]">{activeDatasetManifest.file_checksum_sha256}</div>
                </div>
              </div>

              {/* Pre-Extraction Profile */}
              {activeDatasetProfile && (
                <div className="p-3.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded space-y-2">
                  <div className="font-semibold text-[#162638]">
                    Sentence Eligibility &amp; Quality Summary
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs tabular-nums">
                    <div>
                      <span className="text-[#64748B] block">ST eligible (&ge;3 units)</span>
                      <span className="font-medium text-[#162638]">
                        {activeDatasetProfile.potential_eligibility.st_eligible_candidate_count}
                      </span>
                    </div>
                    <div>
                      <span className="text-[#64748B] block">Token logprobs</span>
                      <span className="font-medium text-[#162638]">
                        {(activeDatasetProfile.confidence_metadata_available_ratio * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div>
                      <span className="text-[#64748B] block">Median words / units</span>
                      <span className="font-medium text-[#162638]">
                        {activeDatasetProfile.word_count_distribution.median}w /{' '}
                        {activeDatasetProfile.unit_count_distribution.median}u
                      </span>
                    </div>
                    <div>
                      <span className="text-[#64748B] block">Duplicate texts</span>
                      <span className="font-medium text-[#162638]">
                        {activeDatasetProfile.duplicate_response_count}
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* Grouped Split Planner */}
              <div className="p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-[#162638]">
                    Grouped Train / Validation / Test Partitioning
                  </span>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        onDownloadFile(
                          `/api/datasets/${selectedDatasetId}/manifest?download=true`,
                          `manifest_${selectedDatasetId}.json`
                        )
                      }
                      className="cs-btn-secondary px-2.5 py-1 text-xs cursor-pointer"
                    >
                      Download Manifest JSON
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onDownloadFile(
                          `/api/datasets/${selectedDatasetId}/export?format=jsonl`,
                          `${selectedDatasetId}.jsonl`
                        )
                      }
                      className="cs-btn-secondary px-2.5 py-1 text-xs cursor-pointer"
                    >
                      Download JSONL
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 tabular-nums">
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Train (%)</label>
                    <input
                      type="number"
                      value={trainRatio}
                      onChange={(e) => onTrainRatioChange(Number(e.target.value))}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Validation (%)</label>
                    <input
                      type="number"
                      value={valRatio}
                      onChange={(e) => onValRatioChange(Number(e.target.value))}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Test (%)</label>
                    <input
                      type="number"
                      value={testRatio}
                      onChange={(e) => onTestRatioChange(Number(e.target.value))}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Seed</label>
                    <input
                      type="number"
                      value={splitSeed}
                      onChange={(e) => onSplitSeedChange(Number(e.target.value))}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1 text-[#162638]"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label className="flex items-center gap-2 text-xs text-[#64748B] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={respectSourceSplits}
                      onChange={(e) => onRespectSourceSplitsChange(e.target.checked)}
                    />
                    <span>Respect upstream source splits when group-disjoint</span>
                  </label>
                  <button
                    type="button"
                    onClick={onComputeSplit}
                    disabled={isComputingSplit}
                    className="cs-btn-primary px-3 py-1.5 text-xs cursor-pointer"
                  >
                    {isComputingSplit ? 'Computing...' : 'Compute Grouped Split'}
                  </button>
                </div>

                {splitFeedback && (
                  <div className="text-xs text-[#328467] font-medium">{splitFeedback}</div>
                )}

                {activeSplitPlan && (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 tabular-nums">
                    {(['train', 'validation', 'test'] as const).map((pName) => {
                      const p = activeSplitPlan.partitions[pName];
                      return (
                        <div key={pName} className="p-2.5 bg-[#FFFFFF] border border-[#DCE2E8] rounded">
                          <div className="font-semibold uppercase text-[#162638] mb-1">
                            {pName} {pName === 'test' && activeSplitPlan.test_partition_locked ? '(Locked)' : ''}
                          </div>
                          <div className="text-[#64748B]">
                            {p.sample_count} samples / {p.group_count} groups
                          </div>
                          <div className="text-[#64748B]">
                            H=1: {p.positive_count} | H=0: {p.negative_count}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </details>
        </section>
      )}
    </div>
  );
}
