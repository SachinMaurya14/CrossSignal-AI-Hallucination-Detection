/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Mathematical Feature Diagnostics Panel
 * Renders computed statistics directly from GET /api/research/jobs/:id/diagnostics.
 */

import React, { useEffect, useState } from 'react';
import type { BatchJobRecord } from '../server/research/jobRunner.ts';
import type { FeatureDiagnosticsReport } from '../server/research/diagnostics.ts';
import type {
  RelationalVersionId,
  RelationalVersionSpec,
} from '../server/research/relationalMath.ts';

interface FeatureDiagnosticsPanelProps {
  apiFetchJson: <T>(url: string, init?: RequestInit) => Promise<T>;
  initialJobId?: string;
}

function fmt(val: number | null | undefined, digits: number = 4): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return 'null';
  return val.toFixed(digits);
}

export function FeatureDiagnosticsPanel({
  apiFetchJson,
  initialJobId,
}: FeatureDiagnosticsPanelProps) {
  const [jobs, setJobs] = useState<BatchJobRecord[]>([]);
  const [versionsList, setVersionsList] = useState<RelationalVersionSpec[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>(initialJobId || '');
  const [selectedVersion, setSelectedVersion] = useState<RelationalVersionId>('rv1');
  const [eligibleOnly, setEligibleOnly] = useState<boolean>(false);
  const [groupFilter, setGroupFilter] = useState<'all' | 'marginal_B' | 'relational_R'>('all');
  const [diagnostics, setDiagnostics] = useState<FeatureDiagnosticsReport | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    apiFetchJson<{ versions: RelationalVersionSpec[] }>('/api/research/relational-versions')
      .then((res) => setVersionsList(res.versions || []))
      .catch(() => {});

    apiFetchJson<{ jobs: BatchJobRecord[] }>('/api/research/jobs')
      .then((res) => {
        const usable = (res.jobs || []).filter(
          (j) => j.metrics.eligible_samples > 0 || j.metrics.ineligible_samples > 0
        );
        setJobs(usable);
        if (!selectedJobId && usable.length > 0) {
          const preferred =
            usable.find((j) => !j.is_demo_dataset && j.metrics.eligible_samples > 0) || usable[0];
          setSelectedJobId(preferred.job_id);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedJobId) return;
    runDiagnostics(selectedJobId, eligibleOnly, selectedVersion);
  }, [selectedJobId, eligibleOnly, selectedVersion]);

  async function runDiagnostics(
    jobId: string,
    eligOnly: boolean,
    versionId: RelationalVersionId = selectedVersion
  ) {
    setIsLoading(true);
    setErrorMsg(null);
    try {
      const qs = new URLSearchParams();
      if (eligOnly) qs.set('eligible_only', 'true');
      if (versionId) qs.set('version', versionId);
      const res = await apiFetchJson<{ diagnostics: FeatureDiagnosticsReport }>(
        `/api/research/jobs/${encodeURIComponent(jobId)}/diagnostics?${qs.toString()}`
      );
      setDiagnostics(res.diagnostics);
    } catch (err: any) {
      setDiagnostics(null);
      setErrorMsg(`${err?.code || 'DIAGNOSTICS_ERROR'}: ${err?.message || 'Failed to compute diagnostics.'}`);
    } finally {
      setIsLoading(false);
    }
  }

  const displayedFeatures =
    diagnostics?.features.filter((f) =>
      groupFilter === 'all' ? true : f.group === groupFilter
    ) || [];

  return (
    <div className="space-y-6">
      {/* Controls Bar */}
      <div className="cs-card p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-semibold text-[#162638]">
            Mathematical Feature Diagnostics
          </h3>
          <p className="text-xs text-[#64748B] mt-0.5">
            Computed directly from persisted units and cached embeddings (zero LLM or embedding API calls).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <select
            value={selectedJobId}
            onChange={(e) => setSelectedJobId(e.target.value)}
            className="bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-1.5 text-[#162638] max-w-xs"
          >
            {jobs.length === 0 ? (
              <option value="">No persisted extraction jobs found</option>
            ) : (
              jobs.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.is_demo_dataset ? '[DEMO] ' : '[BENCHMARK] '}
                  {j.dataset_name} ({j.feature_config_id.toUpperCase()}, {j.metrics.eligible_samples} elig)
                </option>
              ))
            )}
          </select>

          <select
            value={selectedVersion}
            onChange={(e) => setSelectedVersion(e.target.value as RelationalVersionId)}
            className="bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1.5 text-[#162638] max-w-xs"
          >
            {versionsList.length > 0 ? (
              versionsList.map((v) => (
                <option key={v.version_id} value={v.version_id}>
                  {v.short_code} — {v.label}
                </option>
              ))
            ) : (
              <>
                <option value="rv1">R-V1 (Baseline)</option>
                <option value="rv2_cand_b">R-V2 (Soft d2 + D1)</option>
                <option value="rv3_cand_c">R-V3 (Cand C: d1 + Weighted D2)</option>
                <option value="rv3_cand_d">R-V3 (Cand D: Soft d2 + Weighted D2)</option>
                <option value="rv4_assoc">R-V4 (+Lagged Correlations)</option>
                <option value="rv5_train_ref">R-V5 (TrainRef MAD + Cand D + Corr)</option>
              </>
            )}
          </select>

          <label className="flex items-center space-x-1.5 px-2.5 py-1.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded cursor-pointer text-[#162638]">
            <input
              type="checkbox"
              checked={eligibleOnly}
              onChange={(e) => setEligibleOnly(e.target.checked)}
            />
            <span>Eligible Only</span>
          </label>

          <button
            type="button"
            onClick={() => selectedJobId && runDiagnostics(selectedJobId, eligibleOnly, selectedVersion)}
            disabled={!selectedJobId || isLoading}
            className="cs-btn-primary px-3 py-1.5 text-xs cursor-pointer"
          >
            {isLoading ? 'Computing...' : 'Recompute'}
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="p-3.5 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs font-mono">
          {errorMsg}
        </div>
      )}

      {isLoading && (
        <div className="cs-card py-10 text-center text-xs text-[#64748B]">
          Computing feature distributions, saturation rates, and correlation matrix on persisted records...
        </div>
      )}

      {diagnostics && !isLoading && (
        <>
          {/* Active Relational Version Equations */}
          {diagnostics.relational_version && (
            <div className="cs-card p-4 space-y-2 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[#162638] font-semibold">
                  {diagnostics.relational_version.label} [{diagnostics.relational_version.normalization_scope}]
                </span>
                <span className="text-[#64748B] text-[11px]">
                  {diagnostics.relational_version.description}
                </span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-2 text-[11px] font-mono text-[#162638]">
                <div className="p-2 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  Mismatch: {diagnostics.relational_version.mismatch_equation}
                </div>
                <div className="p-2 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  Conflict: {diagnostics.relational_version.conflict_equation}
                </div>
                <div className="p-2 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  Composite: {diagnostics.relational_version.composite_equation}
                </div>
              </div>
            </div>
          )}

          {/* Side-by-Side Comparison vs R-V1 */}
          {diagnostics.baseline_comparison_rv1 && (
            <div className="cs-card p-5 space-y-4">
              <div className="border-b border-[#DCE2E8] pb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h4 className="text-sm font-semibold text-[#162638]">
                    R-V1 Baseline vs {diagnostics.relational_version.short_code} Side-by-Side Comparison
                  </h4>
                  <p className="text-xs text-[#64748B]">
                    Computed strictly offline on persisted cached unit signals.
                  </p>
                </div>
                <div className="grid grid-cols-3 gap-2 text-[11px] font-mono tabular-nums text-[#162638]">
                  <div className="px-2.5 py-1.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                    Opp-Sign Sat:{' '}
                    {fmt(diagnostics.baseline_comparison_rv1.unit_opp_sign_saturation_pct_rv1, 1)}% &rarr;{' '}
                    <strong>{fmt(diagnostics.baseline_comparison_rv1.unit_opp_sign_saturation_pct_candidate, 1)}%</strong>
                  </div>
                  <div className="px-2.5 py-1.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                    Unit R &ge; 0.95:{' '}
                    {fmt(diagnostics.baseline_comparison_rv1.unit_r_val_ge_0_95_pct_rv1, 1)}% &rarr;{' '}
                    <strong>{fmt(diagnostics.baseline_comparison_rv1.unit_r_val_ge_0_95_pct_candidate, 1)}%</strong>
                  </div>
                  <div className="px-2.5 py-1.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                    3-Unit Collapse:{' '}
                    {diagnostics.baseline_comparison_rv1.three_unit_pm_one_count_rv1} &rarr;{' '}
                    <strong>{diagnostics.baseline_comparison_rv1.three_unit_pm_one_count_candidate}</strong>
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto border border-[#DCE2E8] rounded">
                <table className="w-full text-left font-mono text-[11px] tabular-nums">
                  <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                    <tr>
                      <th className="px-2.5 py-1.5">Feature</th>
                      <th className="px-2.5 py-1.5">Mean (V1 &rarr; Cand)</th>
                      <th className="px-2.5 py-1.5">Std (V1 &rarr; Cand)</th>
                      <th className="px-2.5 py-1.5">Unique (V1 &rarr; Cand)</th>
                      <th className="px-2.5 py-1.5">Near-Bound% (V1 &rarr; Cand)</th>
                      <th className="px-2.5 py-1.5">r(H) (V1 &rarr; Cand)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                    {diagnostics.baseline_comparison_rv1.feature_comparisons.map((row) => (
                      <tr key={row.feature_name}>
                        <td className="px-2.5 py-1.5 font-medium">{row.feature_name}</td>
                        <td className="px-2.5 py-1.5">
                          {fmt(row.rv1_mean, 3)} &rarr; {fmt(row.candidate_mean, 3)}
                        </td>
                        <td className="px-2.5 py-1.5">
                          {fmt(row.rv1_std, 3)} &rarr; {fmt(row.candidate_std, 3)}
                        </td>
                        <td className="px-2.5 py-1.5">
                          {row.rv1_unique_count} &rarr; <strong>{row.candidate_unique_count}</strong>
                        </td>
                        <td className="px-2.5 py-1.5">
                          {fmt(row.rv1_near_bound_pct, 1)}% &rarr; {fmt(row.candidate_near_bound_pct, 1)}%
                        </td>
                        <td className="px-2.5 py-1.5">
                          {fmt(row.rv1_corr_with_label, 3)} &rarr; {fmt(row.candidate_corr_with_label, 3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* R-V5 Normalizer & Pruning */}
          {(diagnostics.training_reference_info || diagnostics.pruning_report) && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              {diagnostics.training_reference_info && (
                <div className="cs-card p-5 space-y-3 text-xs font-mono tabular-nums">
                  <div className="text-[#162638] font-semibold border-b border-[#DCE2E8] pb-2">
                    R-V5 Training-Reference Normalizer (split=&quot;train&quot;, n={diagnostics.training_reference_info.training_sample_count})
                  </div>
                  <div className="space-y-1.5 text-[11px]">
                    {(['semantic', 'structural', 'confidence'] as const).map((sig) => {
                      const p = diagnostics.training_reference_info!.signals[sig];
                      return (
                        <div
                          key={sig}
                          className="p-2 rounded bg-[#F4F6F9] border border-[#DCE2E8] flex flex-wrap justify-between gap-2"
                        >
                          <span className="uppercase text-[#162638] font-medium">
                            {sig} [{p.status}]
                          </span>
                          <span className="text-[#64748B]">
                            med={fmt(p.median, 4)} | MAD={fmt(p.mad, 4)} | scale={fmt(p.scale, 4)} | obs={p.observation_count}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {diagnostics.pruning_report && (
                <div className="cs-card p-5 space-y-3 text-xs font-mono tabular-nums">
                  <div className="text-[#162638] font-semibold border-b border-[#DCE2E8] pb-2">
                    Training-Only Pruning Policy ({diagnostics.pruning_report.initial_columns.length} &rarr;{' '}
                    {diagnostics.pruning_report.retained_columns.length} cols, split=&quot;train&quot;)
                  </div>
                  {diagnostics.pruning_report.removed_columns.length === 0 ? (
                    <div className="text-[11px] text-[#328467]">
                      Zero duplicate or zero-variance columns removed on training split.
                    </div>
                  ) : (
                    <ul className="space-y-1.5 text-[11px]">
                      {diagnostics.pruning_report.removed_columns.map((rc) => (
                        <li
                          key={rc.column}
                          className="p-2 rounded bg-[#F4F6F9] border border-[#DCE2E8] text-[#162638]"
                        >
                          <strong>{rc.column}</strong> [{rc.category}]: {rc.reason}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Cohort Summary & Empirical Findings */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-5 cs-card p-5 space-y-3">
              <div className="text-xs font-semibold text-[#162638] border-b border-[#DCE2E8] pb-2">
                Cohort &amp; Label Composition ({diagnostics.dataset_name})
              </div>
              <div className="grid grid-cols-2 gap-2.5 text-xs tabular-nums">
                <div className="p-2.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Persisted / Analyzed</div>
                  <div className="text-sm font-semibold text-[#162638]">
                    {diagnostics.cohort_summary.total_persisted_records} /{' '}
                    {diagnostics.cohort_summary.analyzed_records}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Eligible / Ineligible</div>
                  <div className="text-sm font-semibold text-[#162638]">
                    <span className="text-[#328467]">{diagnostics.cohort_summary.eligible_records}</span> /{' '}
                    <span className="text-[#64748B]">{diagnostics.cohort_summary.ineligible_records}</span>
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Labels (H=1 / H=0)</div>
                  <div className="text-sm font-semibold text-[#162638]">
                    {diagnostics.cohort_summary.label_counts.h1} /{' '}
                    {diagnostics.cohort_summary.label_counts.h0}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Mean Words / Units</div>
                  <div className="text-sm font-semibold text-[#162638]">
                    {fmt(diagnostics.cohort_summary.word_count_stats.mean, 1)}w /{' '}
                    {fmt(diagnostics.cohort_summary.sentence_count_stats.mean, 1)}u
                  </div>
                </div>
              </div>
              {Object.keys(diagnostics.cohort_summary.exclusion_reasons).length > 0 && (
                <div className="text-[11px] text-[#64748B] bg-[#F4F6F9] border border-[#DCE2E8] rounded p-2.5">
                  Exclusions:{' '}
                  {Object.entries(diagnostics.cohort_summary.exclusion_reasons)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join(' | ')}
                </div>
              )}
            </div>

            <div className="lg:col-span-7 cs-card p-5 space-y-3">
              <div className="text-xs font-semibold text-[#162638] border-b border-[#DCE2E8] pb-2">
                Observed Mathematical Findings
              </div>
              <ul className="space-y-1.5 text-xs text-[#64748B] list-disc list-inside">
                {diagnostics.empirical_findings_summary.map((line, i) => (
                  <li key={i} className="leading-relaxed">
                    {line}
                  </li>
                ))}
              </ul>
              {diagnostics.near_constant_features.length === 0 ? (
                <div className="text-xs text-[#328467] font-medium pt-1">
                  No zero-variance features across analyzed records.
                </div>
              ) : (
                <div className="p-2.5 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-[11px] font-mono">
                  Near-constant predictors:{' '}
                  {diagnostics.near_constant_features
                    .map((f) => `${f.feature_name} (${f.reason})`)
                    .join(' | ')}
                </div>
              )}
            </div>
          </div>

          {/* Saturation Analysis */}
          <div className="cs-card p-5 space-y-4">
            <div className="border-b border-[#DCE2E8] pb-3">
              <h4 className="text-sm font-semibold text-[#162638]">
                Relative Mismatch (R_mismatch &rarr; 1.0) &amp; Composite (R_composite &rarr; 1 + &lambda;) Saturation
              </h4>
              <p className="text-xs text-[#64748B] mt-0.5">
                Diagnoses how opposite-sign normalized units (U_S, U_T) push mismatch ratios toward boundary values.
              </p>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs tabular-nums">
              <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">Unit Transitions Analyzed</div>
                <div className="text-base font-semibold text-[#162638]">
                  {diagnostics.saturation_analysis.unit_level_transitions.total_valid_st_transitions}
                </div>
              </div>
              <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">Opposite-Sign (U_S, U_T)</div>
                <div className="text-base font-semibold text-[#162638]">
                  {fmt(diagnostics.saturation_analysis.unit_level_transitions.opposite_sign_u_s_u_t_pct, 2)}%
                </div>
                <div className="text-[11px] text-[#64748B]">
                  ({diagnostics.saturation_analysis.unit_level_transitions.opposite_sign_u_s_u_t_count} transitions)
                </div>
              </div>
              <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">Opp-Sign &rArr; R_val &ge; 0.99</div>
                <div className="text-base font-semibold text-[#162638]">
                  {fmt(
                    diagnostics.saturation_analysis.unit_level_transitions
                      .opposite_sign_with_r_value_ge_0_99_pct,
                    2
                  )}
                  %
                </div>
                <div className="text-[11px] text-[#64748B]">
                  Mean: {fmt(diagnostics.saturation_analysis.unit_level_transitions.opposite_sign_r_value_mean, 4)}
                </div>
              </div>
              <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">Same-Sign Mean R_val</div>
                <div className="text-base font-semibold text-[#328467]">
                  {fmt(diagnostics.saturation_analysis.unit_level_transitions.same_sign_r_value_mean, 4)}
                </div>
                <div className="text-[11px] text-[#64748B]">
                  R_comp &ge; 1.95: {fmt(diagnostics.saturation_analysis.unit_level_transitions.unit_r_composite_ge_1_95_pct, 2)}%
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {[
                {
                  title: 'R_mismatch Summary Saturation (Upper = 1.0)',
                  rows: diagnostics.saturation_analysis.summary_level_mismatch,
                },
                {
                  title: `R_composite Summary Saturation (Upper = ${(1 + diagnostics.relational_lambda).toFixed(1)})`,
                  rows: diagnostics.saturation_analysis.summary_level_composite,
                },
              ].map((block) => (
                <div key={block.title} className="border border-[#DCE2E8] rounded overflow-hidden">
                  <div className="px-3 py-2 bg-[#F4F6F9] border-b border-[#DCE2E8] text-xs font-semibold text-[#162638]">
                    {block.title}
                  </div>
                  <table className="w-full text-left text-[11px] font-mono tabular-nums">
                    <thead className="bg-[#FFFFFF] text-[#64748B] border-b border-[#DCE2E8]">
                      <tr>
                        <th className="px-2.5 py-1.5">Feature</th>
                        <th className="px-2.5 py-1.5">Mean / Med</th>
                        <th className="px-2.5 py-1.5">{block.rows[0]?.threshold_low_label}</th>
                        <th className="px-2.5 py-1.5">{block.rows[0]?.threshold_mid_label}</th>
                        <th className="px-2.5 py-1.5">{block.rows[0]?.threshold_high_label}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                      {block.rows.map((r) => (
                        <tr key={r.feature_name}>
                          <td className="px-2.5 py-1.5">{r.feature_name}</td>
                          <td className="px-2.5 py-1.5">
                            {fmt(r.mean, 3)} / {fmt(r.median, 3)}
                          </td>
                          <td className="px-2.5 py-1.5">
                            {fmt(r.threshold_low_pct, 1)}% ({r.threshold_low_count})
                          </td>
                          <td className="px-2.5 py-1.5">
                            {fmt(r.threshold_mid_pct, 1)}% ({r.threshold_mid_count})
                          </td>
                          <td className="px-2.5 py-1.5">
                            {fmt(r.threshold_high_pct, 1)}% ({r.threshold_high_count})
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ))}
            </div>
          </div>

          {/* Per-Feature Full Table */}
          <div className="cs-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE2E8]">
              <h4 className="text-sm font-semibold text-[#162638]">
                Per-Feature Descriptive Statistics &amp; Label Correlations ({displayedFeatures.length})
              </h4>
              <div className="flex items-center space-x-1.5 text-xs">
                {(['all', 'marginal_B', 'relational_R'] as const).map((g) => (
                  <button
                    key={g}
                    type="button"
                    onClick={() => setGroupFilter(g)}
                    className={`px-2.5 py-1 rounded border cursor-pointer ${
                      groupFilter === g
                        ? 'bg-[#244E7A] text-[#FFFFFF] border-[#244E7A]'
                        : 'bg-[#FFFFFF] text-[#64748B] border-[#DCE2E8] hover:text-[#162638]'
                    }`}
                  >
                    {g === 'all' ? 'All Features' : g}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto border border-[#DCE2E8] rounded max-h-[30rem] overflow-y-auto">
              <table className="w-full text-left font-mono text-[11px] tabular-nums">
                <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8] sticky top-0">
                  <tr>
                    <th className="px-2.5 py-2">Feature</th>
                    <th className="px-2.5 py-2">Miss%</th>
                    <th className="px-2.5 py-2">Mean &plusmn; Std</th>
                    <th className="px-2.5 py-2">Min / Q25 / Med / Q75 / Max</th>
                    <th className="px-2.5 py-2">Uniq</th>
                    <th className="px-2.5 py-2">r(H)</th>
                    <th className="px-2.5 py-2">r(Words)</th>
                    <th className="px-2.5 py-2">H=1 vs H=0 Mean</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                  {displayedFeatures.map((f) => (
                    <tr key={f.feature_name} className="hover:bg-[#F4F6F9]">
                      <td className="px-2.5 py-1.5">
                        <div className="font-medium">{f.feature_name}</div>
                        <div className="text-[10px] text-[#64748B]">
                          {f.group}
                          {f.overall.near_constant ? ' | NEAR-CONST' : ''}
                        </div>
                      </td>
                      <td className="px-2.5 py-1.5">{f.overall.missing_pct.toFixed(1)}%</td>
                      <td className="px-2.5 py-1.5">
                        {fmt(f.overall.mean, 3)} &plusmn; {fmt(f.overall.std, 3)}
                      </td>
                      <td className="px-2.5 py-1.5 text-[#64748B]">
                        {fmt(f.overall.min, 2)} / {fmt(f.overall.q25, 2)} /{' '}
                        <span className="text-[#162638]">{fmt(f.overall.median, 2)}</span> /{' '}
                        {fmt(f.overall.q75, 2)} / {fmt(f.overall.max, 2)}
                      </td>
                      <td className="px-2.5 py-1.5">{f.overall.unique_count}</td>
                      <td className="px-2.5 py-1.5 font-medium">{fmt(f.corr_with_label, 3)}</td>
                      <td className="px-2.5 py-1.5 text-[#64748B]">
                        {fmt(f.corr_with_word_count, 3)}
                      </td>
                      <td className="px-2.5 py-1.5">
                        {fmt(f.by_label.h1.mean, 3)} vs {fmt(f.by_label.h0.mean, 3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* High Collinearity Pairs */}
          <div className="cs-card p-5 space-y-3">
            <h4 className="text-sm font-semibold text-[#162638]">
              Top Collinear Feature Pairs (|r| &ge; 0.80: {diagnostics.high_collinearity_pairs.length})
            </h4>
            {diagnostics.high_collinearity_pairs.length === 0 ? (
              <div className="text-xs text-[#64748B]">No predictor pairs exceed |r| &ge; 0.80.</div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                {diagnostics.high_collinearity_pairs.slice(0, 18).map((p, idx) => (
                  <div
                    key={idx}
                    className="p-2.5 rounded bg-[#F4F6F9] border border-[#DCE2E8] flex items-center justify-between gap-2"
                  >
                    <span className="text-[#162638] truncate" title={`${p.feature_a} vs ${p.feature_b}`}>
                      {p.feature_a} &harr; {p.feature_b}
                    </span>
                    <span className="text-[#244E7A] font-medium shrink-0">
                      r={p.pearson_r.toFixed(3)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
