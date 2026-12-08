/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Research Results View — Concise primary summary of marginal, relational, and combined models,
 * with detailed uncertainty controls, historical exploratory results, and technical math audits
 * inside clean expandable sections.
 */

import React from 'react';
import {
  formatDatasetDisplayName,
  type ResearchResultsSummaryResponse,
} from '../../types/ui.ts';

interface ResearchResultsViewProps {
  summary: ResearchResultsSummaryResponse | null;
  isLoading: boolean;
  onRefresh: () => void;
  onDownloadBackup?: () => void;
}

function fmt(v: number | null | undefined, digits: number = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

export function ResearchResultsView({
  summary,
  isLoading,
  onRefresh,
  onDownloadBackup,
}: ResearchResultsViewProps) {
  if (isLoading && !summary) {
    return (
      <section className="cs-card p-8 text-center text-xs text-[#64748B]">
        Loading persisted experimental results...
      </section>
    );
  }

  if (!summary) {
    return (
      <section className="cs-card p-8 text-center space-y-3">
        <div className="text-sm font-medium text-[#162638]">
          Unable to load experimental summary.
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="cs-btn-secondary px-4 py-1.5 text-xs cursor-pointer"
        >
          Retry
        </button>
      </section>
    );
  }

  const lp = summary.locked_protocol;
  const ctrl = summary.paired_uncertainty_controls;
  const historical = summary.historical_exploratory_models || [];

  const devPrimaryModels = (lp?.primary_tuned_models || []).filter(
    (m) =>
      m.relational_version_id === (lp?.selected_candidate?.relational_version_id || 'rv1') &&
      m.class_weight_policy === 'none'
  );
  const m4Dev = devPrimaryModels.find((m) => m.experimental_model_id.startsWith('M4-'));
  const m5Dev = devPrimaryModels.find((m) => m.experimental_model_id.startsWith('M5-'));
  const m6Dev = devPrimaryModels.find((m) => m.experimental_model_id.startsWith('M6-'));

  const chartItems: Array<{ label: string; logLoss: number; auroc: number | null }> = [];
  if (lp?.primary_baselines_val?.constant_prevalence_log_loss != null) {
    chartItems.push({
      label: 'Constant Prevalence',
      logLoss: lp.primary_baselines_val.constant_prevalence_log_loss,
      auroc: 0.5,
    });
  }
  if (m4Dev?.val_log_loss != null) {
    chartItems.push({
      label: 'Marginal Only (M4-ST)',
      logLoss: m4Dev.val_log_loss,
      auroc: m4Dev.val_auroc,
    });
  }
  if (m5Dev?.val_log_loss != null) {
    chartItems.push({
      label: 'Relational Only (M5-ST)',
      logLoss: m5Dev.val_log_loss,
      auroc: m5Dev.val_auroc,
    });
  }
  if (m6Dev?.val_log_loss != null) {
    chartItems.push({
      label: 'Combined (M6-ST)',
      logLoss: m6Dev.val_log_loss,
      auroc: m6Dev.val_auroc,
    });
  }

  const comparisonRows = lp
    ? [
        {
          name: 'Marginal Only (M4-ST)',
          auroc: m4Dev?.val_auroc,
          ap: m4Dev?.val_average_precision,
          ll: m4Dev?.val_log_loss,
          brier: m4Dev?.val_brier_score,
          n: lp.primary_cohort.val_samples,
        },
        {
          name: 'Relational Only (M5-ST)',
          auroc: m5Dev?.val_auroc,
          ap: m5Dev?.val_average_precision,
          ll: m5Dev?.val_log_loss,
          brier: m5Dev?.val_brier_score,
          n: lp.primary_cohort.val_samples,
        },
        {
          name: 'Combined (M6-ST)',
          auroc: m6Dev?.val_auroc,
          ap: m6Dev?.val_average_precision,
          ll: m6Dev?.val_log_loss,
          brier: m6Dev?.val_brier_score,
          n: lp.primary_cohort.val_samples,
        },
        {
          name: 'Response Length Baseline',
          auroc: lp.primary_baselines_val?.response_length_only?.auroc ?? null,
          ap: null,
          ll: lp.primary_baselines_val?.response_length_only?.log_loss ?? null,
          brier: null,
          n: lp.primary_cohort.val_samples,
        },
        {
          name: 'Constant Prevalence Baseline',
          auroc: 0.5,
          ap: null,
          ll: lp.primary_baselines_val?.constant_prevalence_log_loss ?? null,
          brier: null,
          n: lp.primary_cohort.val_samples,
        },
      ]
    : [];

  return (
    <div className="space-y-5 min-w-0">
      {/* Header */}
      <section className="cs-card p-5 flex flex-wrap items-center justify-between gap-3 min-w-0">
        <div className="min-w-0">
          <h2 className="text-base font-semibold text-[#162638]">Research Results</h2>
          <p className="text-xs text-[#64748B] mt-0.5">
            Concise comparison of marginal-only, relational-only, and combined detectors from
            persisted artifacts.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {onDownloadBackup && (
            <button
              type="button"
              onClick={onDownloadBackup}
              className="cs-btn-secondary px-3 py-1.5 text-xs cursor-pointer shrink-0"
            >
              Download Research Backup (.zip)
            </button>
          )}
          <button
            type="button"
            onClick={onRefresh}
            className="cs-btn-secondary px-3 py-1.5 text-xs cursor-pointer shrink-0"
          >
            Refresh findings
          </button>
        </div>
      </section>

      {/* Primary Summary: Development Validation Comparison */}
      {lp && (
        <section className="cs-card p-5 sm:p-6 space-y-4 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-[#DCE2E8] pb-3">
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-[#162638] break-words">
                Development Validation Results ({formatDatasetDisplayName(lp.dataset_name)})
              </h3>
              <p className="text-xs text-[#64748B] mt-0.5 tabular-nums">
                Paired evaluation on {lp.primary_cohort.val_samples} validation responses across{' '}
                {lp.primary_cohort.val_groups} prompt groups ({lp.primary_cohort.train_samples}{' '}
                training responses; {lp.extraction_coverage.extracted_samples} /{' '}
                {lp.extraction_coverage.total_dataset_samples} dataset responses extracted).
              </p>
            </div>
            <span className="text-xs font-medium text-[#244E7A] shrink-0">
              Meaning &amp; Structure (ST)
            </span>
          </div>

          {/* Mobile Card Layout (< sm) — zero horizontal overflow */}
          <div className="grid grid-cols-1 gap-2.5 sm:hidden text-xs tabular-nums">
            {comparisonRows.map((row) => (
              <div key={row.name} className="p-3 border border-[#DCE2E8] rounded bg-[#FFFFFF] space-y-1">
                <div className="font-semibold text-[#162638]">{row.name}</div>
                <div className="flex justify-between text-[#64748B]">
                  <span>AUROC: {fmt(row.auroc)}</span>
                  <span>AP: {fmt(row.ap)}</span>
                  <span>Log-loss: {fmt(row.ll, 4)}</span>
                </div>
              </div>
            ))}
          </div>

          {/* Desktop / Tablet Table (>= sm) */}
          <div className="hidden sm:block overflow-x-auto border border-[#DCE2E8] rounded">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                <tr>
                  <th className="px-3 py-2 font-medium">Model</th>
                  <th className="px-3 py-2 font-medium">AUROC</th>
                  <th className="px-3 py-2 font-medium">Average Precision</th>
                  <th className="px-3 py-2 font-medium">Log-loss</th>
                  <th className="px-3 py-2 font-medium">Brier Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#DCE2E8]">
                {comparisonRows.map((row) => (
                  <tr key={row.name} className="bg-[#FFFFFF]">
                    <td className="px-3 py-2 font-medium text-[#162638]">{row.name}</td>
                    <td className="px-3 py-2 text-[#162638]">{fmt(row.auroc)}</td>
                    <td className="px-3 py-2 text-[#162638]">{fmt(row.ap)}</td>
                    <td className="px-3 py-2 text-[#162638] font-medium">{fmt(row.ll, 4)}</td>
                    <td className="px-3 py-2 text-[#64748B]">{fmt(row.brier, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Visual Comparison Bars */}
          {chartItems.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5 pt-1">
              <div>
                <div className="text-xs font-medium text-[#162638] mb-2">
                  Validation Log-Loss (Lower is Better)
                </div>
                <div className="space-y-2 text-xs tabular-nums">
                  {chartItems.map((item) => {
                    const pct = Math.min(100, Math.max(8, (item.logLoss / 0.8) * 100));
                    return (
                      <div key={item.label} className="space-y-1">
                        <div className="flex justify-between gap-2 text-[#64748B]">
                          <span className="truncate">{item.label}</span>
                          <span className="text-[#162638] font-medium shrink-0">
                            {item.logLoss.toFixed(4)}
                          </span>
                        </div>
                        <div className="h-2 bg-[#F4F6F9] border border-[#DCE2E8] rounded-sm overflow-hidden">
                          <div className="h-full bg-[#244E7A]" style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div>
                <div className="text-xs font-medium text-[#162638] mb-2">
                  Validation AUROC (Higher is Better)
                </div>
                <div className="space-y-2 text-xs tabular-nums">
                  {chartItems.map((item) => {
                    const auc = item.auroc ?? 0.5;
                    const pct = Math.min(100, Math.max(8, auc * 100));
                    return (
                      <div key={item.label} className="space-y-1">
                        <div className="flex justify-between gap-2 text-[#64748B]">
                          <span className="truncate">{item.label}</span>
                          <span className="text-[#162638] font-medium shrink-0">
                            {auc.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-2 bg-[#F4F6F9] border border-[#DCE2E8] rounded-sm overflow-hidden">
                          <div className="h-full bg-[#328467]" style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {/* Honest Statistical & Scope Interpretation */}
          <div className="p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-xs text-[#162638] space-y-1.5 leading-relaxed">
            {lp.selected_candidate && (
              <p>
                <strong>Findings summary:</strong> On the paired development validation cohort (n ={' '}
                {lp.primary_cohort.val_samples} across {lp.primary_cohort.val_groups} prompt groups),
                the combined detector (M6-ST) achieved lower validation log-loss by{' '}
                <span className="font-medium tabular-nums">
                  {lp.selected_candidate.delta_ll_vs_paired_m4.toFixed(4)}
                </span>{' '}
                relative to marginal features alone (M4-ST). Because grouped bootstrap 95% confidence
                intervals cross zero, this does not establish statistically significant incremental
                predictive gain.
              </p>
            )}
            <p className="text-[#64748B]">
              <strong>Token confidence scope:</strong> Because verified generation models do not
              expose chosen-token log-probabilities, the three-signal SCT hypothesis remains
              unvalidated; all operational results cover the Meaning and Structure (ST) configuration.
            </p>
          </div>

          {/* Held-Out Test Partition Status */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#DCE2E8] text-xs">
            <span className="font-medium text-[#162638]">
              Independent Held-Out Test Partition:{' '}
              <span className="text-[#328467]">
                {lp.held_out_test_status.test_partition_locked ? 'Locked & Untouched' : 'Unlocked'}
              </span>
            </span>
            <span className="text-[#64748B]">{lp.held_out_test_status.status_note}</span>
          </div>
        </section>
      )}

      {/* Expandable Section 1: Statistical Uncertainty & Permutation Controls */}
      {ctrl && (
        <section className="cs-card p-5 min-w-0">
          <details>
            <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
              Uncertainty Intervals &amp; Alignment Permutation Controls (Development Split)
            </summary>

            <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded space-y-2 text-xs tabular-nums">
                <div className="font-semibold text-[#162638]">
                  Grouped Paired Bootstrap (B = {ctrl.paired_bootstrap.total_draws})
                </div>
                {ctrl.paired_bootstrap.available ? (
                  <>
                    <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                      <span className="text-[#64748B]">Delta Log-loss (M4 minus M6) 95% CI</span>
                      <span className="text-[#162638] font-medium shrink-0">
                        {ctrl.paired_bootstrap.delta_ll_ci95
                          ? `[${ctrl.paired_bootstrap.delta_ll_ci95[0].toFixed(4)}, ${ctrl.paired_bootstrap.delta_ll_ci95[1].toFixed(4)}]`
                          : '—'}
                      </span>
                    </div>
                    <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                      <span className="text-[#64748B]">Delta AUROC (M6 minus M4) 95% CI</span>
                      <span className="text-[#162638] font-medium shrink-0">
                        {ctrl.paired_bootstrap.delta_auroc_ci95
                          ? `[${ctrl.paired_bootstrap.delta_auroc_ci95[0].toFixed(3)}, ${ctrl.paired_bootstrap.delta_auroc_ci95[1].toFixed(3)}]`
                          : '—'}
                      </span>
                    </div>
                    <p className="text-[#64748B] pt-1 leading-relaxed">
                      {ctrl.paired_bootstrap.reason}
                    </p>
                  </>
                ) : (
                  <p className="text-[#64748B]">{ctrl.paired_bootstrap.reason}</p>
                )}
              </div>

              <div className="p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded space-y-2 text-xs tabular-nums">
                <div className="font-semibold text-[#162638]">
                  Within-Response Alignment Permutation Control
                </div>
                {ctrl.alignment_permutation.available ? (
                  <>
                    <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                      <span className="text-[#64748B]">Observed M6-ST val log-loss</span>
                      <span className="text-[#162638] font-medium shrink-0">
                        {fmt(ctrl.alignment_permutation.m6_observed_val_log_loss, 4)}
                      </span>
                    </div>
                    <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                      <span className="text-[#64748B]">
                        Shuffled mean ({ctrl.alignment_permutation.permutation_count} runs)
                      </span>
                      <span className="text-[#162638] font-medium shrink-0">
                        {fmt(ctrl.alignment_permutation.m6_permuted_val_log_loss_mean, 4)}
                      </span>
                    </div>
                    <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                      <span className="text-[#64748B]">Observed beats shuffled</span>
                      <span className="text-[#162638] font-medium shrink-0">
                        {ctrl.alignment_permutation.proportion_observed_beats_permuted !== null
                          ? `${(ctrl.alignment_permutation.proportion_observed_beats_permuted * 100).toFixed(1)}%`
                          : '—'}
                      </span>
                    </div>
                    <p className="text-[#64748B] pt-1 leading-relaxed">
                      {ctrl.alignment_permutation.reason}
                    </p>
                  </>
                ) : (
                  <p className="text-[#64748B]">{ctrl.alignment_permutation.reason}</p>
                )}
              </div>
            </div>
          </details>
        </section>
      )}

      {/* Expandable Section 2: Historical Exploratory Cohort */}
      {historical.length > 0 && (
        <section className="cs-card p-4 sm:p-5 min-w-0">
          <details className="min-w-0">
            <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
              Historical Exploratory Cohort ({formatDatasetDisplayName(historical[0].dataset_name)})
            </summary>

            <div className="mt-4 space-y-3 min-w-0">
              <p className="text-xs text-[#64748B]">
                Trained prior to strict common-cohort alignment (M4 on 63 records vs M6 on 61
                records). Retained as historical exploratory reference only.
              </p>

              <div className="overflow-x-auto max-w-full border border-[#DCE2E8] rounded">
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                    <tr>
                      <th className="px-3 py-2 font-medium">Model</th>
                      <th className="px-3 py-2 font-medium">Calibration</th>
                      <th className="px-3 py-2 font-medium">Val AUROC</th>
                      <th className="px-3 py-2 font-medium">Val Log-loss</th>
                      <th className="px-3 py-2 font-medium">Test AUROC</th>
                      <th className="px-3 py-2 font-medium">Test Log-loss</th>
                      <th className="px-3 py-2 font-medium">Train/Val/Test</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DCE2E8]">
                    {historical.map((m) => (
                      <tr key={m.model_id} className="bg-[#FFFFFF]">
                        <td className="px-3 py-2 font-medium text-[#162638]">
                          {m.experimental_model_id}
                        </td>
                        <td className="px-3 py-2 text-[#64748B]">
                          {m.calibration_status === 'AVAILABLE' ? 'Platt' : 'None'}
                        </td>
                        <td className="px-3 py-2 text-[#162638]">
                          {fmt(m.validation_metrics?.auroc)}
                        </td>
                        <td className="px-3 py-2 text-[#162638]">
                          {fmt(m.validation_metrics?.log_loss, 4)}
                        </td>
                        <td className="px-3 py-2 text-[#162638]">
                          {fmt(m.test_metrics?.auroc)}
                        </td>
                        <td className="px-3 py-2 text-[#162638]">
                          {fmt(m.test_metrics?.log_loss, 4)}
                        </td>
                        <td className="px-3 py-2 text-[#64748B]">
                          {m.train_samples}/{m.val_samples}/{m.test_samples}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </details>
        </section>
      )}

      {/* Expandable Section 3: Mathematical Candidate Audit (R-V1..R-V5) */}
      {lp && (
        <section className="cs-card p-4 sm:p-5 min-w-0">
          <details className="min-w-0">
            <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
              Technical Audit: Versioned Relational Candidates (R-V1 to R-V5) &amp; Protocol IDs
            </summary>

            <div className="mt-4 space-y-4 min-w-0">
              <div className="overflow-x-auto max-w-full border border-[#DCE2E8] rounded">
                <table className="w-full text-left text-[11px] font-mono tabular-nums">
                  <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                    <tr>
                      <th className="px-2.5 py-1.5">Version</th>
                      <th className="px-2.5 py-1.5">Model</th>
                      <th className="px-2.5 py-1.5">Policy</th>
                      <th className="px-2.5 py-1.5">Alpha</th>
                      <th className="px-2.5 py-1.5">Val AUROC</th>
                      <th className="px-2.5 py-1.5">Val LogLoss</th>
                      <th className="px-2.5 py-1.5">Delta LL vs M4</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DCE2E8]">
                    {[
                      ...lp.primary_tuned_models,
                      ...(lp.secondary_suite?.tuned_models || []),
                    ]
                      .filter(
                        (r) =>
                          r.experimental_model_id.startsWith('M6-') ||
                          r.experimental_model_id.startsWith('M4-')
                      )
                      .map((r, i) => (
                        <tr
                          key={`${r.relational_version_id}_${r.experimental_model_id}_${r.class_weight_policy}_${i}`}
                        >
                          <td className="px-2.5 py-1 text-[#162638]">{r.version_short_code}</td>
                          <td className="px-2.5 py-1 text-[#162638]">{r.experimental_model_id}</td>
                          <td className="px-2.5 py-1 text-[#64748B]">{r.class_weight_policy}</td>
                          <td className="px-2.5 py-1 text-[#64748B]">{r.selected_alpha}</td>
                          <td className="px-2.5 py-1 text-[#162638]">{fmt(r.val_auroc)}</td>
                          <td className="px-2.5 py-1 text-[#162638]">{fmt(r.val_log_loss, 4)}</td>
                          <td className="px-2.5 py-1 text-[#162638]">
                            {fmt(r.delta_ll_vs_paired_m4, 4)}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>

              {lp.secondary_suite.within_train_grouped_oof_check && (
                <div className="p-3 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-xs text-[#64748B]">
                  <strong className="text-[#162638]">R-V5 Within-Train Grouped CV Check:</strong>{' '}
                  {lp.secondary_suite.within_train_grouped_oof_check.available
                    ? `M4 OOF LL=${fmt(lp.secondary_suite.within_train_grouped_oof_check.m4_oof_log_loss, 4)} vs M6 R-V5 OOF LL=${fmt(lp.secondary_suite.within_train_grouped_oof_check.m6_rv5_oof_log_loss, 4)} (n=${lp.secondary_suite.within_train_grouped_oof_check.sample_count}).`
                    : lp.secondary_suite.within_train_grouped_oof_check.reason}
                </div>
              )}

              <div className="text-[11px] font-mono text-[#64748B] break-all">
                Protocol ID: {lp.protocol_id} | Common Cohort Fingerprint:{' '}
                {lp.primary_cohort.common_cohort_fingerprint}
              </div>
            </div>
          </details>
        </section>
      )}
    </div>
  );
}
