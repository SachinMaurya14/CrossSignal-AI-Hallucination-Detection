/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Per-Sample Research Feature & Signal Trajectory Inspector Modal
 * Visualizes observable unit signals, normalized trajectories (leaving null gaps empty),
 * and B vs R vectors strictly without fabricating confidence or risk verdicts.
 */

import React from 'react';
import { X } from 'lucide-react';
import type { PersistedFeatureRecord } from '../server/research/featureStore.ts';

interface SampleFeatureInspectorModalProps {
  record: PersistedFeatureRecord | null;
  onClose: () => void;
}

export function SampleFeatureInspectorModal({
  record,
  onClose,
}: SampleFeatureInspectorModalProps) {
  if (!record) return null;

  const { features, units } = record;
  const dynamics = features.unit_dynamics || [];

  const width = 620;
  const height = 180;
  const padL = 36;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const numericSeriesValues: number[] = [];
  for (const d of dynamics) {
    if (d.U_semantic !== null) numericSeriesValues.push(d.U_semantic);
    if (d.U_structural !== null) numericSeriesValues.push(d.U_structural);
    if (d.U_confidence !== null) numericSeriesValues.push(d.U_confidence);
    if (d.R_composite !== null) numericSeriesValues.push(d.R_composite);
  }
  const minVal = numericSeriesValues.length > 0 ? Math.min(-1, ...numericSeriesValues) : -2;
  const maxVal = numericSeriesValues.length > 0 ? Math.max(2, ...numericSeriesValues) : 2;
  const span = Math.max(maxVal - minVal, 1e-3);

  const getX = (idx: number) =>
    dynamics.length <= 1 ? padL + plotW / 2 : padL + (idx / (dynamics.length - 1)) * plotW;
  const getY = (val: number) => padT + plotH - ((val - minVal) / span) * plotH;

  const buildPathSegments = (getter: (d: (typeof dynamics)[number]) => number | null): string => {
    let dStr = '';
    let activeSegment = false;
    dynamics.forEach((u, idx) => {
      const val = getter(u);
      if (val === null || !Number.isFinite(val)) {
        activeSegment = false;
        return;
      }
      const x = getX(idx).toFixed(1);
      const y = getY(val).toFixed(1);
      dStr += activeSegment ? ` L ${x} ${y}` : ` M ${x} ${y}`;
      activeSegment = true;
    });
    return dStr.trim();
  };

  const pathUS = buildPathSegments((d) => d.U_semantic);
  const pathUT = buildPathSegments((d) => d.U_structural);
  const pathUC = buildPathSegments((d) => d.U_confidence);
  const pathRC = buildPathSegments((d) => d.R_composite);
  const zeroY = getY(0);

  return (
    <div className="fixed inset-0 z-50 bg-black/45 flex items-center justify-center p-4 overflow-y-auto">
      <div className="bg-[#FFFFFF] border border-[#DCE2E8] rounded-md max-w-4xl w-full p-6 space-y-5 my-8 max-h-[90vh] overflow-y-auto">
        <div className="flex items-start justify-between gap-4 pb-3 border-b border-[#DCE2E8]">
          <div>
            <h3 className="text-base font-semibold text-[#162638]">
              Feature Record Inspector: {record.sample_id}
            </h3>
            <p className="text-xs text-[#64748B] mt-1 tabular-nums">
              Label:{' '}
              {record.target_label === 1
                ? 'Hallucinated (H = 1)'
                : record.target_label === 0
                ? 'Faithful (H = 0)'
                : 'Unlabeled (H = null)'}{' '}
              | Config: {record.feature_config_id.toUpperCase()} | Split: {record.split_assignment} |
              Group: {record.group_id}
              {record.is_demo_synthetic ? ' | Demo Seed Fixture' : ''}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-[#64748B] hover:text-[#162638] p-1 rounded cursor-pointer"
            aria-label="Close Inspector"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Eligibility & Signal Status */}
        <div className="p-3 rounded border border-[#DCE2E8] bg-[#F4F6F9] text-xs flex flex-wrap items-center justify-between gap-2">
          <span className="font-medium text-[#162638]">
            {record.eligibility.active_config_eligible
              ? `Eligible for ${record.feature_config_id.toUpperCase()} Training Cohort`
              : `Ineligible (${record.eligibility.exclusion_reason || 'Incomplete features'})`}
          </span>
          <span className="text-[#64748B]">
            Token confidence:{' '}
            <strong className="text-[#162638]">
              {features.confidence_available ? 'Available' : 'Unavailable (Not Fabricated)'}
            </strong>
          </span>
        </div>

        {/* Preserved Response Text */}
        <div>
          <div className="text-xs font-medium text-[#64748B] mb-1">Original Response Text</div>
          <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] text-xs text-[#162638] leading-relaxed max-h-32 overflow-y-auto">
            {units.map((u) => u.text).join(' ') || record.response_text_preview}
          </div>
        </div>

        {/* Observable Trajectory Plot */}
        <div className="bg-[#FFFFFF] border border-[#DCE2E8] rounded p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div className="text-xs font-semibold text-[#162638]">
              Standardized Cross-Signal Trajectory &amp; Composite Divergence
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#64748B]">
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-[#244E7A] inline-block" />
                <span>Meaning (U_S)</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-[#328467] inline-block" />
                <span>Structure (U_T)</span>
              </span>
              {features.confidence_available ? (
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-0.5 bg-[#64748B] inline-block" />
                  <span>Confidence (U_C)</span>
                </span>
              ) : (
                <span>Confidence: Unavailable</span>
              )}
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-[#162638] inline-block" />
                <span>Composite (R_comp)</span>
              </span>
            </div>
          </div>

          {dynamics.length > 0 ? (
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-44 bg-[#FFFFFF]">
              <line
                x1={padL}
                y1={zeroY}
                x2={width - padR}
                y2={zeroY}
                stroke="#94A3B8"
                strokeDasharray="4 4"
                strokeWidth="1"
              />
              <text
                x={6}
                y={zeroY + 3}
                fill="#64748B"
                fontSize="9"
                fontFamily="Arial, Helvetica, sans-serif"
              >
                0.0
              </text>

              {pathUS && <path d={pathUS} fill="none" stroke="#244E7A" strokeWidth="2" />}
              {pathUT && <path d={pathUT} fill="none" stroke="#328467" strokeWidth="2" />}
              {pathUC && <path d={pathUC} fill="none" stroke="#64748B" strokeWidth="1.5" />}
              {pathRC && (
                <path
                  d={pathRC}
                  fill="none"
                  stroke="#162638"
                  strokeWidth="2"
                  strokeDasharray="3 2"
                />
              )}

              {dynamics.map((d, idx) => {
                const cx = getX(idx);
                return (
                  <g key={d.unit_index}>
                    <text
                      x={cx}
                      y={height - 8}
                      textAnchor="middle"
                      fill="#64748B"
                      fontSize="9"
                      fontFamily="Arial, Helvetica, sans-serif"
                    >
                      t={d.unit_index}
                    </text>
                    {d.U_semantic !== null && (
                      <circle cx={cx} cy={getY(d.U_semantic)} r="3.5" fill="#244E7A" />
                    )}
                    {d.U_structural !== null && (
                      <circle cx={cx} cy={getY(d.U_structural)} r="3.5" fill="#328467" />
                    )}
                    {d.U_confidence !== null && (
                      <circle cx={cx} cy={getY(d.U_confidence)} r="3" fill="#64748B" />
                    )}
                    {d.R_composite !== null && (
                      <circle cx={cx} cy={getY(d.R_composite)} r="3.5" fill="#162638" />
                    )}
                  </g>
                );
              })}
            </svg>
          ) : (
            <div className="text-xs text-[#64748B] py-4 text-center">
              No unit dynamics available to plot.
            </div>
          )}
        </div>

        {/* Unit-by-Unit Table */}
        <div className="overflow-x-auto border border-[#DCE2E8] rounded">
          <table className="w-full text-left text-[11px] font-mono tabular-nums">
            <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
              <tr>
                <th className="px-3 py-2">Unit</th>
                <th className="px-3 py-2">Raw S_t</th>
                <th className="px-3 py-2">Raw C_t</th>
                <th className="px-3 py-2">Raw T_t</th>
                <th className="px-3 py-2">U_S</th>
                <th className="px-3 py-2">U_C</th>
                <th className="px-3 py-2">U_T</th>
                <th className="px-3 py-2">R_val</th>
                <th className="px-3 py-2">R_dir</th>
                <th className="px-3 py-2">R_comp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
              {dynamics.map((d) => (
                <tr key={d.unit_index}>
                  <td className="px-3 py-1.5 font-medium">t={d.unit_index}</td>
                  <td className="px-3 py-1.5">
                    {d.raw_semantic !== null ? d.raw_semantic.toFixed(4) : 'null'}
                  </td>
                  <td className="px-3 py-1.5">
                    {d.raw_confidence !== null ? d.raw_confidence.toFixed(4) : 'UNAVAIL'}
                  </td>
                  <td className="px-3 py-1.5">
                    {d.raw_structural !== null ? d.raw_structural.toFixed(4) : 'null'}
                  </td>
                  <td className="px-3 py-1.5">
                    {d.U_semantic !== null ? d.U_semantic.toFixed(3) : 'null'}
                  </td>
                  <td className="px-3 py-1.5">
                    {d.U_confidence !== null ? d.U_confidence.toFixed(3) : 'null'}
                  </td>
                  <td className="px-3 py-1.5">
                    {d.U_structural !== null ? d.U_structural.toFixed(3) : 'null'}
                  </td>
                  <td className="px-3 py-1.5">
                    {d.R_mismatch !== null ? d.R_mismatch.toFixed(4) : 'null'}
                  </td>
                  <td className="px-3 py-1.5">
                    {d.R_directional_conflict !== null
                      ? d.R_directional_conflict.toFixed(2)
                      : 'null'}
                  </td>
                  <td className="px-3 py-1.5 font-medium">
                    {d.R_composite !== null ? d.R_composite.toFixed(4) : 'null'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* B & R Predictor Vectors */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-[11px] font-mono tabular-nums">
          <div className="bg-[#F4F6F9] p-3.5 rounded border border-[#DCE2E8]">
            <div className="text-[#162638] font-semibold mb-2">
              Order-Insensitive Marginals (B)
            </div>
            <div className="space-y-1 max-h-48 overflow-y-auto">
              {Object.entries(record.predictors_B).map(([k, v]) => (
                <div key={k} className="flex justify-between">
                  <span className="text-[#64748B]">{k}</span>
                  <span className="text-[#162638]">{v !== null ? v : 'null'}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="bg-[#F4F6F9] p-3.5 rounded border border-[#DCE2E8]">
            <div className="text-[#162638] font-semibold mb-2">
              Order-Sensitive Relational (R, lambda={record.relational_lambda})
            </div>
            <div className="space-y-1 max-h-48 overflow-y-auto">
              {Object.entries(record.predictors_R).map(([k, v]) => (
                <div key={k} className="flex justify-between">
                  <span className="text-[#64748B]">{k}</span>
                  <span className="text-[#162638]">{v !== null ? v : 'null'}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="flex items-center justify-between pt-2 border-t border-[#DCE2E8] text-xs text-[#64748B]">
          <span>Feature inspection only — no hallucination probability is computed here.</span>
          <button
            type="button"
            onClick={onClose}
            className="cs-btn-secondary px-4 py-1.5 text-xs cursor-pointer"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
