/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Signal Analysis View — Interactive sentence-linked SVG trajectory charts and sentence inspector.
 * Strictly plots real computed observations and marks unavailable confidence without fabrication.
 */

import React, { useEffect, useState } from 'react';
import type { FeatureExtractionOutput } from '../../server/features.ts';
import type { SignalExtractionResult } from '../../server/types.ts';
import type { NavTab } from '../../types/ui.ts';

interface SignalAnalysisViewProps {
  extractionResult: SignalExtractionResult | null;
  featuresResult: FeatureExtractionOutput | null;
  onNavigate: (tab: NavTab) => void;
}

const UNUSUAL_PATTERN_THRESHOLD = 1.5;

function buildLinePath(
  points: Array<{ idx: number; val: number | null }>,
  getX: (i: number) => number,
  getY: (v: number) => number
): string {
  let d = '';
  let active = false;
  for (const pt of points) {
    if (pt.val === null || !Number.isFinite(pt.val)) {
      active = false;
      continue;
    }
    const x = getX(pt.idx).toFixed(1);
    const y = getY(pt.val).toFixed(1);
    d += active ? ` L ${x} ${y}` : ` M ${x} ${y}`;
    active = true;
  }
  return d.trim();
}

export function SignalAnalysisView({
  extractionResult,
  featuresResult,
  onNavigate,
}: SignalAnalysisViewProps) {
  const [selectedUnitIndex, setSelectedUnitIndex] = useState<number>(0);

  useEffect(() => {
    setSelectedUnitIndex(0);
  }, [extractionResult?.sample_id]);

  if (!extractionResult || !featuresResult) {
    return (
      <section className="cs-card p-8 text-center space-y-3">
        <h2 className="text-base font-semibold text-[#162638]">No Signal Analysis Loaded</h2>
        <p className="text-xs text-[#64748B] max-w-md mx-auto">
          Analyse a response or load an offline benchmark sample first to inspect sentence-level
          meaning changes, text structure, and signal relationships.
        </p>
        <div>
          <button
            type="button"
            onClick={() => onNavigate('detect')}
            className="cs-btn-primary px-4 py-2 text-xs cursor-pointer"
          >
            Go to Detect Hallucination
          </button>
        </div>
      </section>
    );
  }

  const dynamics = featuresResult.unit_dynamics || [];
  const units = extractionResult.units || [];

  const uValues: number[] = [];
  for (const d of dynamics) {
    if (d.U_semantic !== null) uValues.push(d.U_semantic);
    if (d.U_structural !== null) uValues.push(d.U_structural);
    if (d.U_confidence !== null) uValues.push(d.U_confidence);
  }
  const uMin = uValues.length > 0 ? Math.min(-1.5, ...uValues) : -2;
  const uMax = uValues.length > 0 ? Math.max(1.5, ...uValues) : 2;
  const uSpan = Math.max(uMax - uMin, 1e-3);

  const rValues = dynamics
    .map((d) => d.R_composite)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const rMax = rValues.length > 0 ? Math.max(2.0, ...rValues) : 2.0;

  const width = 620;
  const height = 215;
  const padL = 44;
  const padR = 20;
  const padT = 18;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const getX = (idx: number) =>
    dynamics.length <= 1 ? padL + plotW / 2 : padL + (idx / (dynamics.length - 1)) * plotW;
  const getUY = (val: number) => padT + plotH - ((val - uMin) / uSpan) * plotH;
  const getRY = (val: number) => padT + plotH - (val / Math.max(rMax, 1e-3)) * plotH;

  const pathMeaning = buildLinePath(
    dynamics.map((d, i) => ({ idx: i, val: d.U_semantic })),
    getX,
    getUY
  );
  const pathStructure = buildLinePath(
    dynamics.map((d, i) => ({ idx: i, val: d.U_structural })),
    getX,
    getUY
  );
  const pathConfidence = buildLinePath(
    dynamics.map((d, i) => ({ idx: i, val: d.U_confidence })),
    getX,
    getUY
  );
  const pathRelations = buildLinePath(
    dynamics.map((d, i) => ({ idx: i, val: d.R_composite })),
    getX,
    getRY
  );

  const safeIdx = selectedUnitIndex < units.length ? selectedUnitIndex : 0;
  const activeUnit = units[safeIdx] || units[0];
  const activeDyn = dynamics.find((d) => d.unit_index === activeUnit?.unit_index) || dynamics[0];
  const unusualCount = rValues.filter((v) => v >= UNUSUAL_PATTERN_THRESHOLD).length;

  const axisTickStep = dynamics.length > 14 ? Math.ceil(dynamics.length / 10) : 1;
  const shouldShowAxisTick = (idx: number): boolean => {
    if (dynamics.length <= 14) return true;
    if (idx === safeIdx) return true;
    if (Math.abs(idx - safeIdx) === 1) return false;
    if (idx === 0 || idx === dynamics.length - 1) return true;
    return idx % axisTickStep === 0;
  };

  return (
    <div className="space-y-6 min-w-0">
      {/* Header Summary Strip */}
      <section className="cs-card p-5 flex flex-wrap items-center justify-between gap-4 min-w-0">
        <div>
          <h2 className="text-base font-semibold text-[#162638]">Signal Analysis</h2>
          <p className="text-xs text-[#64748B] mt-0.5">
            {featuresResult.config_id === 'sct'
              ? 'Meaning, text structure, and token confidence analysis across sentences'
              : 'Meaning changes and text structure analysis across sentences'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-5 text-xs tabular-nums">
          <div>
            <span className="text-[#64748B] block">Sentences analysed</span>
            <span className="font-semibold text-[#162638]">{extractionResult.unit_count}</span>
          </div>
          <div>
            <span className="text-[#64748B] block">Token confidence</span>
            <span className="font-semibold text-[#162638]">
              {featuresResult.confidence_available ? 'Available' : 'Unavailable'}
            </span>
          </div>
          <div>
            <span className="text-[#64748B] block">Signal relationships</span>
            <span className="font-semibold text-[#162638]">
              {featuresResult.R.relational_available ? 'Computed' : 'Unavailable'}
            </span>
          </div>
        </div>
      </section>

      {/* Interactive Two-Column Trajectory Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 min-w-0">
        {/* Chart 1: Meaning changes & Text structure */}
        <section className="cs-card p-5 space-y-3 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#162638]">
                Meaning changes &amp; Text structure
              </h3>
              <p className="text-xs text-[#64748B]">
                Click any sentence point (S1..S{dynamics.length}) to inspect it below
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#64748B]">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-[#244E7A] inline-block" />
                <span>Meaning changes</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-[#328467] inline-block" />
                <span>Text structure</span>
              </span>
              {featuresResult.confidence_available && (
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 bg-[#162638] inline-block" />
                  <span>Token confidence</span>
                </span>
              )}
            </div>
          </div>

          {uValues.length > 0 ? (
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-48 bg-[#FFFFFF]">
              {[uMin, 0, uMax].map((tick, idx) => {
                const y = getUY(tick);
                return (
                  <g key={idx}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={width - padR}
                      y2={y}
                      stroke={tick === 0 ? '#94A3B8' : '#DCE2E8'}
                      strokeDasharray={tick === 0 ? '4 4' : undefined}
                      strokeWidth={1}
                    />
                    <text
                      x={padL - 6}
                      y={y + 3}
                      textAnchor="end"
                      fill="#64748B"
                      fontSize="10"
                      fontFamily="Arial, Helvetica, sans-serif"
                    >
                      {tick.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {/* Selected sentence guide line */}
              {dynamics[safeIdx] && (
                <line
                  x1={getX(safeIdx)}
                  y1={padT}
                  x2={getX(safeIdx)}
                  y2={padT + plotH}
                  stroke="#244E7A"
                  strokeOpacity={0.3}
                  strokeDasharray="3 3"
                  strokeWidth={1.5}
                />
              )}

              {pathMeaning && <path d={pathMeaning} fill="none" stroke="#244E7A" strokeWidth="2" />}
              {pathStructure && (
                <path d={pathStructure} fill="none" stroke="#328467" strokeWidth="2" />
              )}
              {pathConfidence && (
                <path
                  d={pathConfidence}
                  fill="none"
                  stroke="#162638"
                  strokeWidth="1.5"
                  strokeDasharray="4 2"
                />
              )}

              {dynamics.map((d, idx) => {
                const cx = getX(idx);
                const isSelected = idx === safeIdx;
                return (
                  <g
                    key={d.unit_index}
                    onClick={() => setSelectedUnitIndex(idx)}
                    className="cursor-pointer"
                  >
                    <rect
                      x={cx - 14}
                      y={padT}
                      width={28}
                      height={plotH + padB}
                      fill="transparent"
                    />
                    {shouldShowAxisTick(idx) && (
                      <text
                        x={cx}
                        y={height - 8}
                        textAnchor="middle"
                        fill={isSelected ? '#162638' : '#64748B'}
                        fontWeight={isSelected ? '700' : '400'}
                        fontSize="10"
                        fontFamily="Arial, Helvetica, sans-serif"
                      >
                        S{d.unit_index + 1}
                      </text>
                    )}
                    {d.U_semantic !== null && (
                      <>
                        {isSelected && (
                          <circle
                            cx={cx}
                            cy={getUY(d.U_semantic)}
                            r="6.5"
                            fill="none"
                            stroke="#244E7A"
                            strokeWidth="1.5"
                          />
                        )}
                        <circle cx={cx} cy={getUY(d.U_semantic)} r="3.5" fill="#244E7A" />
                      </>
                    )}
                    {d.U_structural !== null && (
                      <>
                        {isSelected && (
                          <circle
                            cx={cx}
                            cy={getUY(d.U_structural)}
                            r="6.5"
                            fill="none"
                            stroke="#328467"
                            strokeWidth="1.5"
                          />
                        )}
                        <circle cx={cx} cy={getUY(d.U_structural)} r="3.5" fill="#328467" />
                      </>
                    )}
                    {d.U_confidence !== null && (
                      <circle cx={cx} cy={getUY(d.U_confidence)} r="3" fill="#162638" />
                    )}
                  </g>
                );
              })}
            </svg>
          ) : (
            <div className="p-6 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-xs text-[#64748B] text-center">
              Standardized trajectories require at least three sentences with signal variation.
            </div>
          )}
        </section>

        {/* Chart 2: Signal relationships & Unusual signal pattern markers */}
        <section className="cs-card p-5 space-y-3 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#162638]">Signal relationships</h3>
              <p className="text-xs text-[#64748B]">
                Cross-signal divergence across sentence transitions (not proof of factual error)
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#64748B]">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-[#162638] inline-block" />
                <span>Divergence</span>
              </span>
              {unusualCount > 0 && (
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-[#B45309] inline-block" />
                  <span>Unusual signal pattern</span>
                </span>
              )}
            </div>
          </div>

          {rValues.length > 0 ? (
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-48 bg-[#FFFFFF]">
              {[0, rMax / 2, rMax].map((tick, idx) => {
                const y = getRY(tick);
                return (
                  <g key={idx}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={width - padR}
                      y2={y}
                      stroke="#DCE2E8"
                      strokeWidth={1}
                    />
                    <text
                      x={padL - 6}
                      y={y + 3}
                      textAnchor="end"
                      fill="#64748B"
                      fontSize="10"
                      fontFamily="Arial, Helvetica, sans-serif"
                    >
                      {tick.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {/* Threshold reference line for unusual signal pattern */}
              <line
                x1={padL}
                y1={getRY(UNUSUAL_PATTERN_THRESHOLD)}
                x2={width - padR}
                y2={getRY(UNUSUAL_PATTERN_THRESHOLD)}
                stroke="#B45309"
                strokeOpacity={0.35}
                strokeDasharray="4 4"
                strokeWidth={1}
              />

              {/* Selected sentence guide line */}
              {dynamics[safeIdx] && (
                <line
                  x1={getX(safeIdx)}
                  y1={padT}
                  x2={getX(safeIdx)}
                  y2={padT + plotH}
                  stroke="#244E7A"
                  strokeOpacity={0.3}
                  strokeDasharray="3 3"
                  strokeWidth={1.5}
                />
              )}

              {pathRelations && (
                <path d={pathRelations} fill="none" stroke="#162638" strokeWidth="2" />
              )}

              {dynamics.map((d, idx) => {
                const cx = getX(idx);
                const isSelected = idx === safeIdx;
                const isUnusual =
                  d.R_composite !== null && d.R_composite >= UNUSUAL_PATTERN_THRESHOLD;
                return (
                  <g
                    key={d.unit_index}
                    onClick={() => setSelectedUnitIndex(idx)}
                    className="cursor-pointer"
                  >
                    <rect
                      x={cx - 14}
                      y={padT}
                      width={28}
                      height={plotH + padB}
                      fill="transparent"
                    />
                    {shouldShowAxisTick(idx) && (
                      <text
                        x={cx}
                        y={height - 8}
                        textAnchor="middle"
                        fill={isSelected ? '#162638' : '#64748B'}
                        fontWeight={isSelected ? '700' : '400'}
                        fontSize="10"
                        fontFamily="Arial, Helvetica, sans-serif"
                      >
                        S{d.unit_index + 1}
                      </text>
                    )}
                    {d.R_composite !== null && (
                      <>
                        {isSelected && (
                          <circle
                            cx={cx}
                            cy={getRY(d.R_composite)}
                            r="7"
                            fill="none"
                            stroke="#244E7A"
                            strokeWidth="1.5"
                          />
                        )}
                        <circle
                          cx={cx}
                          cy={getRY(d.R_composite)}
                          r={isUnusual ? '4.5' : '3.5'}
                          fill={isUnusual ? '#B45309' : '#162638'}
                        />
                      </>
                    )}
                  </g>
                );
              })}
            </svg>
          ) : (
            <div className="p-6 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-xs text-[#64748B] text-center">
              Cross-signal relationships are undefined for responses with fewer than three
              sentences or zero signal variation.
            </div>
          )}

          {!featuresResult.confidence_available && (
            <div className="p-3 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-xs text-[#64748B]">
              <strong className="text-[#162638]">Token confidence: Unavailable.</strong> Token
              log-probabilities were not provided for this response and are never simulated.
            </div>
          )}
        </section>
      </div>

      {/* Sentence-by-Sentence Inspector */}
      <section className="cs-card p-5 space-y-4 min-w-0">
        <div>
          <h3 className="text-sm font-semibold text-[#162638]">Sentence Inspector</h3>
          <p className="text-xs text-[#64748B] mt-0.5">
            Select a sentence below or click a point in the charts above. Signal patterns highlight
            statistical changes and are not proof of factual errors.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 min-w-0">
          <div className="lg:col-span-7 space-y-2 min-w-0">
            {units.map((u, idx) => {
              const d = dynamics.find((x) => x.unit_index === u.unit_index);
              const selected = idx === safeIdx;
              const isUnusual =
                d?.R_composite !== null &&
                d?.R_composite !== undefined &&
                d.R_composite >= UNUSUAL_PATTERN_THRESHOLD;
              return (
                <button
                  key={u.unit_index}
                  type="button"
                  onClick={() => setSelectedUnitIndex(idx)}
                  className={`w-full text-left p-3 rounded border cursor-pointer min-w-0 ${
                    selected
                      ? 'bg-[#F4F6F9] border-[#244E7A]'
                      : 'bg-[#FFFFFF] border-[#DCE2E8] hover:bg-[#F4F6F9]'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-1">
                    <span className="font-semibold text-[#162638]">Sentence {u.unit_index + 1}</span>
                    <span className="text-[#64748B] tabular-nums">
                      {u.structural ? `${u.structural.word_count} words` : ''}
                      {d?.R_composite !== null && d?.R_composite !== undefined
                        ? ` | Divergence ${d.R_composite.toFixed(2)}`
                        : ''}
                      {isUnusual ? ' — Unusual signal pattern' : ''}
                    </span>
                  </div>
                  <p className="text-xs text-[#162638] leading-relaxed break-words">{u.text}</p>
                </button>
              );
            })}
          </div>

          {activeUnit && activeDyn && (
            <div className="lg:col-span-5 p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded space-y-3 h-fit min-w-0">
              <div>
                <div className="text-xs font-semibold text-[#162638]">
                  Sentence {activeUnit.unit_index + 1} Measurements
                </div>
                <p className="text-xs text-[#64748B] mt-1 italic break-words">
                  &ldquo;{activeUnit.text}&rdquo;
                </p>
              </div>

              {activeDyn.R_composite !== null &&
                activeDyn.R_composite >= UNUSUAL_PATTERN_THRESHOLD && (
                  <div className="p-2.5 bg-[#FFFBEB] border border-[#FDE68A] rounded text-[11px] text-[#78350F]">
                    <strong>Unusual signal pattern:</strong> Meaning shift and text structure
                    diverged here relative to the rest of this answer. This is a statistical pattern,
                    not proof of a factual error.
                  </div>
                )}

              <div className="space-y-2 text-xs tabular-nums">
                <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                  <span className="text-[#64748B]">Meaning shift (from prior sentence)</span>
                  <span className="text-[#162638] font-medium shrink-0">
                    {activeDyn.raw_semantic !== null
                      ? activeDyn.raw_semantic.toFixed(4)
                      : 'N/A (first sentence)'}
                  </span>
                </div>
                <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                  <span className="text-[#64748B]">Text structure index</span>
                  <span className="text-[#162638] font-medium shrink-0">
                    {activeDyn.raw_structural !== null
                      ? activeDyn.raw_structural.toFixed(4)
                      : 'Unavailable'}
                  </span>
                </div>
                <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                  <span className="text-[#64748B]">Token confidence</span>
                  <span className="text-[#162638] font-medium shrink-0">
                    {activeDyn.raw_confidence !== null
                      ? `${(activeDyn.raw_confidence * 100).toFixed(1)}%`
                      : 'Unavailable'}
                  </span>
                </div>
                <div className="flex justify-between gap-2 py-1 border-b border-[#DCE2E8]">
                  <span className="text-[#64748B]">Signal mismatch</span>
                  <span className="text-[#162638] font-medium shrink-0">
                    {activeDyn.R_mismatch !== null ? activeDyn.R_mismatch.toFixed(4) : 'N/A'}
                  </span>
                </div>
                <div className="flex justify-between gap-2 py-1">
                  <span className="text-[#64748B]">Directional relationship</span>
                  <span className="text-[#162638] font-medium shrink-0">
                    {activeDyn.R_directional_conflict !== null
                      ? activeDyn.R_directional_conflict === 1
                        ? 'Opposing shifts'
                        : 'Aligned shifts'
                      : 'N/A'}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Technical Details Drawer */}
        <details className="border-t border-[#DCE2E8] pt-3">
          <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
            Technical Details (Raw Marginal B &amp; Relational R Vectors)
          </summary>
          <div className="mt-3 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
            <div className="p-3 bg-[#F4F6F9] border border-[#DCE2E8] rounded overflow-x-auto">
              <div className="font-semibold text-[#162638] mb-2">
                Marginal Summaries (B)
              </div>
              <div className="space-y-1">
                {Object.entries(featuresResult.B).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-2">
                    <span className="text-[#64748B] truncate">{k}</span>
                    <span className="text-[#162638] shrink-0">{v !== null ? String(v) : 'null'}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="p-3 bg-[#F4F6F9] border border-[#DCE2E8] rounded overflow-x-auto">
              <div className="font-semibold text-[#162638] mb-2">
                Relational Features (R, lambda={featuresResult.relational_lambda})
              </div>
              <div className="space-y-1">
                {Object.entries(featuresResult.R).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-2">
                    <span className="text-[#64748B] truncate">{k}</span>
                    <span className="text-[#162638] shrink-0">{v !== null ? String(v) : 'null'}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </details>
      </section>
    </div>
  );
}
