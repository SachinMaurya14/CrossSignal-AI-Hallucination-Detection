/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Overview Page — Clean academic summary and direct entry into hallucination detection.
 */

import React from 'react';
import type { NavTab, ResearchResultsSummaryResponse } from '../../types/ui.ts';

interface OverviewViewProps {
  summary: ResearchResultsSummaryResponse | null;
  isLoading: boolean;
  onNavigate: (tab: NavTab) => void;
}

export function OverviewView({ summary, isLoading, onNavigate }: OverviewViewProps) {
  const counts = summary?.overview_counts;

  return (
    <div className="space-y-6">
      {/* Main Introduction Panel */}
      <section className="cs-card p-6 sm:p-8">
        <div className="max-w-3xl">
          <div className="text-xs font-medium text-[#64748B] mb-1">CrossSignal</div>
          <h1 className="text-2xl font-semibold text-[#162638] tracking-normal">
            AI Hallucination Detection
          </h1>
          <p className="text-sm text-[#64748B] mt-2 leading-relaxed">
            Evaluate whether an AI-generated response shows signs of hallucination using signals
            extracted from a single generation pass, without multi-sample re-prompting.
          </p>
          <div className="mt-5 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('detect')}
              className="cs-btn-primary px-5 py-2.5 text-sm cursor-pointer"
            >
              Analyse a response
            </button>
            <button
              type="button"
              onClick={() => onNavigate('results')}
              className="cs-btn-secondary px-4 py-2.5 text-sm cursor-pointer"
            >
              View research findings
            </button>
          </div>
        </div>
      </section>

      {/* Three Real Backend Summary Counts */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="cs-card p-5">
          <div className="text-xs font-medium text-[#64748B]">
            Available benchmark responses
          </div>
          <div className="text-2xl font-semibold text-[#162638] tabular-nums mt-1.5">
            {isLoading || !counts ? '—' : counts.total_benchmark_responses.toLocaleString()}
          </div>
          <p className="text-xs text-[#64748B] mt-1.5 tabular-nums">
            {counts
              ? `${counts.extracted_benchmark_responses.toLocaleString()} responses extracted with persisted signals`
              : 'Loading dataset inventory'}
          </p>
        </div>

        <div className="cs-card p-5">
          <div className="text-xs font-medium text-[#64748B]">Trained detectors</div>
          <div className="text-2xl font-semibold text-[#162638] tabular-nums mt-1.5">
            {isLoading || !counts ? '—' : counts.trained_detectors_count}
          </div>
          <p className="text-xs text-[#64748B] mt-1.5">
            Logistic regression detectors trained on benchmark cohorts
          </p>
        </div>

        <div className="cs-card p-5">
          <div className="text-xs font-medium text-[#64748B]">
            Supported analysis configurations
          </div>
          <div className="text-2xl font-semibold text-[#162638] tabular-nums mt-1.5">
            {isLoading || !counts ? '—' : counts.supported_configs.length}
          </div>
          <p className="text-xs text-[#64748B] mt-1.5">
            {counts?.sct_logprobs_supported
              ? 'Meaning and text structure (ST) + Token confidence (SCT)'
              : 'Meaning and text structure analysis (ST); token confidence unavailable'}
          </p>
        </div>
      </section>

      {/* Simple Three-Step Workflow */}
      <section className="cs-card p-6">
        <h2 className="text-base font-semibold text-[#162638] mb-4">How It Works</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="border-t border-[#DCE2E8] pt-3">
            <div className="text-xs font-semibold text-[#244E7A] mb-1">1. Enter a response</div>
            <p className="text-xs text-[#64748B] leading-relaxed">
              Submit a question for one AI answer, paste existing AI text, or load a cached
              benchmark sample.
            </p>
          </div>
          <div className="border-t border-[#DCE2E8] pt-3">
            <div className="text-xs font-semibold text-[#244E7A] mb-1">2. Analyse signals</div>
            <p className="text-xs text-[#64748B] leading-relaxed">
              CrossSignal measures sentence-to-sentence meaning shifts, structural patterns, and
              cross-signal relationships.
            </p>
          </div>
          <div className="border-t border-[#DCE2E8] pt-3">
            <div className="text-xs font-semibold text-[#244E7A] mb-1">3. View estimated risk</div>
            <p className="text-xs text-[#64748B] leading-relaxed">
              Inspect the estimated hallucination risk relative to the model&apos;s threshold,
              along with sentence trajectories.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
