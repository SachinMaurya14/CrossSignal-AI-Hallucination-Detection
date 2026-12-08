/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Methodology View — Formal academic explanation of CrossSignal, pipeline diagram, and limitations.
 */

import React from 'react';

export function MethodologyView() {
  return (
    <div className="space-y-6 min-w-0">
      <section className="cs-card p-4 sm:p-6 min-w-0">
        <div className="text-xs font-medium text-[#64748B] mb-1">Academic Reference</div>
        <h2 className="text-lg sm:text-xl font-semibold text-[#162638] break-words">
          Cross-Signal Temporal Relations for Single-Pass Hallucination Detection in Frozen Large
          Language Models
        </h2>
        <p className="text-sm text-[#64748B] mt-2 leading-relaxed">
          This study investigates whether temporal relationships across sentence-level uncertainty
          and text signals add predictive value for hallucination detection beyond summary statistics
          that ignore sentence order.
        </p>
      </section>

      {/* Clean Responsive Architecture Diagram (vertical on mobile, horizontal on desktop) */}
      <section className="cs-card p-5 sm:p-6">
        <h3 className="text-sm font-semibold text-[#162638] mb-4">System Architecture</h3>

        {(() => {
          const steps = [
            { label: '1. Single-Pass Text', sub: 'Frozen LLM or Benchmark' },
            { label: '2. Segmentation', sub: 'Sentences t = 1..T' },
            { label: '3. Signal Extraction', sub: 'Meaning S_t, Structure T_t' },
            { label: '4. Feature Sets', sub: 'Marginal B vs Relational R' },
            { label: '5. Detector', sub: 'L2 Logistic Risk Score' },
          ];
          return (
            <>
              {/* Mobile Vertical Pipeline */}
              <div className="flex flex-col items-stretch md:hidden">
                {steps.map((box, idx) => (
                  <React.Fragment key={box.label}>
                    <div className="p-3 bg-[#FFFFFF] border border-[#DCE2E8] rounded text-center">
                      <div className="text-xs font-semibold text-[#162638]">{box.label}</div>
                      <div className="text-[11px] text-[#64748B] mt-0.5">{box.sub}</div>
                    </div>
                    {idx < steps.length - 1 && (
                      <div className="flex justify-center py-1" aria-hidden="true">
                        <div className="w-0.5 h-4 bg-[#244E7A]" />
                      </div>
                    )}
                  </React.Fragment>
                ))}
              </div>

              {/* Desktop Horizontal Pipeline */}
              <div className="hidden md:grid md:grid-cols-5 gap-3 items-stretch">
                {steps.map((box) => (
                  <div
                    key={box.label}
                    className="p-3.5 bg-[#FFFFFF] border border-[#DCE2E8] rounded flex flex-col justify-center text-center"
                  >
                    <div className="text-xs font-semibold text-[#162638]">{box.label}</div>
                    <div className="text-[11px] text-[#64748B] mt-1">{box.sub}</div>
                  </div>
                ))}
              </div>
            </>
          );
        })()}
      </section>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <section className="cs-card p-5 space-y-2">
          <h3 className="text-sm font-semibold text-[#162638]">1. Research Problem</h3>
          <p className="text-xs text-[#64748B] leading-relaxed">
            Sampling a language model multiple times to check consistency increases latency and cost.
            Single-pass detectors typically pool response-level averages (order-insensitive marginal
            summaries), discarding how meaning and structure shift relative to one another across
            sentences.
          </p>
        </section>

        <section className="cs-card p-5 space-y-2">
          <h3 className="text-sm font-semibold text-[#162638]">2. Proposed Approach</h3>
          <p className="text-xs text-[#64748B] leading-relaxed">
            CrossSignal tests whether conditional mutual information{' '}
            <span className="font-mono text-[#162638]">I(H; R | B) &gt; 0</span> holds, where H is
            the hallucination label, B contains marginal summaries, and R captures cross-signal
            mismatch and directional conflict across adjacent sentences.
          </p>
        </section>

        <section className="cs-card p-5 space-y-2">
          <h3 className="text-sm font-semibold text-[#162638]">3. Signal Extraction</h3>
          <p className="text-xs text-[#64748B] leading-relaxed">
            Each response is split deterministically into sentences. Meaning shift (cosine distance
            between consecutive sentence embeddings) and text structure (word counts, length,
            formatting features) are extracted. Token confidence is included only when genuine token
            log-probabilities are provided by the API.
          </p>
        </section>

        <section className="cs-card p-5 space-y-2">
          <h3 className="text-sm font-semibold text-[#162638]">4. Relational Mathematics</h3>
          <p className="text-xs text-[#64748B] leading-relaxed">
            Signals are standardized within a response using median and median absolute deviation
            (MAD) so different units become comparable. Pairwise mismatch and directional conflict
            quantify whether meaning and structure move out of step across transitions.
          </p>
        </section>

        <section className="cs-card p-5 space-y-2">
          <h3 className="text-sm font-semibold text-[#162638]">5. Machine Learning Detector</h3>
          <p className="text-xs text-[#64748B] leading-relaxed">
            Regularized logistic regression models compare marginal features alone (M4),
            relational features alone (M5), and combined features (M6, plus Platt-calibrated M7) on
            strictly paired, group-disjoint train and validation cohorts.
          </p>
        </section>

        <section className="cs-card p-5 space-y-2">
          <h3 className="text-sm font-semibold text-[#162638]">6. Experimental Evaluation</h3>
          <p className="text-xs text-[#64748B] leading-relaxed">
            All responses belonging to the same prompt are assigned to the same split to prevent
            group leakage. Preprocessing and regularization selection are restricted to development
            data, keeping the held-out test split isolated.
          </p>
        </section>
      </div>

      <section className="cs-card p-5 space-y-3">
        <h3 className="text-sm font-semibold text-[#162638]">7. Limitations &amp; Scope</h3>
        <ul className="space-y-1.5 text-xs text-[#64748B] list-disc list-inside leading-relaxed">
          <li>
            <strong className="text-[#162638]">Meaning and text structure configuration (ST):</strong>{' '}
            Because currently verified Gemini endpoints do not return chosen-token log-probabilities,
            operational evaluation covers the two-signal ST configuration; the three-signal SCT
            hypothesis remains unvalidated here.
          </li>
          <li>
            <strong className="text-[#162638]">No signal fabrication:</strong> Missing token
            confidence, single-sentence transitions, and constant-scale responses are marked
            unavailable rather than filled with default values.
          </li>
          <li>
            <strong className="text-[#162638]">Not factual verification:</strong> Estimated risk is
            a statistical indicator derived from response dynamics, not proof that a statement is
            factually true or false.
          </li>
        </ul>

        <details className="pt-2 border-t border-[#DCE2E8] min-w-0">
          <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
            Technical Details &amp; Mathematical Assumptions
          </summary>
          <div className="mt-3 space-y-2 text-xs text-[#64748B] leading-relaxed font-mono bg-[#F4F6F9] p-3.5 rounded border border-[#DCE2E8] overflow-x-auto break-words">
            <div>
              Normalization: U_t^X = (X_t - median(X)) / (1.4826 * MAD(X)), defined when MAD(X) &gt; 0
              and n_valid &ge; 2.
            </div>
            <div>
              Pairwise mismatch (R-V1): R_val(t) = |U_S(t) - U_T(t)| / (|U_S(t)| + |U_T(t)| + eps).
            </div>
            <div>
              Directional conflict: R_dir(t) = indicator that sign(U_S(t) - U_S(t-1)) != sign(U_T(t) - U_T(t-1)).
            </div>
            <div>
              Composite score: R_t = R_val(t) + lambda * R_dir(t), requiring O(T log T) time and O(T)
              response memory.
            </div>
          </div>
        </details>
      </section>
    </div>
  );
}
