"use client";

import { PanelCard } from "@/components/shell/PanelCard";
import type { TransitModelName, TransitVerdict } from "@/lib/types";
import { fmtFixed, fmtMs, fmtPct } from "@/lib/astroPhysics";
import { getDispositionColor } from "./StarCatalogSelector";

const MODEL_ORDER: readonly TransitModelName[] = [
  "PatchTST Transformer",
  "Dual-View 1D-ResNet",
  "BLS + LightGBM Baseline",
];

const MODEL_ROLE: Record<TransitModelName, string> = {
  "PatchTST Transformer": "Sequence transformer · temporal attention",
  "Dual-View 1D-ResNet": "Convolutional baseline · global + local",
  "BLS + LightGBM Baseline": "Offline catalog transit features",
};

export interface ModelVerdictCardProps {
  verdicts: TransitVerdict[];
  trueLabel: string | null;
  isUploadMode: boolean;
  loading: boolean;
}

export function ModelVerdictCard({
  verdicts,
  trueLabel,
  isUploadMode,
  loading,
}: ModelVerdictCardProps) {
  const verdictByModel = new Map<string, TransitVerdict>();
  for (const v of verdicts) {
    verdictByModel.set(v.model, v);
  }

  return (
    <PanelCard
      title="Model verdicts"
      subtitle={
        trueLabel
          ? `Ground-truth disposition: ${trueLabel}`
          : isUploadMode
            ? "Live ONNX CPU inference on uploaded CSV"
            : "Three-model comparison"
      }
      padded={false}
      loading={loading}
      loadingLabel="Loading model verdicts..."
      className="shrink-0"
    >
      <div className="grid grid-cols-1 divide-y divide-[var(--obs-border)] md:grid-cols-3 md:divide-x md:divide-y-0">
        {MODEL_ORDER.map((modelName) => {
          const verdict = verdictByModel.get(modelName);
          if (!verdict) {
            return (
              <div
                key={modelName}
                className="flex min-w-0 flex-col justify-between gap-3 bg-[var(--obs-void)] p-3.5"
              >
                <div>
                  <h3 className="text-[14px] font-medium text-[var(--p-muted)]">
                    {modelName}
                  </h3>
                  <p className="mt-0.5 text-[12px] text-[var(--p-muted)]">
                    {MODEL_ROLE[modelName]}
                  </p>
                </div>
                <p className="py-3 text-[13px] leading-5 text-[var(--p-muted)]">
                  Catalog baseline only (offline LightGBM). Live CSV uploads run PatchTST and Dual-View 1D-ResNet on ONNX Runtime CPU.
                </p>
                <div className="flex items-center justify-between border-t border-[var(--obs-border)] pt-2 text-[12px] text-[var(--p-muted)]">
                  <span>Epistemic ±σ</span>
                  <span className="telemetry">offline</span>
                </div>
              </div>
            );
          }

          const predColor = getDispositionColor(verdict.predicted_label);
          const matchesTrue =
            trueLabel !== null &&
            verdict.predicted_label.trim().toLowerCase() ===
              trueLabel.trim().toLowerCase();

          return (
            <div key={modelName} className="flex min-w-0 flex-col gap-3 p-3.5">
              <div className="min-w-0">
                <div className="flex items-start justify-between gap-2">
                  <h3 className="text-[14px] font-medium leading-5 text-[var(--p-ink)]">
                    {verdict.model}
                  </h3>
                  {trueLabel !== null ? (
                    <span
                      className="shrink-0 text-[11px]"
                      style={{
                        color: matchesTrue ? "#34D399" : "#FB7185",
                      }}
                    >
                      {matchesTrue ? "Matches label" : "Differs"}
                    </span>
                  ) : null}
                </div>
                <p className="mt-0.5 text-[12px] text-[var(--p-muted)]">
                  {MODEL_ROLE[modelName]}
                </p>
              </div>

              <div className="flex items-center gap-2 border-y border-[var(--obs-border)] py-2">
                <span
                  aria-hidden="true"
                  className="h-2.5 w-2.5 shrink-0 rounded-full"
                  style={{ backgroundColor: predColor }}
                />
                <span className="truncate text-[13px] font-medium text-[var(--p-ink)]">
                  {verdict.predicted_label}
                </span>
              </div>

              <div className="flex flex-col gap-2">
                {verdict.probabilities.map((item) => {
                  const barColor = getDispositionColor(item.label);
                  const pctWidth = Math.max(
                    0,
                    Math.min(100, (Number.isFinite(item.prob) ? item.prob : 0) * 100),
                  );
                  return (
                    <div key={`${modelName}-${item.class_id}`} className="flex flex-col gap-1">
                      <div className="flex items-center justify-between gap-2 text-[12px]">
                        <span className="truncate text-[var(--p-muted)]">
                          {item.label}
                        </span>
                        <span className="telemetry shrink-0 text-[var(--p-ink)]">
                          {fmtPct(item.prob, 1, true)}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-[1px] bg-[var(--obs-void)]">
                        <div
                          className="h-full rounded-[1px] transition-[width] duration-[200ms] ease-[var(--ease-out)]"
                          style={{
                            width: `${pctWidth.toFixed(1)}%`,
                            backgroundColor: barColor,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="mt-auto flex items-center justify-between gap-3 border-t border-[var(--obs-border)] pt-2 text-[12px]">
                <div className="flex items-center gap-1.5 text-[var(--p-muted)]">
                  <span>±σ</span>
                  <span className="telemetry text-[var(--p-ink)]">
                    {verdict.epistemic_std !== null
                      ? fmtFixed(verdict.epistemic_std, 4)
                      : "n/a"}
                  </span>
                </div>
                <div className="flex items-center gap-1.5 text-[var(--p-muted)]">
                  <span>Latency</span>
                  <span className="telemetry text-[var(--p-ink)]">
                    {verdict.latency_ms !== null ? fmtMs(verdict.latency_ms, 1) : "catalog"}
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </PanelCard>
  );
}
