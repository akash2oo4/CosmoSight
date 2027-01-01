"use client";

import { useState } from "react";
import { PanelCard } from "@/components/shell/PanelCard";
import { useApiQuery } from "@/hooks/useApiQuery";
import { getRetrieval, resolveImageSrc } from "@/lib/api";
import { fmtFixed, fmtMs } from "@/lib/astroPhysics";
import type { RetrievalMode, SpectrumPreview } from "@/lib/types";

export interface CrossModalSearchPanelProps {
  queryObjId: string | null;
  onSelectObject: (objId: string) => void;
}

const MODES: ReadonlyArray<{ id: RetrievalMode; label: string }> = [
  { id: "image-to-spectrum", label: "Image to spectra" },
  { id: "spectrum-to-image", label: "Spectrum to images" },
  { id: "image-to-image", label: "Image to images" },
];

function SpectrumSparkline({ preview }: { preview: SpectrumPreview }) {
  const flux = preview.flux;
  if (!flux || flux.length < 2) {
    return (
      <div className="flex h-7 items-center justify-center rounded-[1px] bg-[var(--obs-void)] text-[10px] text-[var(--p-muted)]">
        No spectrum
      </div>
    );
  }

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < flux.length; i++) {
    const v = flux[i];
    if (!Number.isFinite(v)) continue;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const span = maxV > minV ? maxV - minV : 1;
  const w = 128;
  const h = 28;
  const pts: string[] = [];
  for (let i = 0; i < flux.length; i++) {
    const v = Number.isFinite(flux[i]) ? flux[i] : minV;
    const x = (i / (flux.length - 1)) * w;
    const y = h - 3 - ((v - minV) / span) * (h - 6);
    pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="none"
      className="h-7 w-full rounded-[1px] bg-[var(--obs-void)]"
      aria-hidden="true"
    >
      <polyline
        fill="none"
        stroke="#22D3EE"
        strokeWidth="1.25"
        points={pts.join(" ")}
      />
    </svg>
  );
}

export function CrossModalSearchPanel({
  queryObjId,
  onSelectObject,
}: CrossModalSearchPanelProps) {
  const [mode, setMode] = useState<RetrievalMode>("image-to-spectrum");

  const retrievalQuery = useApiQuery(
    (signal) => getRetrieval(mode, queryObjId ?? "", 8, { signal }),
    [mode, queryObjId],
    { enabled: Boolean(queryObjId) },
  );

  const data = retrievalQuery.data;

  return (
    <PanelCard
      title="Cross-modal search"
      subtitle={
        data
          ? `Top-8 matches · ${fmtMs(data.latency_ms)}`
          : "AstroCLIP shared embedding retrieval"
      }
      loading={retrievalQuery.loading && !data}
      loadingLabel="Querying AstroCLIP index..."
      error={retrievalQuery.error?.message ?? null}
      onRetry={retrievalQuery.reload}
      padded={false}
      className="h-auto lg:h-[clamp(500px,62vh,640px)]"
    >
      <div className="flex h-full min-h-0 flex-col">
        <div className="shrink-0 border-b border-[var(--obs-border)] px-3 py-2">
          <div
            className="obs-seg w-full"
            role="group"
            aria-label="Cross-modal retrieval mode"
          >
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-pressed={mode === m.id}
                onClick={() => setMode(m.id)}
                className="obs-seg__btn flex-1 !px-1.5 !py-1.5 !text-center !text-[12px] !leading-tight !whitespace-normal"
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        {data ? (
          <>
            <div className="flex shrink-0 items-center justify-between gap-2.5 border-b border-[var(--obs-border)] bg-[var(--obs-elevated)] px-3 py-2">
              <div className="flex min-w-0 items-center gap-2.5">
                <img
                  src={resolveImageSrc(data.query_cutout_raw_url)}
                  alt={`Query cutout for ${data.query_obj_id}`}
                  className="h-10 w-10 shrink-0 rounded-[2px] border border-[var(--sci-cyan)] bg-[var(--obs-void)] object-cover"
                />
                <div className="min-w-0">
                  <div className="telemetry truncate text-[12px] font-medium text-[var(--sci-cyan)]">
                    {data.query_obj_id}
                  </div>
                  <div className="truncate text-[12px] text-[var(--p-muted)]">
                    {data.query_morphology_label} ·{" "}
                    <span className="telemetry text-[var(--p-ink)]">
                      z {fmtFixed(data.query_z_true, 4)}
                    </span>
                  </div>
                </div>
              </div>
              <div className="telemetry shrink-0 text-right text-[12px] text-[var(--p-muted)]">
                {fmtMs(data.latency_ms)}
              </div>
            </div>

            <div className="min-h-0 flex-1 overflow-y-auto p-2.5">
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {data.results.map((item) => {
                  const barPct = Math.max(
                    0,
                    Math.min(100, item.cosine_similarity * 100),
                  );
                  return (
                    <button
                      key={`${item.rank}-${item.obj_id}`}
                      type="button"
                      onClick={() => onSelectObject(item.obj_id)}
                      className={`group flex flex-col gap-1.5 rounded-[2px] border p-2 text-left transition-[border-color,background-color] duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                        item.is_exact_match
                          ? "border-[rgba(34,211,238,0.45)] bg-[rgba(34,211,238,0.06)] hover:bg-[rgba(34,211,238,0.11)]"
                          : "border-[var(--obs-border)] bg-[var(--obs-elevated)] hover:border-[var(--p-accent)] hover:bg-[rgba(90,185,252,0.07)]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="telemetry text-[var(--p-muted)]">
                          #{item.rank}
                          {item.is_exact_match ? " · Query" : ""}
                        </span>
                        <span className="telemetry font-medium text-[var(--sci-cyan)]">
                          cos {fmtFixed(item.cosine_similarity, 3)}
                        </span>
                      </div>

                      <div className="h-[3px] w-full overflow-hidden rounded-[1px] bg-[rgba(148,163,184,0.14)]">
                        <div
                          className="h-full rounded-[1px] bg-[var(--sci-cyan)]"
                          style={{ width: `${barPct}%` }}
                        />
                      </div>

                      <div className="flex items-center gap-2">
                        <img
                          src={resolveImageSrc(item.cutout_raw_url)}
                          alt={`Match ${item.rank} cutout for ${item.obj_id}`}
                          className="h-14 w-14 shrink-0 rounded-[2px] border border-[var(--obs-border)] bg-[var(--obs-void)] object-cover"
                        />
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <div className="telemetry truncate text-[12px] text-[var(--p-ink)]">
                            {item.obj_id}
                          </div>
                          <div className="truncate text-[11px] text-[var(--p-muted)]">
                            {item.morphology_label}
                          </div>
                          <div className="telemetry text-[11px] text-[var(--p-muted)]">
                            z {fmtFixed(item.z_true, 4)}
                          </div>
                        </div>
                      </div>

                      <SpectrumSparkline preview={item.spectrum_preview} />
                    </button>
                  );
                })}
              </div>
            </div>
          </>
        ) : (
          <div className="flex min-h-[240px] flex-1 items-center justify-center px-4 text-[13px] text-[var(--p-muted)]">
            Select a galaxy in the 3D universe to run cross-modal retrieval.
          </div>
        )}
      </div>
    </PanelCard>
  );
}
