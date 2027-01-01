"use client";

import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { PanelCard } from "@/components/shell/PanelCard";
import { fmtFixed, fmtMs, fmtPct } from "@/lib/astroPhysics";
import type {
  GalaxyAnomalyDetail,
  MorphologyPrediction,
  SkyInferTimings,
} from "@/lib/types";

export interface MorphologyCardProps {
  objId: string | null;
  morphology: MorphologyPrediction | null | undefined;
  anomaly?: GalaxyAnomalyDetail | null;
  uploadAnomalyScore?: number | null;
  uploadTimings?: SkyInferTimings | null;
  locateTargetObjId?: string | null;
  locateLabel?: string;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
}

function anomalyTextColor(score: number | null | undefined): string {
  if (score === null || score === undefined || !Number.isFinite(score)) {
    return "text-[var(--p-ink)]";
  }
  if (score >= 0.65) return "text-[var(--sci-coral)]";
  if (score >= 0.4) return "text-[var(--sci-gold)]";
  return "text-[var(--p-ink)]";
}

export function MorphologyCard({
  objId,
  morphology,
  anomaly = null,
  uploadAnomalyScore = null,
  uploadTimings = null,
  locateTargetObjId,
  locateLabel = "Locate in 3D universe",
  loading = false,
  error = null,
  onRetry,
}: MorphologyCardProps) {
  const top4 = morphology
    ? [...morphology.probabilities]
        .sort((a, b) => b.prob - a.prob)
        .slice(0, 4)
    : [];

  const targetId = locateTargetObjId ?? objId;

  return (
    <PanelCard
      title="Morphology and anomaly"
      subtitle={
        morphology
          ? `${morphology.predicted_label} · σ = ±${fmtFixed(morphology.epistemic_std, 3)}`
          : "Awaiting galaxy selection"
      }
      loading={loading && !morphology}
      loadingLabel="Loading classification..."
      error={error}
      onRetry={onRetry}
      padded={false}
      className="shrink-0"
      actions={
        targetId ? (
          <Link
            href={`/app/universe?obj=${encodeURIComponent(targetId)}`}
            className="inline-flex items-center gap-1 text-[12px] font-medium text-[var(--p-accent)] transition-colors duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] hover:text-[#86ccff]"
          >
            <span>{locateLabel}</span>
            <ArrowUpRight size={13} />
          </Link>
        ) : null
      }
    >
      {morphology ? (
        <div className="space-y-2.5 p-3">
          <div className="space-y-1.5">
            {top4.map((item, idx) => {
              const widthPct = Math.max(0, Math.min(100, item.prob * 100));
              const isTop = idx === 0;
              return (
                <div key={item.class_id} className="space-y-0.5">
                  <div className="flex items-center justify-between gap-2 text-[12px]">
                    <span
                      className={`truncate ${
                        isTop
                          ? "font-medium text-[var(--p-ink)]"
                          : "text-[var(--p-muted)]"
                      }`}
                    >
                      {item.label}
                    </span>
                    <span
                      className={`telemetry shrink-0 ${
                        isTop ? "text-[var(--p-accent)]" : "text-[var(--p-muted)]"
                      }`}
                    >
                      {fmtPct(item.prob, 1, true)}
                    </span>
                  </div>
                  <div className="h-[6px] w-full overflow-hidden rounded-[1px] bg-[rgba(148,163,184,0.10)]">
                    <div
                      className="h-full rounded-[1px] transition-[width] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)]"
                      style={{
                        width: `${widthPct}%`,
                        backgroundColor: isTop ? "#5AB9FC" : "#334155",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {anomaly ? (
            <div className="border-t border-[var(--obs-border)] pt-2">
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-[12px] text-[var(--p-muted)]">
                  Anomaly score
                </span>
                <span
                  className={`telemetry text-[14px] font-medium ${anomalyTextColor(anomaly.score)}`}
                >
                  {fmtFixed(anomaly.score, 3)}
                </span>
              </div>
              {anomaly.reason_tag ? (
                <p className="mt-0.5 truncate text-[12px] text-[var(--p-muted)]">
                  {anomaly.reason_tag}
                </p>
              ) : null}
              <div className="mt-1.5 grid grid-cols-3 divide-x divide-[var(--obs-border)] text-[11px]">
                <div className="pr-2">
                  <div className="text-[var(--p-muted)]">VAE recon</div>
                  <div className="telemetry text-[var(--p-ink)]">
                    {fmtFixed(anomaly.vae_recon_error, 3)}
                  </div>
                </div>
                <div className="px-2">
                  <div className="text-[var(--p-muted)]">Mahal.</div>
                  <div className="telemetry text-[var(--p-ink)]">
                    {fmtFixed(anomaly.latent_mahalanobis, 2)}
                  </div>
                </div>
                <div className="pl-2">
                  <div className="text-[var(--p-muted)]">CLIP gap</div>
                  <div className="telemetry text-[var(--p-ink)]">
                    {fmtFixed(anomaly.astroclip_disagreement, 3)}
                  </div>
                </div>
              </div>
            </div>
          ) : uploadAnomalyScore !== null && uploadAnomalyScore !== undefined ? (
            <div className="border-t border-[var(--obs-border)] pt-2">
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-[12px] text-[var(--p-muted)]">
                  Image anomaly score
                </span>
                <span
                  className={`telemetry text-[14px] font-medium ${anomalyTextColor(uploadAnomalyScore)}`}
                >
                  {fmtFixed(uploadAnomalyScore, 3)}
                </span>
              </div>
              {uploadTimings ? (
                <div className="mt-1.5 grid grid-cols-3 gap-x-2 gap-y-1 border-t border-[var(--obs-border)] pt-1.5 text-[11px]">
                  <div>
                    <span className="text-[var(--p-muted)]">Total </span>
                    <span className="telemetry text-[var(--sci-cyan)]">
                      {fmtMs(uploadTimings.total_inference_ms)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--p-muted)]">CAM </span>
                    <span className="telemetry text-[var(--p-ink)]">
                      {fmtMs(uploadTimings.vision_cam)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--p-muted)]">CLIP </span>
                    <span className="telemetry text-[var(--p-ink)]">
                      {fmtMs(uploadTimings.astroclip)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--p-muted)]">MDN </span>
                    <span className="telemetry text-[var(--p-ink)]">
                      {fmtMs(uploadTimings.redshift_posterior)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--p-muted)]">Denoise </span>
                    <span className="telemetry text-[var(--p-ink)]">
                      {fmtMs(uploadTimings.denoiser)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--p-muted)]">Retrieve </span>
                    <span className="telemetry text-[var(--p-ink)]">
                      {fmtMs(uploadTimings.retrieval)}
                    </span>
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : (
        <div className="flex min-h-[120px] items-center justify-center px-4 text-[13px] text-[var(--p-muted)]">
          Select a galaxy to inspect morphology probabilities.
        </div>
      )}
    </PanelCard>
  );
}
