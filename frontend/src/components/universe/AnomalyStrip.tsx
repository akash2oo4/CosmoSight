"use client";

import { useMemo } from "react";
import Link from "next/link";
import { ArrowUpRight, Crosshair } from "lucide-react";
import { PanelCard } from "@/components/shell/PanelCard";
import { useApiQuery } from "@/hooks/useApiQuery";
import { getAnomalies, resolveImageSrc } from "@/lib/api";
import { fmtFixed } from "@/lib/astroPhysics";

export interface AnomalyStripProps {
  selectedObjId: string | null;
  onLocateIn3D: (objId: string) => void;
}

export function AnomalyStrip({
  selectedObjId,
  onLocateIn3D,
}: AnomalyStripProps) {
  const query = useApiQuery((signal) => getAnomalies(20, 0, { signal }), []);
  const items = useMemo(() => query.data?.items ?? [], [query.data]);

  const maxComponents = useMemo(() => {
    let maxVae = 0.001;
    let maxMahal = 0.001;
    let maxClip = 0.001;
    for (const item of items) {
      if (item.anomaly_vae_recon > maxVae) maxVae = item.anomaly_vae_recon;
      if (item.anomaly_mahalanobis > maxMahal) {
        maxMahal = item.anomaly_mahalanobis;
      }
      if (item.anomaly_clip_disagree > maxClip) {
        maxClip = item.anomaly_clip_disagree;
      }
    }
    return { maxVae, maxMahal, maxClip };
  }, [items]);

  return (
    <PanelCard
      title="Top catalog anomalies"
      subtitle={
        query.data
          ? `Top ${items.length} of ${query.data.total_catalog.toLocaleString()} ranked by composite score`
          : "VAE, Mahalanobis, and AstroCLIP disagreement ranking"
      }
      loading={query.loading && items.length === 0}
      loadingLabel="Loading anomaly leaderboard..."
      error={query.error?.message ?? null}
      onRetry={query.reload}
      padded={false}
    >
      {items.length > 0 ? (
        <div className="grid grid-cols-1 gap-2.5 p-3 sm:grid-cols-2 md:flex md:flex-nowrap md:overflow-x-auto md:pb-3.5 md:snap-x">
          {items.map((item) => {
            const isSelected = selectedObjId === item.obj_id;
            const vaePct = Math.min(
              100,
              Math.max(0, (item.anomaly_vae_recon / maxComponents.maxVae) * 100),
            );
            const mahalPct = Math.min(
              100,
              Math.max(
                0,
                (item.anomaly_mahalanobis / maxComponents.maxMahal) * 100,
              ),
            );
            const clipPct = Math.min(
              100,
              Math.max(
                0,
                (item.anomaly_clip_disagree / maxComponents.maxClip) * 100,
              ),
            );

            return (
              <article
                key={item.obj_id}
                className={`flex shrink-0 snap-start flex-col gap-2 rounded-[2px] border p-2.5 transition-[border-color,background-color] duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] md:w-[248px] ${
                  isSelected
                    ? "border-[var(--sci-cyan)] bg-[rgba(34,211,238,0.06)]"
                    : "border-[var(--obs-border)] bg-[var(--obs-elevated)] hover:border-[var(--obs-border-strong)]"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <img
                    src={resolveImageSrc(item.cutout_raw_url)}
                    alt={`Anomaly #${item.rank} cutout for ${item.obj_id}`}
                    loading="lazy"
                    decoding="async"
                    className="h-[72px] w-[72px] shrink-0 rounded-[2px] border border-[var(--obs-border)] bg-[var(--obs-void)] object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="telemetry text-[11px] text-[var(--p-muted)]">
                        #{item.rank}
                      </span>
                      <span className="telemetry text-[14px] font-medium text-[var(--sci-coral)]">
                        {fmtFixed(item.anomaly_score, 3)}
                      </span>
                    </div>
                    <div className="telemetry mt-0.5 truncate text-[12px] text-[var(--p-ink)]">
                      {item.obj_id}
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[11px] leading-4 text-[var(--p-muted)]">
                      {item.reason_tag}
                    </p>
                  </div>
                </div>

                <div className="space-y-1 border-t border-[var(--obs-border)] pt-2 text-[11px]">
                  <div className="flex items-center gap-2">
                    <span className="w-[74px] shrink-0 text-[var(--p-muted)]">
                      VAE recon
                    </span>
                    <div className="h-[4px] flex-1 overflow-hidden rounded-[1px] bg-[rgba(148,163,184,0.12)]">
                      <div
                        className="h-full bg-[var(--sci-coral)]"
                        style={{ width: `${vaePct}%` }}
                      />
                    </div>
                    <span className="telemetry w-10 text-right text-[var(--p-ink)]">
                      {fmtFixed(item.anomaly_vae_recon, 2)}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-[74px] shrink-0 text-[var(--p-muted)]">
                      Mahalanobis
                    </span>
                    <div className="h-[4px] flex-1 overflow-hidden rounded-[1px] bg-[rgba(148,163,184,0.12)]">
                      <div
                        className="h-full bg-[var(--sci-gold)]"
                        style={{ width: `${mahalPct}%` }}
                      />
                    </div>
                    <span className="telemetry w-10 text-right text-[var(--p-ink)]">
                      {fmtFixed(item.anomaly_mahalanobis, 2)}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-[74px] shrink-0 text-[var(--p-muted)]">
                      CLIP disagree
                    </span>
                    <div className="h-[4px] flex-1 overflow-hidden rounded-[1px] bg-[rgba(148,163,184,0.12)]">
                      <div
                        className="h-full bg-[var(--sci-cyan)]"
                        style={{ width: `${clipPct}%` }}
                      />
                    </div>
                    <span className="telemetry w-10 text-right text-[var(--p-ink)]">
                      {fmtFixed(item.anomaly_clip_disagree, 2)}
                    </span>
                  </div>
                </div>

                <div className="mt-auto flex items-center justify-between gap-2 border-t border-[var(--obs-border)] pt-2">
                  <button
                    type="button"
                    onClick={() => onLocateIn3D(item.obj_id)}
                    className="inline-flex items-center gap-1 text-[12px] font-medium text-[var(--sci-cyan)] transition-colors duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] hover:text-[#67e8f9]"
                  >
                    <Crosshair size={12} />
                    <span>Locate in 3D</span>
                  </button>
                  <Link
                    href={`/app/sky?obj=${encodeURIComponent(item.obj_id)}`}
                    className="inline-flex items-center gap-1 text-[12px] font-medium text-[var(--p-accent)] transition-colors duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] hover:text-[#86ccff]"
                  >
                    <span>Open in Sky</span>
                    <ArrowUpRight size={12} />
                  </Link>
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <div className="flex min-h-[120px] items-center justify-center px-4 text-[13px] text-[var(--p-muted)]">
          No catalog anomalies returned.
        </div>
      )}
    </PanelCard>
  );
}
