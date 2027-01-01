"use client";

import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, RotateCcw } from "lucide-react";
import { getTransitDetail, listTransits } from "@/lib/api";
import { useApiQuery } from "@/hooks/useApiQuery";
import { useQuerySync } from "@/hooks/useQuerySync";
import type { TransitInferUploadResponse } from "@/lib/types";
import { fmtFixed, fmtMs } from "@/lib/astroPhysics";
import {
  StarCatalogSelector,
  classifyDisposition,
  type DispositionFilter,
} from "./StarCatalogSelector";
import { LightCurveUploadDropzone } from "./LightCurveUploadDropzone";
import { LightCurveAttnChart, type LightCurveViewMode } from "./LightCurveAttnChart";
import { ModelVerdictCard } from "./ModelVerdictCard";

export function TransitsWorkspace() {
  const { getParam, setParam } = useQuerySync();
  const urlStar = getParam("star", "");

  const [filter, setFilter] = useState<DispositionFilter>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedStarId, setSelectedStarId] = useState<string | null>(
    urlStar || null,
  );
  const [viewMode, setViewMode] = useState<LightCurveViewMode>("global");
  const [showAttention, setShowAttention] = useState(true);
  const [mobileRailOpen, setMobileRailOpen] = useState(false);

  const [uploadResult, setUploadResult] =
    useState<TransitInferUploadResponse | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);

  const isUploadMode = uploadResult !== null;

  const catalogQuery = useApiQuery(
    (signal) => listTransits(undefined, { signal }),
    [],
  );

  // Auto-select URL param or the first confirmed exoplanet once the catalog loads.
  useEffect(() => {
    const targets = catalogQuery.data?.targets;
    if (!targets || targets.length === 0) return;

    if (selectedStarId && targets.some((t) => t.star_id === selectedStarId)) {
      return;
    }

    const fromUrl = urlStar
      ? targets.find((t) => t.star_id === urlStar)
      : undefined;
    const defaultTarget =
      fromUrl ??
      targets.find((t) => classifyDisposition(t.true_label) === "confirmed") ??
      targets[0];

    setSelectedStarId(defaultTarget.star_id);
  }, [catalogQuery.data, selectedStarId, urlStar]);

  const detailQuery = useApiQuery(
    (signal) => getTransitDetail(selectedStarId!, { signal }),
    [selectedStarId],
    { enabled: Boolean(selectedStarId) && !isUploadMode },
  );

  const handleSelectStar = (starId: string) => {
    setUploadResult(null);
    setUploadedFileName(null);
    setSelectedStarId(starId);
    setParam("star", starId);
    setMobileRailOpen(false);
  };

  const handleUploadSuccess = (
    result: TransitInferUploadResponse,
    fileName: string,
  ) => {
    setUploadResult(result);
    setUploadedFileName(fileName);
    if (!result.phase_folded) {
      setViewMode("global");
    }
    setMobileRailOpen(false);
  };

  const handleReturnToCatalog = () => {
    setUploadResult(null);
    setUploadedFileName(null);
  };

  const detail = detailQuery.data;

  const chartTitle = isUploadMode
    ? (uploadedFileName ?? "Uploaded CSV")
    : (detail?.star_id ?? selectedStarId ?? "Exoplanet transits");

  const chartSubtitle = isUploadMode && uploadResult
    ? `${uploadResult.rows_parsed.toLocaleString()} rows parsed · ${
        uploadResult.phase_folded && uploadResult.used_period_days !== null
          ? `Phase-folded at P = ${fmtFixed(uploadResult.used_period_days, 4)} d`
          : "Unfolded time series"
      }`
    : detail
      ? [
          detail.mission,
          detail.true_label,
          `P = ${fmtFixed(detail.period_days, 3)} d`,
          `Depth = ${fmtFixed(detail.transit_depth_ppm, 0)} ppm`,
          detail.bls_snr !== null ? `BLS SNR = ${fmtFixed(detail.bls_snr, 1)}` : null,
          detail.stellar_teff_k !== null
            ? `Teff = ${fmtFixed(detail.stellar_teff_k, 0)} K`
            : null,
        ]
          .filter(Boolean)
          .join(" · ")
      : "Select a TESS target or upload a two-column CSV light curve";

  const activeGlobalView = isUploadMode
    ? uploadResult.global_view
    : (detail?.global_view ?? null);
  const activeLocalView = isUploadMode
    ? uploadResult.local_view
    : (detail?.local_view ?? null);
  const activePhaseFolded = isUploadMode ? uploadResult.phase_folded : true;
  const activeVerdicts = isUploadMode
    ? uploadResult.verdicts
    : (detail?.verdicts ?? []);
  const activeTrueLabel = isUploadMode ? null : (detail?.true_label ?? null);

  return (
    <div className="box-border flex min-h-[calc(100vh-var(--obs-header-h))] w-full flex-col gap-3 p-2.5 sm:p-3 lg:flex-row min-[1400px]:h-[calc(100vh-var(--obs-header-h))] min-[1400px]:overflow-hidden">
      {/* Mobile / tablet collapsible rail toggle */}
      <button
        type="button"
        onClick={() => setMobileRailOpen((o) => !o)}
        aria-expanded={mobileRailOpen}
        className="obs-panel flex w-full shrink-0 items-center justify-between gap-2 px-3 py-2.5 text-left text-[13px] font-medium text-[var(--p-ink)] lg:hidden"
      >
        <span className="truncate">
          Catalog and upload
          {selectedStarId && !isUploadMode ? (
            <span className="telemetry ml-2 font-normal text-[var(--p-muted)]">
              {selectedStarId}
            </span>
          ) : isUploadMode ? (
            <span className="ml-2 font-normal text-[var(--sci-cyan)]">
              Uploaded CSV
            </span>
          ) : null}
        </span>
        {mobileRailOpen ? (
          <ChevronUp className="h-4 w-4 shrink-0 text-[var(--p-muted)]" aria-hidden="true" />
        ) : (
          <ChevronDown className="h-4 w-4 shrink-0 text-[var(--p-muted)]" aria-hidden="true" />
        )}
      </button>

      {/* Left rail: 260px compact laptop, 296px >=1400px */}
      <aside
        className={`${
          mobileRailOpen ? "flex" : "hidden"
        } w-full shrink-0 flex-col gap-3 min-h-0 lg:flex lg:w-[260px] min-[1400px]:w-[296px]`}
      >
        <StarCatalogSelector
          targets={catalogQuery.data?.targets ?? []}
          totalCatalog={catalogQuery.data?.total ?? 0}
          selectedStarId={selectedStarId}
          filter={filter}
          searchQuery={searchQuery}
          loading={catalogQuery.loading}
          error={catalogQuery.error?.message ?? null}
          isUploadMode={isUploadMode}
          onFilterChange={setFilter}
          onSearchChange={setSearchQuery}
          onSelectStar={handleSelectStar}
          onRetry={catalogQuery.reload}
        />

        <LightCurveUploadDropzone
          isUploadMode={isUploadMode}
          uploadResult={uploadResult}
          uploadedFileName={uploadedFileName}
          onUploadSuccess={handleUploadSuccess}
          onReturnToCatalog={handleReturnToCatalog}
        />
      </aside>

      {/* Main stage: light curve chart + 3-model verdicts */}
      <main className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
        {isUploadMode && uploadResult ? (
          <div
            role="status"
            className="flex shrink-0 flex-wrap items-center justify-between gap-2 rounded-[2px] border border-[rgba(34,211,238,0.32)] bg-[rgba(34,211,238,0.08)] px-3.5 py-2 text-[13px] text-[var(--p-ink)]"
          >
            <span>
              Uploaded CSV ·{" "}
              <span className="telemetry text-[var(--sci-cyan)]">
                {fmtMs(uploadResult.timings_ms.total_inference_ms, 1)} ONNX CPU
              </span>
              {uploadedFileName ? (
                <span className="ml-2 text-[var(--p-muted)]">
                  ({uploadedFileName})
                </span>
              ) : null}
            </span>
            <button
              type="button"
              onClick={handleReturnToCatalog}
              className="obs-btn min-h-[28px] px-2.5 text-[12px]"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Return to catalog</span>
            </button>
          </div>
        ) : null}

        <LightCurveAttnChart
          title={chartTitle}
          subtitle={chartSubtitle}
          globalView={activeGlobalView}
          localView={activeLocalView}
          phaseFolded={activePhaseFolded}
          viewMode={viewMode}
          showAttention={showAttention}
          loading={!isUploadMode && (detailQuery.loading || (catalogQuery.loading && !detail))}
          error={!isUploadMode ? (detailQuery.error?.message ?? null) : null}
          onViewModeChange={setViewMode}
          onToggleAttention={() => setShowAttention((prev) => !prev)}
          onRetry={detailQuery.reload}
        />

        <ModelVerdictCard
          verdicts={activeVerdicts}
          trueLabel={activeTrueLabel}
          isUploadMode={isUploadMode}
          loading={!isUploadMode && detailQuery.loading && !detail}
        />
      </main>
    </div>
  );
}
