"use client";

import { useCallback, useEffect, useState } from "react";
import { X } from "lucide-react";
import { CosmicWebMiniGraph } from "@/components/sky/CosmicWebMiniGraph";
import { DenoiseSlider } from "@/components/sky/DenoiseSlider";
import { GalaxyUploadDropzone } from "@/components/sky/GalaxyUploadDropzone";
import { MorphologyCard } from "@/components/sky/MorphologyCard";
import { RedshiftPosteriorChart } from "@/components/sky/RedshiftPosteriorChart";
import { SkyFieldCanvas } from "@/components/sky/SkyFieldCanvas";
import { SpectrumAttnChart } from "@/components/sky/SpectrumAttnChart";
import { useApiQuery } from "@/hooks/useApiQuery";
import { useQuerySync } from "@/hooks/useQuerySync";
import { getSkyField, getSkyObject } from "@/lib/api";
import { fmtFixed, fmtMs } from "@/lib/astroPhysics";
import type {
  GalaxyDetailResponse,
  SkyFieldObject,
  SkyInferUploadResponse,
} from "@/lib/types";

export function SkyWorkspace() {
  const { getParam, setParam } = useQuerySync();
  const urlObjId = getParam("obj");

  const [selectedObjId, setSelectedObjId] = useState<string | null>(
    urlObjId || null,
  );
  const [uploadState, setUploadState] = useState<{
    result: SkyInferUploadResponse;
    fileName: string;
  } | null>(null);

  // Sync external URL ?obj changes
  useEffect(() => {
    if (urlObjId && urlObjId !== selectedObjId) {
      setSelectedObjId(urlObjId);
      setUploadState(null);
    }
  }, [urlObjId, selectedObjId]);

  const fieldQuery = useApiQuery((signal) => getSkyField(undefined, { signal }), []);

  // Auto-select first catalog galaxy if no URL target is set
  useEffect(() => {
    if (!selectedObjId && fieldQuery.data && fieldQuery.data.objects.length > 0) {
      const firstId = fieldQuery.data.objects[0].obj_id;
      setSelectedObjId(firstId);
      setParam("obj", firstId, { replace: true });
    }
  }, [selectedObjId, fieldQuery.data, setParam]);

  const uploadNearestId = uploadState?.result.nearest_spectra[0]?.obj_id ?? null;

  const detailQuery = useApiQuery<GalaxyDetailResponse>(
    (signal) => getSkyObject(selectedObjId ?? "", { signal }),
    [selectedObjId],
    { enabled: Boolean(selectedObjId) && !uploadState },
  );

  // In upload mode, fetch the top AstroCLIP nearest neighbor spectrum for comparison
  const nearestDetailQuery = useApiQuery<GalaxyDetailResponse>(
    (signal) => getSkyObject(uploadNearestId ?? "", { signal }),
    [uploadNearestId],
    { enabled: Boolean(uploadState && uploadNearestId) },
  );

  const handleSelectCatalogId = useCallback(
    (objId: string) => {
      setUploadState(null);
      setSelectedObjId(objId);
      setParam("obj", objId, { replace: true });
    },
    [setParam],
  );

  const handleSelectFieldObject = useCallback(
    (obj: SkyFieldObject) => {
      handleSelectCatalogId(obj.obj_id);
    },
    [handleSelectCatalogId],
  );

  const handleUploadComplete = useCallback(
    (result: SkyInferUploadResponse, fileName: string) => {
      setUploadState({ result, fileName });
    },
    [],
  );

  const handleClearUpload = useCallback(() => {
    setUploadState(null);
  }, []);

  const isUploadMode = uploadState !== null;
  const uploadResult = uploadState?.result ?? null;
  const catalogDetail = detailQuery.data;

  const activeObjLabel = isUploadMode
    ? uploadState.fileName || "Uploaded cutout"
    : catalogDetail
      ? `${catalogDetail.obj_id} · RA ${fmtFixed(catalogDetail.ra, 3)}° Dec ${fmtFixed(catalogDetail.dec, 3)}°`
      : selectedObjId ?? "";

  const activeRawSrc = isUploadMode
    ? uploadResult?.cutouts.raw_webp_b64
    : catalogDetail?.cutouts.raw_url;

  const activeDenoisedSrc = isUploadMode
    ? uploadResult?.cutouts.denoised_webp_b64
    : catalogDetail?.cutouts.denoised_url;

  const activeCamGrid = isUploadMode
    ? uploadResult?.cutouts.cam_grid
    : catalogDetail?.cutouts.cam_grid;

  const activeVitGrid = isUploadMode
    ? uploadResult?.cutouts.vit_attn_grid
    : catalogDetail?.cutouts.vit_attn_grid;

  const activePosterior = isUploadMode
    ? uploadResult?.redshift_posterior
    : catalogDetail?.redshift_posterior;

  const activeMorphology = isUploadMode
    ? uploadResult?.morphology
    : catalogDetail?.morphology;

  const activeSpectrum = isUploadMode
    ? nearestDetailQuery.data?.spectrum
    : catalogDetail?.spectrum;

  const nearestMatchMeta =
    isUploadMode && uploadResult?.nearest_spectra[0]
      ? {
          objId: uploadResult.nearest_spectra[0].obj_id,
          cosineSimilarity: uploadResult.nearest_spectra[0].cosine_similarity,
        }
      : null;

  return (
    <div className="flex min-h-[calc(100vh-var(--obs-header-h))] flex-col">
      {isUploadMode && uploadResult ? (
        <div
          role="status"
          className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[rgba(34,211,238,0.38)] bg-[rgba(34,211,238,0.10)] px-3.5 py-2 text-[13px] text-[var(--p-ink)]"
        >
          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5">
            <span className="font-medium text-[var(--sci-cyan)]">
              Uploaded cutout
            </span>
            <span aria-hidden="true" className="text-[var(--p-muted)]">
              ·
            </span>
            <span className="telemetry text-[var(--p-ink)]">
              {fmtMs(uploadResult.timings_ms.total_inference_ms)} ONNX CPU
            </span>
            <span aria-hidden="true" className="text-[var(--p-muted)]">
              ·
            </span>
            <button
              type="button"
              onClick={handleClearUpload}
              className="font-medium text-[var(--sci-cyan)] underline-offset-2 hover:underline"
            >
              Return to catalog
            </button>
          </div>
          <button
            type="button"
            onClick={handleClearUpload}
            aria-label="Exit live upload mode"
            className="text-[var(--p-muted)] transition-colors duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] hover:text-[var(--p-ink)]"
          >
            <X size={15} />
          </button>
        </div>
      ) : null}

      <div
        className="obs-sky-grid"
        style={
          isUploadMode
            ? {
                height: "auto",
                flex: "1 1 0%",
                minHeight: 0,
              }
            : undefined
        }
      >
        {/* Left column: sky field + upload dropzone */}
        <div className="flex min-h-0 min-w-0 flex-col gap-3">
          <SkyFieldCanvas
            field={fieldQuery.data}
            loading={fieldQuery.loading}
            error={fieldQuery.error?.message ?? null}
            onRetry={fieldQuery.reload}
            selectedObjId={isUploadMode ? null : selectedObjId}
            onSelectObject={handleSelectFieldObject}
            uploadModeActive={isUploadMode}
          />
          <GalaxyUploadDropzone
            uploadResult={uploadResult}
            onUploadComplete={handleUploadComplete}
            onClearUpload={handleClearUpload}
            onSelectCatalogMatch={handleSelectCatalogId}
          />
        </div>

        {/* Center column: denoiser slider + spectrum & attention */}
        <div className="flex min-h-0 min-w-0 flex-col gap-3">
          <DenoiseSlider
            objLabel={activeObjLabel}
            rawSrc={activeRawSrc}
            denoisedSrc={activeDenoisedSrc}
            camGrid={activeCamGrid}
            vitAttnGrid={activeVitGrid}
            psnrDb={
              isUploadMode ? null : catalogDetail?.cutouts.denoise_psnr_db
            }
            fluxErrPct={
              isUploadMode
                ? uploadResult?.cutouts.flux_conservation_err_pct
                : catalogDetail?.cutouts.denoise_flux_err_pct
            }
            loading={!isUploadMode && detailQuery.loading}
            error={!isUploadMode ? (detailQuery.error?.message ?? null) : null}
            onRetry={detailQuery.reload}
            isUploadMode={isUploadMode}
            uploadFormat={uploadResult?.input_format}
            uploadShape={uploadResult?.original_shape}
          />
          <SpectrumAttnChart
            spectrum={activeSpectrum}
            zTrue={isUploadMode ? null : (catalogDetail?.z_true ?? null)}
            zPred={activePosterior?.z_map ?? null}
            loading={
              isUploadMode ? nearestDetailQuery.loading : detailQuery.loading
            }
            error={
              isUploadMode
                ? (nearestDetailQuery.error?.message ?? null)
                : (detailQuery.error?.message ?? null)
            }
            onRetry={
              isUploadMode ? nearestDetailQuery.reload : detailQuery.reload
            }
            nearestMatchMeta={nearestMatchMeta}
          />
        </div>

        {/* Right column: morphology, posterior, cosmic web */}
        <div className="flex min-h-0 min-w-0 flex-col gap-3 sm:max-lg:col-span-2 sm:max-lg:grid sm:max-lg:grid-cols-2">
          <MorphologyCard
            objId={selectedObjId}
            morphology={activeMorphology}
            anomaly={isUploadMode ? null : catalogDetail?.anomaly}
            uploadAnomalyScore={
              isUploadMode ? uploadResult?.anomaly_img_score : null
            }
            uploadTimings={isUploadMode ? uploadResult?.timings_ms : null}
            locateTargetObjId={isUploadMode ? uploadNearestId : selectedObjId}
            locateLabel={
              isUploadMode
                ? "Locate nearest match in 3D"
                : "Locate in 3D universe"
            }
            loading={!isUploadMode && detailQuery.loading}
            error={!isUploadMode ? (detailQuery.error?.message ?? null) : null}
            onRetry={detailQuery.reload}
          />
          <RedshiftPosteriorChart
            posterior={activePosterior}
            zTrue={isUploadMode ? null : (catalogDetail?.z_true ?? null)}
            hideZTrue={isUploadMode}
            loading={!isUploadMode && detailQuery.loading}
            error={!isUploadMode ? (detailQuery.error?.message ?? null) : null}
            onRetry={detailQuery.reload}
          />
          <div className="sm:max-lg:col-span-2">
            <CosmicWebMiniGraph
              cosmicWeb={isUploadMode ? null : catalogDetail?.cosmic_web}
              isUploadMode={isUploadMode}
              nearestObjId={uploadNearestId}
              loading={!isUploadMode && detailQuery.loading}
              error={
                !isUploadMode ? (detailQuery.error?.message ?? null) : null
              }
              onRetry={detailQuery.reload}
              onSelectObject={handleSelectCatalogId}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
