"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { GripVertical } from "lucide-react";
import { PanelCard } from "@/components/shell/PanelCard";
import { resolveImageSrc } from "@/lib/api";
import { renderHeatmapGridToRgba } from "@/lib/colormaps";
import { fmtFixed, fmtPct } from "@/lib/astroPhysics";

export type OverlayMode = "off" | "cam" | "vit";

export interface DenoiseSliderProps {
  objLabel: string;
  rawSrc: string | null | undefined;
  denoisedSrc: string | null | undefined;
  camGrid: number[][] | null | undefined;
  vitAttnGrid: number[][] | null | undefined;
  psnrDb: number | null | undefined;
  fluxErrPct: number | null | undefined;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  isUploadMode?: boolean;
  uploadFormat?: string;
  uploadShape?: number[];
}

export function DenoiseSlider({
  objLabel,
  rawSrc,
  denoisedSrc,
  camGrid,
  vitAttnGrid,
  psnrDb,
  fluxErrPct,
  loading = false,
  error = null,
  onRetry,
  isUploadMode = false,
  uploadFormat,
  uploadShape,
}: DenoiseSliderProps) {
  const [splitPct, setSplitPct] = useState(50);
  const [overlayMode, setOverlayMode] = useState<OverlayMode>("off");
  const [opacityPct, setOpacityPct] = useState(55);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const heatmapRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  const resolvedRaw = resolveImageSrc(rawSrc);
  const resolvedDenoised = resolveImageSrc(denoisedSrc);
  const hasComparison = Boolean(resolvedRaw && resolvedDenoised);

  const activeGrid =
    overlayMode === "cam"
      ? camGrid
      : overlayMode === "vit"
        ? vitAttnGrid
        : null;

  useEffect(() => {
    const canvas = heatmapRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const size = 224;
    if (canvas.width !== size || canvas.height !== size) {
      canvas.width = size;
      canvas.height = size;
    }

    if (!activeGrid || activeGrid.length === 0) {
      ctx.clearRect(0, 0, size, size);
      return;
    }

    const rgba = renderHeatmapGridToRgba(activeGrid, size, size);
    const imgData = new ImageData(new Uint8ClampedArray(rgba), size, size);
    ctx.putImageData(imgData, 0, 0);
  }, [activeGrid]);

  const setSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(0, Math.min(100, pct)));
  }, []);

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!hasComparison) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = true;
    setSplitFromClientX(e.clientX);
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current || !hasComparison) return;
    setSplitFromClientX(e.clientX);
  };

  const onPointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Capture may already be released.
    }
  };

  const onSliderKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!hasComparison) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitPct((v) => Math.max(0, v - 5));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitPct((v) => Math.min(100, v + 5));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplitPct(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplitPct(100);
    }
  };

  return (
    <PanelCard
      title="Cutout denoising and attention"
      subtitle={objLabel || "No galaxy selected"}
      loading={loading && !resolvedRaw}
      loadingLabel="Loading cutout..."
      error={error}
      onRetry={onRetry}
      padded={false}
      className="shrink-0"
      actions={
        <div className="obs-seg" role="group" aria-label="Attention overlay mode">
          {(
            [
              ["off", "Off"],
              ["cam", "Forward-CAM"],
              ["vit", "ViT Rollout"],
            ] as const
          ).map(([mode, label]) => (
            <button
              key={mode}
              type="button"
              aria-pressed={overlayMode === mode}
              onClick={() => setOverlayMode(mode)}
              className="obs-seg__btn !px-2 !text-[12px]"
            >
              {label}
            </button>
          ))}
        </div>
      }
    >
      <div className="flex flex-col gap-2.5 p-3">
        <div className="mx-auto w-full max-w-[332px]">
          <div
            ref={stageRef}
            className="relative aspect-square w-full overflow-hidden rounded-[2px] border border-[var(--obs-border-strong)] bg-[var(--obs-void)] select-none"
          >
            {resolvedDenoised ? (
              <img
                src={resolvedDenoised}
                alt={`Denoised galaxy cutout for ${objLabel}`}
                draggable={false}
                className="pointer-events-none absolute inset-0 h-full w-full object-cover"
              />
            ) : null}

            {resolvedRaw ? (
              <img
                src={resolvedRaw}
                alt={`Raw galaxy cutout for ${objLabel}`}
                draggable={false}
                className="pointer-events-none absolute inset-0 h-full w-full object-cover"
                style={
                  hasComparison
                    ? { clipPath: `inset(0 ${100 - splitPct}% 0 0)` }
                    : undefined
                }
              />
            ) : (
              <div className="flex h-full w-full items-center justify-center text-[13px] text-[var(--p-muted)]">
                Cutout unavailable
              </div>
            )}

            <canvas
              ref={heatmapRef}
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 h-full w-full transition-opacity duration-150 ease-[cubic-bezier(0.22,1,0.36,1)]"
              style={{
                opacity: overlayMode === "off" ? 0 : opacityPct / 100,
              }}
            />

            {/* Corner labels (plain text, zero pills/badges) */}
            {resolvedRaw ? (
              <span className="pointer-events-none absolute bottom-2 left-2 rounded-[1px] bg-[rgba(5,7,13,0.72)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--p-ink)]">
                Raw
              </span>
            ) : null}
            {hasComparison ? (
              <span className="pointer-events-none absolute right-2 bottom-2 rounded-[1px] bg-[rgba(5,7,13,0.72)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--p-ink)]">
                Denoised
              </span>
            ) : null}

            {hasComparison ? (
              <div
                role="slider"
                tabIndex={0}
                aria-label="Raw versus denoised comparison split"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(splitPct)}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onKeyDown={onSliderKeyDown}
                className="group absolute inset-y-0 z-10 w-6 -translate-x-1/2 cursor-ew-resize touch-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--sci-cyan)]"
                style={{ left: `${splitPct}%` }}
              >
                <div className="mx-auto h-full w-[1.5px] bg-[var(--sci-cyan)]" />
                <div className="absolute top-1/2 left-1/2 flex h-7 w-5 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-[2px] border border-[var(--sci-cyan)] bg-[rgba(5,7,13,0.92)] text-[var(--sci-cyan)] transition-transform duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] group-hover:scale-105">
                  <GripVertical size={12} />
                </div>
              </div>
            ) : null}
          </div>
        </div>

        {overlayMode !== "off" ? (
          <div className="flex items-center justify-between gap-3 border-t border-[var(--obs-border)] pt-2 text-[12px]">
            <label
              htmlFor="cam-opacity-slider"
              className="shrink-0 text-[var(--p-muted)]"
            >
              Overlay opacity
            </label>
            <input
              id="cam-opacity-slider"
              type="range"
              min={20}
              max={85}
              step={1}
              value={opacityPct}
              onChange={(e) => setOpacityPct(Number(e.target.value))}
              className="h-1 flex-1 cursor-pointer accent-[#5ab9fc]"
            />
            <span className="telemetry w-9 text-right text-[var(--p-ink)]">
              {opacityPct}%
            </span>
          </div>
        ) : null}

        {isUploadMode && !hasComparison ? (
          <p className="text-[12px] text-[var(--p-muted)]">
            Denoiser output was skipped for this upload; showing normalized input
            cutout.
          </p>
        ) : null}

        <div className="grid grid-cols-3 divide-x divide-[var(--obs-border)] border-t border-[var(--obs-border)] pt-2 text-[12px]">
          <div className="pr-2">
            <div className="text-[11px] text-[var(--p-muted)]">PSNR</div>
            <div className="telemetry mt-0.5 text-[var(--p-ink)]">
              {psnrDb !== null && psnrDb !== undefined
                ? `${fmtFixed(psnrDb, 2)} dB`
                : "n/a"}
            </div>
          </div>
          <div className="px-2">
            <div className="text-[11px] text-[var(--p-muted)]">Flux err</div>
            <div className="telemetry mt-0.5 text-[var(--p-ink)]">
              {fluxErrPct !== null && fluxErrPct !== undefined
                ? fmtPct(fluxErrPct, 2)
                : "n/a"}
            </div>
          </div>
          <div className="pl-2">
            <div className="text-[11px] text-[var(--p-muted)]">
              {isUploadMode && uploadFormat ? "Input" : "Stretch"}
            </div>
            <div className="telemetry mt-0.5 truncate text-[var(--p-ink)]">
              {isUploadMode && uploadFormat
                ? `${uploadFormat}${uploadShape?.length ? ` ${uploadShape[0]}x${uploadShape[1]}` : ""}`
                : "Lupton asinh (g,r,z)"}
            </div>
          </div>
        </div>
      </div>
    </PanelCard>
  );
}
