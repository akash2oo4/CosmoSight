"use client";

import { useEffect, useRef, useState, type DragEvent } from "react";
import { ChevronDown, ChevronUp, Upload, X } from "lucide-react";
import { PanelCard } from "@/components/shell/PanelCard";
import { ApiClientError, inferSkyUpload, resolveImageSrc } from "@/lib/api";
import { fmtFixed, fmtMs } from "@/lib/astroPhysics";
import type { SkyInferUploadResponse } from "@/lib/types";

export interface GalaxyUploadDropzoneProps {
  uploadResult: SkyInferUploadResponse | null;
  onUploadComplete: (res: SkyInferUploadResponse, fileName: string) => void;
  onClearUpload: () => void;
  onSelectCatalogMatch: (objId: string) => void;
}

const ACCEPTED_EXTS = [
  ".fits.gz",
  ".fits",
  ".fit",
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
] as const;

const MAX_BYTES = 5 * 1024 * 1024;

function validateCutoutFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  const validExt = ACCEPTED_EXTS.some((ext) => lower.endsWith(ext));
  if (!validExt) {
    return "Unsupported format. Upload .png, .jpg, .jpeg, .webp, .fits, .fit, or .fits.gz.";
  }
  if (file.size <= 0) {
    return "The selected file is empty.";
  }
  if (file.size > MAX_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(2);
    return `File is ${mb} MiB. Maximum supported size is 5.00 MiB.`;
  }
  return null;
}

export function GalaxyUploadDropzone({
  uploadResult,
  onUploadComplete,
  onClearUpload,
  onSelectCatalogMatch,
}: GalaxyUploadDropzoneProps) {
  const [expanded, setExpanded] = useState(true);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [lastFileName, setLastFileName] = useState<string>("");
  const inputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (typeof window !== "undefined" && window.innerHeight <= 820) {
      setExpanded(false);
    }
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleFile = async (file: File) => {
    const validationErr = validateCutoutFile(file);
    if (validationErr) {
      setLocalError(validationErr);
      setExpanded(true);
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLocalError(null);
    setUploading(true);
    setLastFileName(file.name);
    setExpanded(true);

    try {
      const response = await inferSkyUpload(file, true, 5, {
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      onUploadComplete(response, file.name);
    } catch (err: unknown) {
      if (controller.signal.aborted) return;
      if (err instanceof ApiClientError) {
        if (err.code === "ABORTED") return;
        setLocalError(err.message);
      } else if (err instanceof Error) {
        setLocalError(err.message);
      } else {
        setLocalError("Upload inference failed. Please try another cutout.");
      }
    } finally {
      if (!controller.signal.aborted) {
        setUploading(false);
      }
    }
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleFile(file);
    }
  };

  return (
    <PanelCard
      title="Live cutout inference"
      subtitle={
        uploadResult
          ? `${lastFileName || "Uploaded cutout"} · ${fmtMs(uploadResult.timings_ms.total_inference_ms)}`
          : "PNG, JPG, WebP, or FITS up to 5 MiB"
      }
      padded={false}
      className="shrink-0"
      actions={
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            disabled={uploading}
            className="obs-btn !min-h-[28px] !px-2.5 text-[12px]"
          >
            <Upload size={13} />
            <span>{uploading ? "Running..." : "Browse"}</span>
          </button>
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
            aria-label={expanded ? "Collapse upload panel" : "Expand upload panel"}
            className="obs-btn !min-h-[28px] !w-[28px] !p-0"
          >
            {expanded ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
          </button>
        </div>
      }
    >
      <input
        ref={inputRef}
        type="file"
        accept=".png,.jpg,.jpeg,.webp,.fits,.fit,.fits.gz,application/gzip,image/*"
        className="sr-only"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file) {
            void handleFile(file);
          }
        }}
      />

      {expanded ? (
        <div className="space-y-2.5 p-3">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => {
              if (!uploading) inputRef.current?.click();
            }}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if ((e.key === "Enter" || e.key === " ") && !uploading) {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            aria-label="Drop a galaxy cutout file here or press Enter to browse"
            className={`flex cursor-pointer flex-col items-center justify-center rounded-[2px] border border-dashed px-3 py-3 text-center transition-[border-color,background-color] duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] ${
              dragging
                ? "border-[var(--sci-cyan)] bg-[rgba(34,211,238,0.10)]"
                : "border-[var(--obs-border-strong)] bg-[var(--obs-void)] hover:border-[var(--p-accent)] hover:bg-[rgba(90,185,252,0.06)]"
            }`}
          >
            <p className="text-[13px] text-[var(--p-ink)]">
              {uploading
                ? `Running ONNX CPU inference on ${lastFileName}...`
                : "Drop a galaxy cutout to run live inference"}
            </p>
            <p className="mt-0.5 text-[12px] text-[var(--p-muted)]">
              .png, .jpg, .webp, .fits, .fit, .fits.gz (max 5 MiB)
            </p>
          </div>

          {localError ? (
            <div
              role="alert"
              className="flex items-start justify-between gap-2 border-l-2 border-[var(--sci-coral)] bg-[rgba(251,113,133,0.08)] px-2.5 py-2 text-[12px] leading-4 text-[var(--sci-coral)]"
            >
              <span>{localError}</span>
              <button
                type="button"
                onClick={() => setLocalError(null)}
                aria-label="Dismiss upload error"
                className="shrink-0 text-[var(--p-muted)] hover:text-[var(--p-ink)]"
              >
                <X size={13} />
              </button>
            </div>
          ) : null}

          {uploadResult ? (
            <div className="space-y-2 border-t border-[var(--obs-border)] pt-2.5">
              <div className="flex items-center justify-between gap-2 text-[12px]">
                <span className="font-medium text-[var(--p-ink)]">
                  Top-5 AstroCLIP catalog matches
                </span>
                <button
                  type="button"
                  onClick={onClearUpload}
                  className="text-[12px] text-[var(--sci-cyan)] hover:underline"
                >
                  Return to catalog
                </button>
              </div>

              {uploadResult.warnings.length > 0 ? (
                <div className="border-l-2 border-[var(--sci-gold)] bg-[rgba(251,191,36,0.08)] px-2.5 py-1.5 text-[12px] text-[var(--sci-gold)]">
                  {uploadResult.warnings[0]}
                </div>
              ) : null}

              <ul className="divide-y divide-[var(--obs-border)] border border-[var(--obs-border)] bg-[var(--obs-void)]">
                {uploadResult.nearest_spectra.map((match) => (
                  <li key={match.obj_id}>
                    <button
                      type="button"
                      onClick={() => onSelectCatalogMatch(match.obj_id)}
                      className="flex w-full items-center gap-2.5 px-2 py-1.5 text-left transition-colors duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] hover:bg-[rgba(90,185,252,0.09)]"
                    >
                      <img
                        src={resolveImageSrc(match.cutout_raw_url)}
                        alt={`Cutout for ${match.obj_id}`}
                        className="h-8 w-8 shrink-0 rounded-[2px] border border-[var(--obs-border)] bg-[var(--obs-void)] object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="telemetry truncate text-[12px] text-[var(--p-ink)]">
                          {match.obj_id}
                        </div>
                        <div className="truncate text-[11px] text-[var(--p-muted)]">
                          {match.morphology_label}
                        </div>
                      </div>
                      <div className="telemetry shrink-0 text-right text-[11px]">
                        <div className="text-[var(--sci-cyan)]">
                          cos {fmtFixed(match.cosine_similarity, 3)}
                        </div>
                        <div className="text-[var(--p-muted)]">
                          z {fmtFixed(match.z_true, 3)}
                        </div>
                      </div>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      ) : null}
    </PanelCard>
  );
}
