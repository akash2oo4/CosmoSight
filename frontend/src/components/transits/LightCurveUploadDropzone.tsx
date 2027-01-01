"use client";

import { useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from "react";
import { UploadCloud, RotateCcw, AlertTriangle } from "lucide-react";
import { ApiClientError, inferTransitUpload } from "@/lib/api";
import type { TransitInferUploadResponse } from "@/lib/types";
import { fmtFixed, fmtMs } from "@/lib/astroPhysics";

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;

export interface LightCurveUploadDropzoneProps {
  isUploadMode: boolean;
  uploadResult: TransitInferUploadResponse | null;
  uploadedFileName: string | null;
  onUploadSuccess: (result: TransitInferUploadResponse, fileName: string) => void;
  onReturnToCatalog: () => void;
}

export function LightCurveUploadDropzone({
  isUploadMode,
  uploadResult,
  uploadedFileName,
  onUploadSuccess,
  onReturnToCatalog,
}: LightCurveUploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [periodInput, setPeriodInput] = useState("");
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const validateFile = (file: File): string | null => {
    if (!file.name.toLowerCase().endsWith(".csv")) {
      return "Select a two-column .csv file (time, flux).";
    }
    if (file.size === 0) {
      return "Selected CSV file is empty.";
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      return "CSV file exceeds the 5 MiB limit.";
    }
    return null;
  };

  const parsePeriod = (): { value: number | null; error: string | null } => {
    const trimmed = periodInput.trim();
    if (!trimmed) return { value: null, error: null };
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed) || parsed <= 0) {
      return { value: null, error: "Period must be a positive number in days." };
    }
    return { value: parsed, error: null };
  };

  const runUpload = async (file: File) => {
    const fileErr = validateFile(file);
    if (fileErr) {
      setError(fileErr);
      return;
    }
    const { value: periodDays, error: periodErr } = parsePeriod();
    if (periodErr) {
      setError(periodErr);
      return;
    }

    setError(null);
    setSubmitting(true);
    try {
      const response = await inferTransitUpload(file, { periodDays });
      onUploadSuccess(response, file.name);
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setError(err.message);
      } else if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("Failed to run ONNX inference on uploaded CSV.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    e.target.value = "";
    if (!file) return;
    const validationErr = validateFile(file);
    if (validationErr) {
      setError(validationErr);
      return;
    }
    setSelectedFile(file);
    void runUpload(file);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    if (!file) return;
    const validationErr = validateFile(file);
    if (validationErr) {
      setError(validationErr);
      return;
    }
    setSelectedFile(file);
    void runUpload(file);
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      inputRef.current?.click();
      return;
    }
    void runUpload(selectedFile);
  };

  return (
    <section className="obs-panel shrink-0 overflow-hidden">
      <header className="obs-panel__header flex items-center justify-between gap-2 px-3 py-2.5">
        <h2 className="text-[14px] font-medium leading-5 text-[var(--p-ink)]">
          Upload light curve
        </h2>
        <span className="telemetry text-[11px] text-[var(--p-muted)]">
          CSV ≤ 5 MiB
        </span>
      </header>

      <form onSubmit={handleSubmit} className="flex flex-col gap-2.5 p-2.5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          role="button"
          tabIndex={0}
          aria-label="Upload two-column CSV light curve"
          className={`flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-[2px] border border-dashed px-3 py-3 text-center transition-[border-color,background-color] duration-[160ms] ease-[var(--ease-out)] ${
            dragging
              ? "border-[var(--p-accent)] bg-[rgba(90,185,252,0.10)]"
              : "border-[var(--obs-border-strong)] bg-[var(--obs-void)] hover:border-[var(--p-accent)] hover:bg-[rgba(90,185,252,0.05)]"
          }`}
        >
          <UploadCloud
            aria-hidden="true"
            className="h-4 w-4 text-[var(--p-accent)]"
          />
          <p className="text-[12px] font-medium text-[var(--p-ink)]">
            {selectedFile ? selectedFile.name : "Drop 2-column CSV or browse"}
          </p>
          <p className="text-[11px] text-[var(--p-muted)]">
            Columns: time (days), flux
          </p>
          <input
            ref={inputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            className="sr-only"
          />
        </div>

        <label className="flex flex-col gap-1">
          <span className="text-[12px] text-[var(--p-muted)]">
            Period in days (optional)
          </span>
          <input
            type="number"
            step="any"
            min="0"
            inputMode="decimal"
            value={periodInput}
            onChange={(e) => setPeriodInput(e.target.value)}
            placeholder="Auto-detect via BLS"
            className="telemetry h-8 w-full rounded-[2px] border border-[var(--obs-border)] bg-[var(--obs-void)] px-2.5 text-[13px] text-[var(--p-ink)] placeholder:font-sans placeholder:text-[var(--p-muted)] transition-[border-color] duration-[160ms] ease-[var(--ease-out)] focus:border-[var(--p-accent)] focus:outline-none"
          />
        </label>

        <div className="flex items-center gap-2">
          <button
            type="submit"
            disabled={submitting}
            className="obs-btn obs-btn--primary flex-1 text-[12px]"
          >
            {submitting
              ? "Running ONNX..."
              : selectedFile
                ? "Run ONNX inference"
                : "Choose CSV"}
          </button>
          {isUploadMode ? (
            <button
              type="button"
              onClick={onReturnToCatalog}
              className="obs-btn px-2.5 text-[12px]"
              title="Return to catalog"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="sr-only">Return to catalog</span>
            </button>
          ) : null}
        </div>

        {error ? (
          <p role="alert" className="text-[12px] leading-4 text-[var(--sci-coral)]">
            {error}
          </p>
        ) : null}

        {isUploadMode && uploadResult ? (
          <div className="flex flex-col gap-1.5 border-t border-[var(--obs-border)] pt-2 text-[12px]">
            <p className="text-[var(--p-ink)]">
              <span className="font-medium">{uploadedFileName ?? "Uploaded CSV"}</span>
              <span className="text-[var(--p-muted)]"> · </span>
              <span className="telemetry text-[var(--sci-cyan)]">
                {fmtMs(uploadResult.timings_ms.total_inference_ms, 1)} ONNX CPU
              </span>
            </p>
            <p className="telemetry text-[11px] text-[var(--p-muted)]">
              {uploadResult.rows_parsed.toLocaleString()} rows
              {uploadResult.rows_dropped_nan > 0
                ? ` · ${uploadResult.rows_dropped_nan} NaN dropped`
                : ""}
              {uploadResult.phase_folded && uploadResult.used_period_days !== null
                ? ` · P=${fmtFixed(uploadResult.used_period_days, 3)} d`
                : " · unfolded"}
            </p>
            {uploadResult.warnings.length > 0 ? (
              <div className="flex items-start gap-1.5 rounded-[2px] border border-[rgba(251,191,36,0.35)] bg-[rgba(251,191,36,0.08)] p-2 text-[11px] leading-4 text-[var(--sci-gold)]">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <ul className="space-y-0.5">
                  {uploadResult.warnings.map((w, i) => (
                    <li key={`${i}-${w.slice(0, 12)}`}>{w}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : null}
      </form>
    </section>
  );
}
