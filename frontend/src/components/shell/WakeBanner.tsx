"use client";

import type { ObservatoryHealthStatus } from "@/hooks/useHealthStatus";

export interface WakeBannerProps {
  status: ObservatoryHealthStatus;
  elapsedSeconds: number;
  error?: string | null;
  onRetry: () => void;
}

export function WakeBanner({
  status,
  elapsedSeconds,
  error,
  onRetry,
}: WakeBannerProps) {
  if (status !== "waking" && status !== "offline") {
    return null;
  }

  const isWaking = status === "waking";
  const dotColor = isWaking ? "bg-[#FBBF24]" : "bg-[#FB7185]";

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--obs-border-strong)] bg-[#0f1522] px-4 py-2 text-[13px] text-[var(--p-ink)]"
    >
      <div className="flex min-w-0 items-center gap-2.5">
        <span
          aria-hidden="true"
          className={`h-2 w-2 shrink-0 rounded-full ${dotColor}`}
        />
        <span className="truncate">
          {isWaking
            ? "Waking observatory server..."
            : "Observatory server is unreachable."}
        </span>
        <span className="telemetry text-[var(--p-muted)]">
          {isWaking
            ? `${elapsedSeconds}s elapsed`
            : error
              ? error
              : "Check backend status"}
        </span>
      </div>

      <button type="button" onClick={onRetry} className="obs-btn">
        Retry
      </button>
    </div>
  );
}
