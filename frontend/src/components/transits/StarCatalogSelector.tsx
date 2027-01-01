"use client";

import { useMemo } from "react";
import { Search, X } from "lucide-react";
import type { TransitTargetSummary } from "@/lib/types";
import { fmtFixed, fmtPct } from "@/lib/astroPhysics";

export type DispositionFilter = "all" | "confirmed" | "eb" | "non_transit";

export type DispositionKind = "confirmed" | "eb" | "non_transit";

export function classifyDisposition(label: string | null | undefined): DispositionKind {
  const norm = (label ?? "").trim().toLowerCase();
  if (norm.includes("confirm") || norm.includes("planet")) {
    return "confirmed";
  }
  if (norm.includes("binary") || norm.includes("eclips") || norm === "eb") {
    return "eb";
  }
  return "non_transit";
}

export function getDispositionColor(label: string | null | undefined): string {
  const kind = classifyDisposition(label);
  if (kind === "confirmed") return "#34D399";
  if (kind === "eb") return "#FBBF24";
  return "#8891a1";
}

export function getShortDispositionLabel(label: string | null | undefined): string {
  const kind = classifyDisposition(label);
  if (kind === "confirmed") return "Confirmed";
  if (kind === "eb") return "Eclipsing Binary";
  return "Non-Transit";
}

const FILTER_OPTIONS: readonly { id: DispositionFilter; label: string; fullLabel: string }[] = [
  { id: "all", label: "All", fullLabel: "All targets" },
  { id: "confirmed", label: "Confirmed", fullLabel: "Confirmed Exoplanet" },
  { id: "eb", label: "Eclipsing", fullLabel: "Eclipsing Binary" },
  { id: "non_transit", label: "Non-Transit", fullLabel: "Non-Transit" },
];

export interface StarCatalogSelectorProps {
  targets: TransitTargetSummary[];
  totalCatalog: number;
  selectedStarId: string | null;
  filter: DispositionFilter;
  searchQuery: string;
  loading: boolean;
  error: string | null;
  isUploadMode: boolean;
  onFilterChange: (next: DispositionFilter) => void;
  onSearchChange: (next: string) => void;
  onSelectStar: (starId: string) => void;
  onRetry: () => void;
}

export function StarCatalogSelector({
  targets,
  totalCatalog,
  selectedStarId,
  filter,
  searchQuery,
  loading,
  error,
  isUploadMode,
  onFilterChange,
  onSearchChange,
  onSelectStar,
  onRetry,
}: StarCatalogSelectorProps) {
  const filteredTargets = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return targets.filter((t) => {
      if (filter !== "all" && classifyDisposition(t.true_label) !== filter) {
        return false;
      }
      if (q && !t.star_id.toLowerCase().includes(q) && !t.mission.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [targets, filter, searchQuery]);

  const counts = useMemo(() => {
    const c = { all: targets.length, confirmed: 0, eb: 0, non_transit: 0 };
    for (const t of targets) {
      c[classifyDisposition(t.true_label)] += 1;
    }
    return c;
  }, [targets]);

  return (
    <section className="obs-panel flex min-h-0 flex-1 flex-col overflow-hidden">
      <header className="obs-panel__header flex shrink-0 items-center justify-between gap-2 px-3 py-2.5">
        <h2 className="text-[14px] font-medium leading-5 text-[var(--p-ink)]">
          Star catalog
        </h2>
        <span className="telemetry text-[12px] text-[var(--p-muted)]">
          {filteredTargets.length === totalCatalog
            ? `${totalCatalog} targets`
            : `${filteredTargets.length}/${totalCatalog}`}
        </span>
      </header>

      <div className="flex shrink-0 flex-col gap-2 border-b border-[var(--obs-border)] p-2.5">
        <div
          role="group"
          aria-label="Filter targets by disposition"
          className="obs-seg grid w-full grid-cols-2"
          style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}
        >
          {FILTER_OPTIONS.map((opt, idx) => {
            const active = filter === opt.id;
            const isLeft = idx % 2 === 0;
            const isTop = idx < 2;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                aria-label={`${opt.fullLabel} (${counts[opt.id]})`}
                title={opt.fullLabel}
                onClick={() => onFilterChange(opt.id)}
                className="obs-seg__btn justify-between px-2 py-1.5 text-[12px] leading-tight"
                style={{
                  borderRight: isLeft ? "1px solid var(--obs-border)" : "0",
                  borderBottom: isTop ? "1px solid var(--obs-border)" : "0",
                }}
              >
                <span className="truncate">{opt.label}</span>
                <span
                  className={`telemetry text-[11px] ${
                    active ? "text-[var(--p-accent-ink)]" : "text-[var(--p-muted)]"
                  }`}
                >
                  {counts[opt.id]}
                </span>
              </button>
            );
          })}
        </div>

        <label className="relative block">
          <span className="sr-only">Search TIC star ID</span>
          <Search
            aria-hidden="true"
            className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--p-muted)]"
          />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search TIC ID..."
            autoComplete="off"
            spellCheck={false}
            className="h-8 w-full rounded-[2px] border border-[var(--obs-border)] bg-[var(--obs-void)] pl-8 pr-7 text-[13px] text-[var(--p-ink)] placeholder:text-[var(--p-muted)] transition-[border-color] duration-[160ms] ease-[var(--ease-out)] focus:border-[var(--p-accent)] focus:outline-none"
          />
          {searchQuery ? (
            <button
              type="button"
              onClick={() => onSearchChange("")}
              aria-label="Clear search"
              className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded-[2px] p-1 text-[var(--p-muted)] transition-[color] duration-[140ms] ease-[var(--ease-out)] hover:text-[var(--p-ink)]"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          ) : null}
        </label>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain max-h-[300px] lg:max-h-none">
        {error ? (
          <div
            role="alert"
            className="flex flex-col items-start gap-2.5 p-3 text-[13px] text-[var(--sci-coral)]"
          >
            <p className="leading-5">{error}</p>
            <button type="button" onClick={onRetry} className="obs-btn">
              Retry
            </button>
          </div>
        ) : loading ? (
          <div
            role="status"
            className="flex items-center justify-center gap-2 p-6 text-[13px] text-[var(--p-muted)]"
          >
            <span
              aria-hidden="true"
              className="h-2 w-2 rounded-full bg-[var(--p-accent)]"
            />
            <span>Loading TESS catalog...</span>
          </div>
        ) : filteredTargets.length === 0 ? (
          <div className="p-4 text-[13px] text-[var(--p-muted)]">
            No targets match the current filter and search query.
          </div>
        ) : (
          <ul role="listbox" aria-label="TESS transit targets" className="divide-y divide-[var(--obs-border)]">
            {filteredTargets.map((target) => {
              const selected = !isUploadMode && target.star_id === selectedStarId;
              const dotColor = getDispositionColor(target.true_label);
              return (
                <li key={target.star_id} role="option" aria-selected={selected}>
                  <button
                    type="button"
                    onClick={() => onSelectStar(target.star_id)}
                    title={`${target.star_id} (${target.true_label})`}
                    className={`flex w-full flex-col gap-1 border-l-2 px-3 py-2 text-left transition-[background-color,border-color] duration-[150ms] ease-[var(--ease-out)] ${
                      selected
                        ? "border-l-[var(--p-accent)] bg-[rgba(90,185,252,0.10)]"
                        : "border-l-transparent bg-transparent hover:bg-[var(--obs-elevated)]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex min-w-0 items-center gap-2">
                        <span
                          aria-hidden="true"
                          className="h-2 w-2 shrink-0 rounded-full"
                          style={{ backgroundColor: dotColor }}
                        />
                        <span className="telemetry truncate text-[13px] font-medium text-[var(--p-ink)]">
                          {target.star_id}
                        </span>
                      </span>
                      <span
                        className="telemetry shrink-0 text-[12px]"
                        style={{
                          color:
                            target.patchtst_planet_prob >= 0.5
                              ? "#34D399"
                              : "var(--p-muted)",
                        }}
                      >
                        {fmtPct(target.patchtst_planet_prob, 0, true)}
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2 text-[12px] text-[var(--p-muted)]">
                      <span className="telemetry">
                        {fmtFixed(target.period_days, 2)} d
                      </span>
                      <span className="telemetry">
                        {fmtFixed(target.transit_depth_ppm, 0)} ppm
                      </span>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <footer className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-t border-[var(--obs-border)] bg-[var(--obs-void)] px-3 py-2 text-[11px] text-[var(--p-muted)]">
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="h-2 w-2 rounded-full bg-[#34D399]" />
          <span>Confirmed</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="h-2 w-2 rounded-full bg-[#FBBF24]" />
          <span>EB</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="h-2 w-2 rounded-full bg-[#8891a1]" />
          <span>Non-Transit</span>
        </span>
      </footer>
    </section>
  );
}
