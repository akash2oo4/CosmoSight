import type { ReactNode } from "react";

export interface PanelCardProps {
  title?: string;
  subtitle?: string;
  titleSize?: "sm" | "md";
  actions?: ReactNode;
  loading?: boolean;
  loadingLabel?: string;
  error?: string | null;
  onRetry?: () => void;
  padded?: boolean;
  className?: string;
  bodyClassName?: string;
  id?: string;
  children: ReactNode;
}

/**
 * Flat observatory panel (#0B0F1A, 1px hairline border, 2px sharp radius).
 * Keep layout flat: never nest PanelCard inside PanelCard.
 */
export function PanelCard({
  title,
  subtitle,
  titleSize = "sm",
  actions,
  loading = false,
  loadingLabel = "Loading data...",
  error = null,
  onRetry,
  padded = true,
  className = "",
  bodyClassName = "",
  id,
  children,
}: PanelCardProps) {
  const hasHeader = Boolean(title || subtitle || actions);
  const headingClass =
    titleSize === "md"
      ? "text-[16px] font-medium leading-5 text-[var(--p-ink)]"
      : "text-[14px] font-medium leading-5 text-[var(--p-ink)]";

  return (
    <section
      id={id}
      className={`obs-panel flex min-w-0 flex-col overflow-hidden ${className}`}
    >
      {hasHeader ? (
        <header className="obs-panel__header flex shrink-0 items-center justify-between gap-3 px-3.5 py-2.5">
          <div className="min-w-0">
            {title ? <h2 className={headingClass}>{title}</h2> : null}
            {subtitle ? (
              <p className="mt-0.5 truncate text-[13px] leading-4 text-[var(--p-muted)]">
                {subtitle}
              </p>
            ) : null}
          </div>
          {actions ? (
            <div className="flex shrink-0 items-center gap-2">{actions}</div>
          ) : null}
        </header>
      ) : null}

      <div
        className={`relative min-h-0 min-w-0 flex-1 ${padded ? "p-3.5" : ""} ${bodyClassName}`}
      >
        {error ? (
          <div
            role="alert"
            className="flex h-full min-h-[96px] flex-col items-start justify-center gap-2.5 text-[13px] text-[var(--sci-coral)]"
          >
            <p className="leading-5">{error}</p>
            {onRetry ? (
              <button type="button" onClick={onRetry} className="obs-btn">
                Retry
              </button>
            ) : null}
          </div>
        ) : loading ? (
          <div
            role="status"
            className="flex h-full min-h-[96px] items-center justify-center gap-2 text-[13px] text-[var(--p-muted)]"
          >
            <span
              aria-hidden="true"
              className="h-2 w-2 rounded-full bg-[var(--p-accent)]"
            />
            <span>{loadingLabel}</span>
          </div>
        ) : (
          children
        )}
      </div>
    </section>
  );
}
