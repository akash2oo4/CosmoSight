"use client";

import { useEffect, useState, type ReactNode } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { Menu, X } from "lucide-react";
import { useHealthStatus } from "@/hooks/useHealthStatus";
import { WakeBanner } from "./WakeBanner";

interface NavTab {
  href: string;
  label: string;
  hotkey: string;
}

const NAV_TABS: readonly NavTab[] = [
  { href: "/app/sky", label: "Sky Explorer", hotkey: "1" },
  { href: "/app/universe", label: "Latent Universe", hotkey: "2" },
  { href: "/app/transits", label: "Exoplanet Transits", hotkey: "3" },
  { href: "/app/research", label: "Research Lab", hotkey: "4" },
] as const;

export interface ObservatoryShellProps {
  children: ReactNode;
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName.toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") {
    return true;
  }
  return target.isContentEditable;
}

export function ObservatoryShell({ children }: ObservatoryShellProps) {
  const pathname = usePathname();
  const router = useRouter();
  const { status, health, elapsedSeconds, error, retryNow } = useHealthStatus();
  const [drawerOpen, setDrawerOpen] = useState(false);

  // Hotkeys 1-4 switch between observatory workspaces unless typing in a field.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === "Escape" && drawerOpen) {
        setDrawerOpen(false);
        return;
      }
      if (isEditableTarget(event.target)) return;
      const tab = NAV_TABS.find((item) => item.hotkey === event.key);
      if (tab && tab.href !== pathname) {
        router.push(tab.href);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen, pathname, router]);

  useEffect(() => {
    setDrawerOpen(false);
  }, [pathname]);

  const dotColor =
    status === "ok"
      ? "bg-[#34D399]"
      : status === "offline"
        ? "bg-[#FB7185]"
        : "bg-[#FBBF24]";

  const telemetryText =
    health && status === "ok"
      ? `ONNX CPU · ${Math.round(health.rss_mb)} MB`
      : status === "waking"
        ? "ONNX CPU · waking"
        : status === "offline"
          ? "ONNX CPU · offline"
          : "ONNX CPU · checking";

  const telemetryTitle =
    status === "ok" && health
      ? `Backend ${health.version} ok (${health.rss_mb.toFixed(1)} / ${health.rss_limit_mb} MB RSS, ${health.ort_threads} ORT threads). Click to refresh.`
      : status === "offline"
        ? "Backend unreachable. Click to retry health check."
        : "Checking backend health. Click to refresh now.";

  return (
    <div className="min-h-screen bg-[var(--p-bg)] text-[var(--p-ink)]">
      <header className="fixed inset-x-0 top-0 z-40 h-14 border-b border-[var(--obs-border)] bg-[var(--p-bg)]">
        <div className="flex h-full items-center justify-between gap-3 px-4">
          {/* Native anchor required because / is served via beforeFiles rewrite to landing.html */}
          <a
            href="/"
            className="flex shrink-0 items-center gap-2.5 text-[var(--p-ink)] transition-opacity duration-150 hover:opacity-85"
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <path
                fill="currentColor"
                d="M2.5 21.5V12a9.5 9.5 0 0 1 19 0v9.5h-6V12a3.5 3.5 0 0 0-7 0v9.5z"
              />
            </svg>
            <span className="text-[17px] font-semibold tracking-[-0.03em]">
              CosmoSight
            </span>
          </a>

          <nav
            aria-label="Observatory workspaces"
            className="hidden h-full items-center gap-1 md:flex"
          >
            {NAV_TABS.map((tab) => {
              const active =
                pathname === tab.href || pathname.startsWith(`${tab.href}/`);
              return (
                <Link
                  key={tab.href}
                  href={tab.href}
                  aria-current={active ? "page" : undefined}
                  title={`${tab.label} (shortcut ${tab.hotkey})`}
                  className="obs-nav-link"
                >
                  {tab.label}
                </Link>
              );
            })}
          </nav>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={retryNow}
              title={telemetryTitle}
              aria-label={`Refresh backend health: ${telemetryText}`}
              className="obs-telemetry-btn telemetry hidden sm:inline-flex"
            >
              <span
                aria-hidden="true"
                className={`h-2 w-2 shrink-0 rounded-full ${dotColor}`}
              />
              <span>{telemetryText}</span>
            </button>

            <button
              type="button"
              aria-label={drawerOpen ? "Close navigation menu" : "Open navigation menu"}
              aria-expanded={drawerOpen}
              aria-controls="obs-mobile-drawer"
              onClick={() => setDrawerOpen((prev) => !prev)}
              className="inline-flex h-11 w-11 items-center justify-center rounded-[2px] border border-[var(--obs-border)] bg-[var(--obs-surface)] text-[var(--p-ink)] transition-colors duration-150 hover:border-[var(--obs-border-strong)] md:hidden"
            >
              {drawerOpen ? <X size={18} /> : <Menu size={18} />}
            </button>
          </div>
        </div>
      </header>

      {drawerOpen ? (
        <nav
          id="obs-mobile-drawer"
          aria-label="Mobile observatory navigation"
          className="obs-drawer-panel fixed inset-x-0 top-14 z-30 md:hidden"
        >
          <div className="flex flex-col py-2">
            {NAV_TABS.map((tab) => {
              const active =
                pathname === tab.href || pathname.startsWith(`${tab.href}/`);
              return (
                <Link
                  key={tab.href}
                  href={tab.href}
                  aria-current={active ? "page" : undefined}
                  className={`flex min-h-[44px] items-center justify-between border-l-2 px-4 text-[14px] font-medium transition-colors duration-150 ${
                    active
                      ? "border-[var(--p-accent)] bg-[rgba(90,185,252,0.08)] text-[var(--p-ink)]"
                      : "border-transparent text-[var(--p-muted)] hover:text-[var(--p-ink)]"
                  }`}
                >
                  <span>{tab.label}</span>
                  <span className="telemetry text-[13px] text-[var(--p-muted)]">
                    {tab.hotkey}
                  </span>
                </Link>
              );
            })}
            <div className="mt-2 border-t border-[var(--obs-border)] px-4 pt-2.5 pb-1.5 sm:hidden">
              <button
                type="button"
                onClick={retryNow}
                className="obs-telemetry-btn telemetry w-full justify-start"
              >
                <span
                  aria-hidden="true"
                  className={`h-2 w-2 shrink-0 rounded-full ${dotColor}`}
                />
                <span>{telemetryText}</span>
              </button>
            </div>
          </div>
        </nav>
      ) : null}

      <div className="flex min-h-screen flex-col pt-14">
        {status === "waking" || status === "offline" ? (
          <WakeBanner
            status={status}
            elapsedSeconds={elapsedSeconds}
            error={error}
            onRetry={retryNow}
          />
        ) : null}
        <main className="flex min-h-0 flex-1 flex-col">{children}</main>
      </div>
    </div>
  );
}
