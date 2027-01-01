"use client";

import { useMemo } from "react";
import { EChartBox } from "@/components/shell/EChartBox";
import { PanelCard } from "@/components/shell/PanelCard";
import { fmtFixed } from "@/lib/astroPhysics";
import {
  OBS_CHART_COLORS,
  OBS_CHART_FONT_MONO,
  buildBaseAxisOptions,
  buildGridOptions,
  buildTooltipOptions,
  type EChartsOption,
} from "@/lib/echartsSetup";
import type { RedshiftPosteriorResponse } from "@/lib/types";

export interface RedshiftPosteriorChartProps {
  posterior: RedshiftPosteriorResponse | null | undefined;
  zTrue: number | null;
  hideZTrue?: boolean;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
}

export function RedshiftPosteriorChart({
  posterior,
  zTrue,
  hideZTrue = false,
  loading = false,
  error = null,
  onRetry,
}: RedshiftPosteriorChartProps) {
  const option = useMemo<EChartsOption>(() => {
    if (!posterior || posterior.z_grid.length === 0) return {};

    const pairs: Array<[number, number]> = posterior.z_grid.map((z, i) => [
      z,
      posterior.pdf[i] ?? 0,
    ]);

    const intervals =
      posterior.hdi90_intervals && posterior.hdi90_intervals.length > 0
        ? posterior.hdi90_intervals
        : [[posterior.hdi90_low, posterior.hdi90_high]];

    const markAreaData: Array<
      [{ xAxis: number; itemStyle: { color: string } }, { xAxis: number }]
    > = intervals
      .filter(
        (pair) =>
          pair.length >= 2 &&
          Number.isFinite(pair[0]) &&
          Number.isFinite(pair[1]),
      )
      .map(([lo, hi]) => [
        {
          xAxis: lo,
          itemStyle: {
            color: "rgba(90, 185, 252, 0.16)",
          },
        },
        { xAxis: hi },
      ]);

    const markLines: Array<{
      xAxis: number;
      lineStyle: { color: string; width: number; type: "solid" | "dashed" };
      label: {
        show: boolean;
        formatter: string;
        color: string;
        fontFamily: string;
        fontSize: number;
        position: "insideEndTop";
      };
    }> = [
      {
        xAxis: posterior.z_map,
        lineStyle: {
          color: OBS_CHART_COLORS.accent,
          width: 1.6,
          type: "solid",
        },
        label: {
          show: true,
          formatter: `z_map ${fmtFixed(posterior.z_map, 3)}`,
          color: OBS_CHART_COLORS.accent,
          fontFamily: OBS_CHART_FONT_MONO,
          fontSize: 10,
          position: "insideEndTop",
        },
      },
    ];

    if (!hideZTrue && zTrue !== null && Number.isFinite(zTrue)) {
      markLines.push({
        xAxis: zTrue,
        lineStyle: {
          color: OBS_CHART_COLORS.gold,
          width: 1.4,
          type: "dashed",
        },
        label: {
          show: true,
          formatter: `z_true ${fmtFixed(zTrue, 3)}`,
          color: OBS_CHART_COLORS.gold,
          fontFamily: OBS_CHART_FONT_MONO,
          fontSize: 10,
          position: "insideEndTop",
        },
      });
    }

    return {
      backgroundColor: "transparent",
      animationDuration: 180,
      animationEasing: "cubicOut",
      grid: buildGridOptions({
        left: 44,
        right: 18,
        top: 26,
        bottom: 44,
      }),
      tooltip: buildTooltipOptions({
        trigger: "axis",
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : [];
          if (items.length === 0) return "";
          const first = items[0] as { data?: [number, number] };
          const d = first?.data;
          if (!d) return "";
          return `z = ${fmtFixed(d[0], 4)}<br/>p(z) = ${fmtFixed(d[1], 2)}`;
        },
      }),
      xAxis: {
        type: "value",
        min: 0,
        max: 0.45,
        ...buildBaseAxisOptions("Redshift z"),
        nameLocation: "middle",
        nameGap: 26,
      },
      yAxis: {
        type: "value",
        ...buildBaseAxisOptions(),
        axisLabel: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_MONO,
          fontSize: 10,
        },
      },
      series: [
        {
          name: "Posterior p(z)",
          type: "line",
          data: pairs,
          showSymbol: false,
          smooth: true,
          lineStyle: {
            color: OBS_CHART_COLORS.cyan,
            width: 2,
          },
          areaStyle: {
            color: {
              type: "linear",
              x: 0,
              y: 0,
              x2: 0,
              y2: 1,
              colorStops: [
                { offset: 0, color: "rgba(34, 211, 238, 0.24)" },
                { offset: 1, color: "rgba(34, 211, 238, 0.02)" },
              ],
            },
          },
          markArea: {
            silent: true,
            data: markAreaData,
          },
          markLine: {
            symbol: "none",
            silent: true,
            animation: false,
            data: markLines,
          },
        },
      ],
    };
  }, [posterior, zTrue, hideZTrue]);

  return (
    <PanelCard
      title="Redshift posterior p(z | x)"
      subtitle={
        posterior
          ? `z_map ${fmtFixed(posterior.z_map, 4)} · 90% HDI [${fmtFixed(posterior.hdi90_low, 3)}, ${fmtFixed(posterior.hdi90_high, 3)}]`
          : "MDN uncertainty distribution"
      }
      loading={loading && !posterior}
      loadingLabel="Loading posterior..."
      error={error}
      onRetry={onRetry}
      padded={false}
      className="min-h-[220px] flex-1"
    >
      {posterior ? (
        <div className="flex h-full min-h-[180px] flex-col">
          <div className="grid shrink-0 grid-cols-3 divide-x divide-[var(--obs-border)] border-b border-[var(--obs-border)] px-3 py-1.5 text-[11px]">
            <div className="pr-2">
              <span className="text-[var(--p-muted)]">Aleatoric σ </span>
              <span className="telemetry text-[var(--p-ink)]">
                {fmtFixed(posterior.aleatoric_std, 4)}
              </span>
            </div>
            <div className="px-2">
              <span className="text-[var(--p-muted)]">Epistemic σ </span>
              <span className="telemetry text-[var(--p-ink)]">
                {fmtFixed(posterior.epistemic_std, 4)}
              </span>
            </div>
            <div className="pl-2 text-right">
              <span className="text-[var(--p-muted)]">Total σ </span>
              <span className="telemetry text-[var(--sci-cyan)]">
                {fmtFixed(posterior.z_std, 4)}
              </span>
            </div>
          </div>

          {posterior.is_bimodal ? (
            <div
              role="note"
              className="mx-3 mt-2 shrink-0 border-l-2 border-[var(--sci-coral)] bg-[rgba(251,113,133,0.08)] px-2.5 py-1.5 text-[12px] leading-4 text-[var(--sci-coral)]"
            >
              <span>Bimodal posterior detected: </span>
              <span className="telemetry text-[var(--p-ink)]">
                {posterior.modes
                  .map((m) => `z=${fmtFixed(m.z, 3)} (${fmtFixed(m.density, 1)})`)
                  .join(", ")}
              </span>
            </div>
          ) : null}

          <div className="min-h-[145px] flex-1 px-1 pb-1">
            <EChartBox
              option={option}
              className="h-full min-h-[145px]"
              ariaLabel={`Redshift posterior probability density peaking at z=${fmtFixed(posterior.z_map, 4)}`}
            />
          </div>
        </div>
      ) : (
        <div className="flex min-h-[160px] items-center justify-center px-4 text-[13px] text-[var(--p-muted)]">
          Select a galaxy to view its redshift posterior.
        </div>
      )}
    </PanelCard>
  );
}
