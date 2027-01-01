"use client";

import { useMemo } from "react";
import { EChartBox } from "@/components/shell/EChartBox";
import { PanelCard } from "@/components/shell/PanelCard";
import {
  OBS_CHART_COLORS,
  OBS_CHART_FONT_MONO,
  OBS_CHART_FONT_SANS,
  buildBaseAxisOptions,
  buildTooltipOptions,
  getObservatoryBaseOption,
  type EChartsOption,
} from "@/lib/echartsSetup";
import type { CustomSeriesOption } from "echarts/charts";
import type { TransitGlobalView, TransitLocalView } from "@/lib/types";
import { fmtFixed } from "@/lib/astroPhysics";

export type LightCurveViewMode = "global" | "local";

interface AttnStrip {
  x0: number;
  x1: number;
  attn: number;
}

function attentionToRgba(rawAttn: number): string {
  const a = Number.isFinite(rawAttn) ? Math.max(0, Math.min(1, rawAttn)) : 0;
  if (a <= 0.14) return "rgba(34, 211, 238, 0)";
  if (a <= 0.56) {
    const t = (a - 0.14) / 0.42;
    const alpha = t * 0.28;
    return `rgba(34, 211, 238, ${alpha.toFixed(3)})`;
  }
  const t = (a - 0.56) / 0.44;
  const r = Math.round(34 + (251 - 34) * t);
  const g = Math.round(211 + (191 - 211) * t);
  const b = Math.round(238 + (36 - 238) * t);
  const alpha = 0.28 + t * 0.18;
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
}

function fmtAxisTick(value: number): string {
  if (!Number.isFinite(value)) return "";
  if (Math.abs(value) < 0.0001) return "0";
  const rounded = Number(value.toFixed(2));
  if (Math.abs(rounded) < 0.0001) return "0";
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(2);
}

function buildAttentionStrips(
  xs: number[],
  attns: number[],
  maxStrips = 260,
): AttnStrip[] {
  const n = Math.min(xs.length, attns.length);
  if (n < 2) return [];
  const stride = Math.max(1, Math.ceil(n / maxStrips));
  const strips: AttnStrip[] = [];

  for (let i = 0; i < n; i += stride) {
    const endIdx = Math.min(n - 1, i + stride);
    let maxA = 0;
    for (let j = i; j < endIdx; j++) {
      const v = attns[j];
      if (Number.isFinite(v) && v > maxA) {
        maxA = v;
      }
    }
    const x0 = xs[i];
    const x1 = xs[endIdx];
    if (!Number.isFinite(x0) || !Number.isFinite(x1) || x1 <= x0 || maxA <= 0.14) {
      continue;
    }
    strips.push({ x0, x1, attn: maxA });
  }
  return strips;
}

function createAttentionStripSeries(
  strips: AttnStrip[],
  minStripWidth: number,
): CustomSeriesOption {
  return {
    name: "PatchTST attention",
    type: "custom",
    silent: true,
    clip: true,
    z: 1,
    tooltip: { show: false },
    renderItem: (params, api) => {
      const coordSys = params.coordSys as unknown as {
        x: number;
        y: number;
        width: number;
        height: number;
      };
      const x0 = Number(api.value(0));
      const x1 = Number(api.value(1));
      const attn = Number(api.value(2));
      const p0 = api.coord([x0, 0]);
      const p1 = api.coord([x1, 0]);
      const left = Math.min(p0[0], p1[0]);
      const width = Math.max(minStripWidth, Math.abs(p1[0] - p0[0]) + 0.5);
      return {
        type: "rect",
        shape: {
          x: left,
          y: coordSys.y,
          width,
          height: coordSys.height,
        },
        style: {
          fill: attentionToRgba(attn),
        },
      };
    },
    data: strips.map((s) => [s.x0, s.x1, s.attn]),
  };
}

export interface LightCurveAttnChartProps {
  title: string;
  subtitle: string;
  globalView: TransitGlobalView | null;
  localView: TransitLocalView | null;
  phaseFolded: boolean;
  viewMode: LightCurveViewMode;
  showAttention: boolean;
  loading: boolean;
  error: string | null;
  onViewModeChange: (next: LightCurveViewMode) => void;
  onToggleAttention: () => void;
  onRetry?: () => void;
}

export function LightCurveAttnChart({
  title,
  subtitle,
  globalView,
  localView,
  phaseFolded,
  viewMode,
  showAttention,
  loading,
  error,
  onViewModeChange,
  onToggleAttention,
  onRetry,
}: LightCurveAttnChartProps) {
  const effectiveMode: LightCurveViewMode =
    !phaseFolded && viewMode === "local" ? "global" : viewMode;

  const { option, gapCount, xLabel } = useMemo(() => {
    const empty = {
      option: getObservatoryBaseOption(),
      gapCount: 0,
      xLabel: phaseFolded ? "Orbital phase" : "Time (days)",
    };

    if (effectiveMode === "global" && globalView && globalView.time.length > 0) {
      const n = Math.min(globalView.time.length, globalView.flux.length);
      const fluxPairs: [number, number | null][] = [];
      let gaps = 0;
      let validMin = Infinity;
      let validMax = -Infinity;

      for (let i = 0; i < n; i++) {
        const x = globalView.time[i];
        const valid = (globalView.valid_mask[i] ?? 1) !== 0;
        const y = globalView.flux[i];
        if (!valid || !Number.isFinite(y)) {
          fluxPairs.push([x, null]);
          gaps += 1;
        } else {
          fluxPairs.push([x, y]);
          if (y < validMin) validMin = y;
          if (y > validMax) validMax = y;
        }
      }

      const attnStrips = showAttention
        ? buildAttentionStrips(globalView.time, globalView.attention, 260)
        : [];

      const xMin = globalView.time[0];
      const xMax = globalView.time[n - 1];
      const span =
        Number.isFinite(validMin) && Number.isFinite(validMax) && validMax > validMin
          ? validMax - validMin
          : 0.01;
      const yMin = Number.isFinite(validMin) ? validMin - span * 0.14 : undefined;
      const yMax = Number.isFinite(validMax) ? validMax + span * 0.12 : undefined;

      const label = phaseFolded ? "Orbital phase (cycles)" : "Time (days)";
      const chartOpt: EChartsOption = {
        ...getObservatoryBaseOption(),
        animationDuration: 180,
        grid: {
          left: 62,
          right: 34,
          top: 22,
          bottom: 70,
          containLabel: false,
        },
        tooltip: buildTooltipOptions({
          trigger: "axis",
          axisPointer: {
            type: "line",
            lineStyle: { color: "rgba(90,185,252,0.55)", width: 1, type: "dashed" },
          },
          formatter: (params: unknown) => {
            const list = Array.isArray(params) ? params : [params];
            const fluxEntry = list.find(
              (p) =>
                typeof p === "object" &&
                p !== null &&
                (p as { seriesName?: string }).seriesName === "Relative flux",
            ) as { data?: [number, number | null]; dataIndex?: number } | undefined;
            if (!fluxEntry || !Array.isArray(fluxEntry.data)) return "";
            const [xVal, yVal] = fluxEntry.data;
            const idx = fluxEntry.dataIndex ?? -1;
            const attnVal = idx >= 0 ? globalView.attention[idx] : undefined;
            const yStr = yVal === null ? "sector gap (masked)" : fmtFixed(yVal, 5);
            const attnStr =
              attnVal !== undefined && Number.isFinite(attnVal)
                ? fmtFixed(attnVal, 3)
                : "n/a";
            return [
              `<div style="font-family:${OBS_CHART_FONT_MONO};font-size:12px;line-height:1.5">`,
              `<div style="color:${OBS_CHART_COLORS.muted}">${phaseFolded ? "Phase" : "Time"}: <span style="color:${OBS_CHART_COLORS.ink}">${fmtFixed(xVal, 4)}</span></div>`,
              `<div>Flux: <span style="color:${OBS_CHART_COLORS.accent}">${yStr}</span></div>`,
              `<div>PatchTST attention: <span style="color:${OBS_CHART_COLORS.gold}">${attnStr}</span></div>`,
              `</div>`,
            ].join("");
          },
        }),
        xAxis: {
          ...buildBaseAxisOptions(label),
          type: "value",
          min: xMin,
          max: xMax,
          nameLocation: "middle",
          nameGap: 26,
          nameTextStyle: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_SANS,
            fontSize: 12,
          },
          axisLabel: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_MONO,
            fontSize: 11,
            hideOverlap: true,
            formatter: fmtAxisTick,
          },
        },
        yAxis: {
          ...buildBaseAxisOptions("Normalized flux"),
          type: "value",
          min: yMin,
          max: yMax,
          scale: true,
          nameLocation: "middle",
          nameGap: 46,
          nameTextStyle: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_SANS,
            fontSize: 12,
          },
          axisLabel: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_MONO,
            fontSize: 11,
            formatter: (v: number) => v.toFixed(3),
          },
        },
        dataZoom: [
          {
            type: "inside",
            xAxisIndex: 0,
            filterMode: "none",
          },
          {
            type: "slider",
            xAxisIndex: 0,
            filterMode: "none",
            height: 20,
            bottom: 10,
            borderColor: "rgba(148, 163, 184, 0.22)",
            backgroundColor: "#05070D",
            fillerColor: "rgba(90, 185, 252, 0.16)",
            handleStyle: {
              color: "#5ab9fc",
              borderColor: "#5ab9fc",
            },
            moveHandleStyle: {
              color: "rgba(90, 185, 252, 0.45)",
            },
            dataBackground: {
              lineStyle: { color: "rgba(148, 163, 184, 0.35)" },
              areaStyle: { color: "rgba(148, 163, 184, 0.08)" },
            },
            labelFormatter: (val: number) => fmtAxisTick(val),
            textStyle: {
              color: OBS_CHART_COLORS.muted,
              fontFamily: OBS_CHART_FONT_MONO,
              fontSize: 10,
            },
          },
        ],
        series: [
          ...(showAttention && attnStrips.length > 0
            ? [createAttentionStripSeries(attnStrips, 1.2)]
            : []),
          {
            name: "Relative flux",
            type: "line",
            z: 3,
            showSymbol: false,
            connectNulls: false,
            sampling: undefined,
            lineStyle: {
              color: OBS_CHART_COLORS.ink,
              width: 1.4,
            },
            data: fluxPairs,
            ...(phaseFolded
              ? {
                  markLine: {
                    silent: true,
                    symbol: ["none", "none"],
                    lineStyle: {
                      color: "rgba(90, 185, 252, 0.45)",
                      type: "dashed",
                      width: 1,
                    },
                    label: {
                      show: true,
                      position: "insideEndTop",
                      formatter: "Phase 0",
                      color: OBS_CHART_COLORS.accent,
                      fontFamily: OBS_CHART_FONT_MONO,
                      fontSize: 10,
                    },
                    data: [{ xAxis: 0 }],
                  },
                }
              : {}),
          },
        ],
      };

      return { option: chartOpt, gapCount: gaps, xLabel: label };
    }

    if (effectiveMode === "local" && localView && localView.phase.length > 0) {
      const n = Math.min(localView.phase.length, localView.flux.length);
      const fluxPairs: [number, number | null][] = [];
      let validMin = Infinity;
      let validMax = -Infinity;

      for (let i = 0; i < n; i++) {
        const x = localView.phase[i];
        const y = localView.flux[i];
        if (!Number.isFinite(y)) {
          fluxPairs.push([x, null]);
        } else {
          fluxPairs.push([x, y]);
          if (y < validMin) validMin = y;
          if (y > validMax) validMax = y;
        }
      }

      const attnStrips = showAttention
        ? buildAttentionStrips(localView.phase, localView.attention, 210)
        : [];
      const xMin = localView.phase[0];
      const xMax = localView.phase[n - 1];
      const span =
        Number.isFinite(validMin) && Number.isFinite(validMax) && validMax > validMin
          ? validMax - validMin
          : 0.01;
      const yMin = Number.isFinite(validMin) ? validMin - span * 0.16 : undefined;
      const yMax = Number.isFinite(validMax) ? validMax + span * 0.12 : undefined;

      const chartOpt: EChartsOption = {
        ...getObservatoryBaseOption(),
        animationDuration: 180,
        grid: {
          left: 62,
          right: 34,
          top: 22,
          bottom: 70,
          containLabel: false,
        },
        tooltip: buildTooltipOptions({
          trigger: "axis",
          axisPointer: {
            type: "line",
            lineStyle: { color: "rgba(90,185,252,0.55)", width: 1, type: "dashed" },
          },
          formatter: (params: unknown) => {
            const list = Array.isArray(params) ? params : [params];
            const fluxEntry = list.find(
              (p) =>
                typeof p === "object" &&
                p !== null &&
                (p as { seriesName?: string }).seriesName === "Local flux",
            ) as { data?: [number, number | null]; dataIndex?: number } | undefined;
            if (!fluxEntry || !Array.isArray(fluxEntry.data)) return "";
            const [xVal, yVal] = fluxEntry.data;
            const idx = fluxEntry.dataIndex ?? -1;
            const attnVal = idx >= 0 ? localView.attention[idx] : undefined;
            return [
              `<div style="font-family:${OBS_CHART_FONT_MONO};font-size:12px;line-height:1.5">`,
              `<div style="color:${OBS_CHART_COLORS.muted}">Local phase: <span style="color:${OBS_CHART_COLORS.ink}">${fmtFixed(xVal, 4)}</span></div>`,
              `<div>Flux: <span style="color:${OBS_CHART_COLORS.accent}">${yVal === null ? "masked" : fmtFixed(yVal, 5)}</span></div>`,
              `<div>PatchTST attention: <span style="color:${OBS_CHART_COLORS.gold}">${attnVal !== undefined ? fmtFixed(attnVal, 3) : "n/a"}</span></div>`,
              `</div>`,
            ].join("");
          },
        }),
        xAxis: {
          ...buildBaseAxisOptions("Phase offset from transit center (0.0)"),
          type: "value",
          min: xMin,
          max: xMax,
          nameLocation: "middle",
          nameGap: 26,
          nameTextStyle: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_SANS,
            fontSize: 12,
          },
          axisLabel: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_MONO,
            fontSize: 11,
            hideOverlap: true,
            formatter: fmtAxisTick,
          },
        },
        yAxis: {
          ...buildBaseAxisOptions("Normalized flux"),
          type: "value",
          min: yMin,
          max: yMax,
          scale: true,
          nameLocation: "middle",
          nameGap: 46,
          nameTextStyle: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_SANS,
            fontSize: 12,
          },
          axisLabel: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_MONO,
            fontSize: 11,
            formatter: (v: number) => v.toFixed(3),
          },
        },
        dataZoom: [
          {
            type: "inside",
            xAxisIndex: 0,
            filterMode: "none",
          },
          {
            type: "slider",
            xAxisIndex: 0,
            filterMode: "none",
            height: 20,
            bottom: 10,
            borderColor: "rgba(148, 163, 184, 0.22)",
            backgroundColor: "#05070D",
            fillerColor: "rgba(90, 185, 252, 0.16)",
            handleStyle: { color: "#5ab9fc", borderColor: "#5ab9fc" },
            moveHandleStyle: { color: "rgba(90, 185, 252, 0.45)" },
            dataBackground: {
              lineStyle: { color: "rgba(148, 163, 184, 0.35)" },
              areaStyle: { color: "rgba(148, 163, 184, 0.08)" },
            },
            labelFormatter: (val: number) => fmtAxisTick(val),
            textStyle: {
              color: OBS_CHART_COLORS.muted,
              fontFamily: OBS_CHART_FONT_MONO,
              fontSize: 10,
            },
          },
        ],
        series: [
          ...(showAttention && attnStrips.length > 0
            ? [createAttentionStripSeries(attnStrips, 1.5)]
            : []),
          {
            name: "Local flux",
            type: "line",
            z: 3,
            showSymbol: true,
            symbolSize: 3,
            connectNulls: false,
            lineStyle: { color: OBS_CHART_COLORS.accent, width: 1.6 },
            itemStyle: { color: OBS_CHART_COLORS.ink },
            data: fluxPairs,
            markLine: {
              silent: true,
              symbol: ["none", "none"],
              lineStyle: {
                color: OBS_CHART_COLORS.gold,
                type: "dashed",
                width: 1,
              },
              label: {
                show: true,
                position: "insideEndTop",
                formatter: "Transit center 0.0",
                color: OBS_CHART_COLORS.gold,
                fontFamily: OBS_CHART_FONT_MONO,
                fontSize: 10,
              },
              data: [{ xAxis: 0 }],
            },
          },
        ],
      };

      return { option: chartOpt, gapCount: 0, xLabel: "Local phase offset" };
    }

    return empty;
  }, [effectiveMode, globalView, localView, phaseFolded, showAttention]);

  const actions = (
    <div className="flex flex-wrap items-center gap-2">
      <div role="group" aria-label="Light curve view mode" className="obs-seg flex-wrap">
        <button
          type="button"
          aria-pressed={effectiveMode === "global"}
          onClick={() => onViewModeChange("global")}
          className="obs-seg__btn text-[12px]"
        >
          {phaseFolded ? "Full orbit phase view" : "Unfolded time series (days)"}
        </button>
        <button
          type="button"
          disabled={!phaseFolded}
          aria-pressed={effectiveMode === "local"}
          onClick={() => onViewModeChange("local")}
          title={
            phaseFolded
              ? "Zoom centered on phase 0.0"
              : "Provide a period or ensure a BLS peak is detected to enable phase folding."
          }
          className="obs-seg__btn text-[12px]"
        >
          Local transit zoom
        </button>
      </div>

      <div role="group" aria-label="PatchTST temporal attention overlay" className="obs-seg">
        <button
          type="button"
          aria-pressed={showAttention}
          onClick={() => {
            if (!showAttention) onToggleAttention();
          }}
          className="obs-seg__btn text-[12px]"
        >
          Attention on
        </button>
        <button
          type="button"
          aria-pressed={!showAttention}
          onClick={() => {
            if (showAttention) onToggleAttention();
          }}
          className="obs-seg__btn text-[12px]"
        >
          Off
        </button>
      </div>
    </div>
  );

  return (
    <PanelCard
      title={title}
      subtitle={subtitle}
      titleSize="md"
      loading={loading}
      loadingLabel="Loading photometry and PatchTST attention..."
      error={error}
      onRetry={onRetry}
      padded={false}
      className="flex-1"
      bodyClassName="flex flex-col"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--obs-border)] bg-[var(--obs-surface)] px-3.5 py-2">
        {actions}
      </div>

      {!phaseFolded ? (
        <div className="border-b border-[rgba(251,191,36,0.28)] bg-[rgba(251,191,36,0.06)] px-3.5 py-2 text-[12px] text-[var(--sci-gold)]">
          Local phase fold is inactive without an orbital period or BLS peak. Enter a period in days in the upload panel to fold around phase 0.0.
        </div>
      ) : null}

      <div className="min-h-[300px] flex-1 px-2 pt-2 lg:min-h-[340px]">
        <EChartBox
          option={option}
          className="h-full min-h-[300px] lg:min-h-[340px]"
          ariaLabel={`${title} ${xLabel} photometric light curve chart`}
        />
      </div>

      <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--obs-border)] bg-[var(--obs-void)] px-3.5 py-2 text-[12px] text-[var(--p-muted)]">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-2">
            <span>PatchTST attention</span>
            <span
              aria-hidden="true"
              className="inline-block h-2 w-16 rounded-[1px]"
              style={{
                background:
                  "linear-gradient(90deg, rgba(34,211,238,0) 0%, #22D3EE 55%, #FBBF24 100%)",
              }}
            />
          </span>
          {effectiveMode === "global" && gapCount > 0 ? (
            <span className="telemetry text-[11px]">
              {gapCount} masked gap bins rendered as breaks
            </span>
          ) : null}
        </div>
        <span className="text-[11px]">Scroll to zoom · Drag slider to pan</span>
      </footer>
    </PanelCard>
  );
}
