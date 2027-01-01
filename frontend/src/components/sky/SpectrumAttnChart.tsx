"use client";

import { useMemo, useState } from "react";
import { EChartBox } from "@/components/shell/EChartBox";
import { PanelCard } from "@/components/shell/PanelCard";
import {
  fmtFixed,
  getShiftedEmissionLines,
  staggerEmissionLabels,
} from "@/lib/astroPhysics";
import {
  OBS_CHART_COLORS,
  OBS_CHART_FONT_MONO,
  buildBaseAxisOptions,
  buildGridOptions,
  buildTooltipOptions,
  type EChartsOption,
} from "@/lib/echartsSetup";
import type { SpectrumData } from "@/lib/types";

export type MarkerRedshiftMode = "z_true" | "z_pred";

export interface SpectrumAttnChartProps {
  spectrum: SpectrumData | null | undefined;
  zTrue: number | null;
  zPred: number | null;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  nearestMatchMeta?: {
    objId: string;
    cosineSimilarity: number;
  } | null;
}

export function SpectrumAttnChart({
  spectrum,
  zTrue,
  zPred,
  loading = false,
  error = null,
  onRetry,
  nearestMatchMeta = null,
}: SpectrumAttnChartProps) {
  const [markerMode, setMarkerMode] = useState<MarkerRedshiftMode>("z_true");

  const effectiveMode: MarkerRedshiftMode =
    nearestMatchMeta && markerMode === "z_true" && zTrue === null
      ? "z_pred"
      : markerMode;

  const activeZ =
    effectiveMode === "z_true" ? (zTrue ?? zPred ?? 0) : (zPred ?? zTrue ?? 0);

  const option = useMemo<EChartsOption>(() => {
    if (!spectrum || spectrum.wavelength_angstrom.length === 0) {
      return {};
    }

    const wl = spectrum.wavelength_angstrom;
    const flux = spectrum.flux;
    const ivar = spectrum.ivar_mask;
    const attn = spectrum.spectral_attn;

    const fluxPoints: Array<[number, number | null]> = new Array(wl.length);
    let maxAttn = 0;
    for (let i = 0; i < wl.length; i++) {
      const masked = ivar[i] === 0;
      const val = flux[i];
      fluxPoints[i] = [wl[i], masked || !Number.isFinite(val) ? null : val];
      const a = attn[i];
      if (Number.isFinite(a) && a > maxAttn) maxAttn = a;
    }

    const attnScale = maxAttn > 0 ? maxAttn : 1;
    const attnPoints: Array<[number, number]> = new Array(wl.length);
    for (let i = 0; i < wl.length; i++) {
      const a = Number.isFinite(attn[i]) ? attn[i] / attnScale : 0;
      attnPoints[i] = [wl[i], a];
    }

    const shifted = getShiftedEmissionLines(activeZ, 3800, 9200);
    const staggered = staggerEmissionLabels(shifted, 350, 4);

    const markLineData = staggered.map((line) => ({
      xAxis: line.observedAngstrom,
      name: line.name,
      lineStyle: {
        color: "rgba(251, 191, 36, 0.58)",
        width: 1,
        type: "dashed" as const,
      },
      label: {
        show: true,
        formatter: `${line.name}`,
        position: "end" as const,
        distance: 4 + line.lane * 13,
        color: OBS_CHART_COLORS.gold,
        fontFamily: OBS_CHART_FONT_MONO,
        fontSize: 10,
      },
    }));

    return {
      backgroundColor: "transparent",
      animationDuration: 180,
      animationEasing: "cubicOut",
      grid: buildGridOptions({
        left: 54,
        right: 18,
        top: 66,
        bottom: 40,
      }),
      tooltip: buildTooltipOptions({
        trigger: "axis",
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : [];
          if (items.length === 0) return "";
          const first = items[0] as { dataIndex?: number };
          const idx = first?.dataIndex ?? -1;
          if (idx < 0 || idx >= wl.length) return "";
          const lambda = wl[idx];
          const isMasked = ivar[idx] === 0;
          const fStr = isMasked ? "masked" : fmtFixed(flux[idx], 3);
          const aStr = fmtFixed(attn[idx], 4);
          return [
            `λ ${fmtFixed(lambda, 1)} A`,
            `Flux: ${fStr}`,
            `Attn: ${aStr}`,
          ].join("<br/>");
        },
      }),
      dataZoom: [
        {
          type: "inside",
          xAxisIndex: 0,
          filterMode: "none",
        },
      ],
      xAxis: {
        type: "value",
        min: 3800,
        max: 9200,
        ...buildBaseAxisOptions("Wavelength (A)"),
        nameLocation: "middle",
        nameGap: 24,
      },
      yAxis: [
        {
          type: "value",
          scale: true,
          ...buildBaseAxisOptions("Flux"),
          nameLocation: "middle",
          nameRotate: 90,
          nameGap: 38,
          axisLabel: {
            color: OBS_CHART_COLORS.muted,
            fontFamily: OBS_CHART_FONT_MONO,
            fontSize: 10,
          },
        },
        {
          type: "value",
          min: 0,
          max: 4,
          show: false,
        },
      ],
      series: [
        {
          name: "Attention",
          type: "line",
          yAxisIndex: 1,
          data: attnPoints,
          showSymbol: false,
          silent: true,
          lineStyle: {
            color: "rgba(34, 211, 238, 0.35)",
            width: 1,
          },
          areaStyle: {
            color: "rgba(34, 211, 238, 0.18)",
          },
          z: 1,
        },
        {
          name: "Flux",
          type: "line",
          yAxisIndex: 0,
          data: fluxPoints,
          connectNulls: false,
          showSymbol: false,
          lineStyle: {
            color: OBS_CHART_COLORS.ink,
            width: 1.25,
          },
          z: 3,
          markLine: {
            symbol: "none",
            silent: true,
            animation: false,
            data: markLineData,
          },
        },
      ],
    };
  }, [spectrum, activeZ]);

  const subtitleText = nearestMatchMeta
    ? `Nearest AstroCLIP catalog match (cos = ${fmtFixed(nearestMatchMeta.cosineSimilarity, 3)})`
    : `Observed spectrum (3800-9200 A) · z = ${fmtFixed(activeZ, 4)}`;

  return (
    <PanelCard
      title="Spectrum and attention"
      subtitle={subtitleText}
      loading={loading && !spectrum}
      loadingLabel="Loading spectrum..."
      error={error}
      onRetry={onRetry}
      padded={false}
      className="min-h-[240px] flex-1"
      actions={
        <div className="obs-seg" role="group" aria-label="Emission line marker redshift">
          <button
            type="button"
            disabled={zTrue === null}
            aria-pressed={effectiveMode === "z_true"}
            onClick={() => setMarkerMode("z_true")}
            className="obs-seg__btn !px-2 !text-[12px]"
          >
            z_true
          </button>
          <button
            type="button"
            disabled={zPred === null}
            aria-pressed={effectiveMode === "z_pred"}
            onClick={() => setMarkerMode("z_pred")}
            className="obs-seg__btn !px-2 !text-[12px]"
          >
            z_pred
          </button>
        </div>
      }
    >
      <div className="flex h-full min-h-[200px] flex-col">
        {spectrum && spectrum.wavelength_angstrom.length > 0 ? (
          <div className="min-h-[190px] flex-1 px-1 pb-1">
            <EChartBox
              option={option}
              className="h-full min-h-[190px]"
              ariaLabel={`Observed galaxy spectrum from 3800 to 9200 Angstroms with shifted emission lines at z=${fmtFixed(activeZ, 4)}`}
            />
          </div>
        ) : (
          <div className="flex h-full min-h-[190px] items-center justify-center px-4 text-[13px] text-[var(--p-muted)]">
            Select a galaxy to inspect its spectrum and attention ribbon.
          </div>
        )}
      </div>
    </PanelCard>
  );
}
