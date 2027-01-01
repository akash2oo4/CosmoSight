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
import type { AstroCLIPMetrics, UncertaintyMDNMetrics } from "@/lib/types";
import { fmtFixed, fmtPct } from "@/lib/astroPhysics";

export interface CalibrationAndRedshiftChartsProps {
  mdn: UncertaintyMDNMetrics;
  astroclip: AstroCLIPMetrics;
}

export function CalibrationAndRedshiftCharts({
  mdn,
  astroclip,
}: CalibrationAndRedshiftChartsProps) {
  const pitOption = useMemo<EChartsOption>(() => {
    const edges = mdn.pit_bin_edges;
    const densities = mdn.pit_bin_densities;
    const binCount = Math.min(densities.length, Math.max(0, edges.length - 1));
    const labels: string[] = [];
    const values: number[] = [];

    let maxD = 1;
    for (let i = 0; i < binCount; i++) {
      const mid = (edges[i] + edges[i + 1]) / 2;
      labels.push(mid.toFixed(2));
      const d = densities[i];
      values.push(Number(d.toFixed(4)));
      if (Number.isFinite(d) && d > maxD) maxD = d;
    }

    const yMax = Math.ceil(maxD * 1.15 * 4) / 4;

    return {
      ...getObservatoryBaseOption(),
      grid: { left: 48, right: 16, top: 28, bottom: 42, containLabel: false },
      tooltip: buildTooltipOptions({
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params: unknown) => {
          const entry = Array.isArray(params) ? params[0] : params;
          if (!entry || typeof entry !== "object") return "";
          const { name, value } = entry as { name?: string; value?: number };
          return `<div style="font-family:${OBS_CHART_FONT_MONO};font-size:12px">PIT bin midpoint: ${String(name ?? "")}<br/>Density: <span style="color:${OBS_CHART_COLORS.accent}">${typeof value === "number" ? value.toFixed(3) : String(value ?? "")}</span></div>`;
        },
      }),
      xAxis: {
        ...buildBaseAxisOptions("PIT bin midpoint"),
        type: "category",
        data: labels,
        nameLocation: "middle",
        nameGap: 26,
        axisLabel: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_MONO,
          fontSize: 10,
          interval: 3,
        },
        nameTextStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
      },
      yAxis: {
        ...buildBaseAxisOptions("Density"),
        type: "value",
        min: 0,
        max: yMax,
        nameLocation: "middle",
        nameGap: 34,
        nameTextStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
      },
      series: [
        {
          name: "PIT density",
          type: "bar",
          barCategoryGap: "14%",
          itemStyle: {
            color: OBS_CHART_COLORS.accent,
            borderRadius: [1, 1, 0, 0],
          },
          data: values,
          markLine: {
            silent: true,
            symbol: ["none", "none"],
            lineStyle: {
              color: OBS_CHART_COLORS.gold,
              type: "dashed",
              width: 1.5,
            },
            label: {
              show: true,
              position: "insideEndTop",
              formatter: "Ideal uniform y = 1.0",
              color: OBS_CHART_COLORS.gold,
              fontFamily: OBS_CHART_FONT_MONO,
              fontSize: 10,
            },
            data: [{ yAxis: 1 }],
          },
        },
      ],
    };
  }, [mdn]);

  const scatterOption = useMemo<EChartsOption>(() => {
    const pts = astroclip.redshift_scatter_sample.filter(
      (p) => Number.isFinite(p.z_true) && Number.isFinite(p.z_pred),
    );
    let maxZ = 0;
    for (const p of pts) {
      if (p.z_true > maxZ) maxZ = p.z_true;
      if (p.z_pred > maxZ) maxZ = p.z_pred;
    }
    const domainMax = maxZ > 0 ? Math.ceil(maxZ * 20) / 20 : 0.4;

    const diagLine: [number, number][] = [
      [0, 0],
      [domainMax, domainMax],
    ];
    const upperOutlier: [number, number][] = [
      [0, 0.15],
      [domainMax, domainMax + 0.15 * (1 + domainMax)],
    ];
    const lowerStartX = 0.15 / 0.85;
    const lowerOutlier: [number, number][] = [
      [lowerStartX, 0],
      [domainMax, domainMax - 0.15 * (1 + domainMax)],
    ];

    return {
      ...getObservatoryBaseOption(),
      grid: { left: 52, right: 20, top: 28, bottom: 42, containLabel: false },
      tooltip: buildTooltipOptions({
        trigger: "item",
        formatter: (params: unknown) => {
          if (!params || typeof params !== "object") return "";
          const { data } = params as { data?: [number, number] };
          if (!Array.isArray(data)) return "";
          const [zt, zp] = data;
          const dz = (zp - zt) / (1 + zt);
          return `<div style="font-family:${OBS_CHART_FONT_MONO};font-size:12px;line-height:1.5">z_true: ${zt.toFixed(4)}<br/>z_pred: <span style="color:${OBS_CHART_COLORS.accent}">${zp.toFixed(4)}</span><br/>Δz/(1+z): ${dz >= 0 ? "+" : ""}${dz.toFixed(4)}</div>`;
        },
      }),
      xAxis: {
        ...buildBaseAxisOptions("Spectroscopic z_true"),
        type: "value",
        min: 0,
        max: domainMax,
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
          formatter: (v: number) => v.toFixed(2),
        },
      },
      yAxis: {
        ...buildBaseAxisOptions("Predicted z_pred"),
        type: "value",
        min: 0,
        max: domainMax,
        nameLocation: "middle",
        nameGap: 38,
        nameTextStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
        axisLabel: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_MONO,
          fontSize: 11,
          formatter: (v: number) => v.toFixed(2),
        },
      },
      series: [
        {
          name: "y = x",
          type: "line",
          symbol: "none",
          silent: true,
          z: 2,
          lineStyle: { color: OBS_CHART_COLORS.ink, width: 1.2 },
          data: diagLine,
        },
        {
          name: "Outlier +0.15(1+x)",
          type: "line",
          symbol: "none",
          silent: true,
          z: 2,
          lineStyle: {
            color: OBS_CHART_COLORS.coral,
            width: 1,
            type: "dashed",
          },
          data: upperOutlier,
        },
        {
          name: "Outlier -0.15(1+x)",
          type: "line",
          symbol: "none",
          silent: true,
          z: 2,
          lineStyle: {
            color: OBS_CHART_COLORS.coral,
            width: 1,
            type: "dashed",
          },
          data: lowerOutlier,
        },
        {
          name: "Test galaxies",
          type: "scatter",
          symbolSize: 4,
          z: 3,
          itemStyle: {
            color: "rgba(90, 185, 252, 0.58)",
          },
          data: pts.map((p) => [p.z_true, p.z_pred]),
        },
      ],
    };
  }, [astroclip]);

  return (
    <>
      <PanelCard
        title="Redshift posterior calibration (PIT / SBC)"
        subtitle="20-bin probability integral transform density and epistemic calibration audit"
        titleSize="md"
        padded={false}
        className="col-span-12 lg:col-span-6"
        bodyClassName="flex flex-col"
      >
        <div className="min-h-[250px] px-2 pt-2">
          <EChartBox
            option={pitOption}
            height={252}
            ariaLabel="20-bin PIT calibration density histogram with uniform y=1 reference"
          />
        </div>

        <div className="grid grid-cols-2 divide-x divide-y divide-[var(--obs-border)] border-y border-[var(--obs-border)] bg-[var(--obs-void)] sm:grid-cols-3">
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">90% HDI coverage</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtPct(mdn.coverage_90_pct, 1, false)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">NLL</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(mdn.nll, 3)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">CRPS</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(mdn.crps, 4)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">PIT W1</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(mdn.pit_w1, 4)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">Bimodal fraction</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtPct(mdn.bimodal_fraction_pct, 1, false)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">HDI90 sharpness</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(mdn.hdi90_sharpness, 4)}
            </p>
          </div>
        </div>

        <div className="w-full overflow-x-auto">
          <table className="w-full border-collapse text-[12px]">
            <thead>
              <tr className="border-b border-[var(--obs-border)] bg-[var(--obs-surface)] text-[var(--p-muted)]">
                <th scope="col" className="px-3 py-1.5 text-left font-medium">
                  Model
                </th>
                <th scope="col" className="px-3 py-1.5 text-left font-medium">
                  Method
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">
                  ECE
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">
                  NLL
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">
                  Brier
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--obs-border)]">
              {mdn.epistemic_audit.map((row) => (
                <tr
                  key={`${row.model}-${row.method}`}
                  className="hover:bg-[var(--obs-elevated)]"
                >
                  <td className="whitespace-nowrap px-3 py-1.5 text-[var(--p-ink)]">
                    {row.model}
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-1.5 text-[var(--p-muted)]">
                    {row.method}
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-1.5 text-right text-[var(--p-ink)]">
                    {fmtFixed(row.ece, 4)}
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-1.5 text-right text-[var(--p-ink)]">
                    {fmtFixed(row.nll, 4)}
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-1.5 text-right text-[var(--p-ink)]">
                    {fmtFixed(row.brier, 4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </PanelCard>

      <PanelCard
        title="AstroCLIP redshift and cross-modal retrieval"
        subtitle={`Sample of ${astroclip.redshift_scatter_sample.length} test galaxies with dashed ±0.15(1+x) outlier limits`}
        titleSize="md"
        padded={false}
        className="col-span-12 lg:col-span-6"
        bodyClassName="flex flex-col"
      >
        <div className="min-h-[250px] px-2 pt-2">
          <EChartBox
            option={scatterOption}
            height={252}
            ariaLabel="AstroCLIP spectroscopic z_true versus predicted z_pred scatter plot"
          />
        </div>

        <div className="grid grid-cols-2 divide-x divide-y divide-[var(--obs-border)] border-y border-[var(--obs-border)] bg-[var(--obs-void)] sm:grid-cols-4 sm:divide-y-0">
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">kNN σ_NMAD</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(astroclip.redshift_knn_sigma_nmad, 4)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">MLP σ_NMAD</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-accent)]">
              {fmtFixed(astroclip.redshift_mlp_sigma_nmad, 4)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">Redshift R²</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(astroclip.redshift_r2, 3)}
            </p>
          </div>
          <div className="px-3 py-2">
            <p className="text-[11px] text-[var(--p-muted)]">Outlier rate</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[#34D399]">
              {fmtPct(astroclip.redshift_outlier_rate_pct, 2, false)}
            </p>
          </div>
        </div>

        <div className="w-full overflow-x-auto">
          <table className="w-full border-collapse text-[12px]">
            <thead>
              <tr className="border-b border-[var(--obs-border)] bg-[var(--obs-surface)] text-[var(--p-muted)]">
                <th scope="col" className="px-3 py-1.5 text-left font-medium">
                  Direction
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">
                  Recall@1
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">
                  Recall@5
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">
                  Recall@10
                </th>
                <th scope="col" className="px-3 py-1.5 text-right font-medium">
                  MedR
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--obs-border)]">
              <tr className="hover:bg-[var(--obs-elevated)]">
                <td className="whitespace-nowrap px-3 py-2 text-[var(--p-ink)]">
                  Image to spectrum (I2S)
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                  {fmtPct(astroclip.i2s_recall_at_1, 2, true)}
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                  {fmtPct(astroclip.i2s_recall_at_5, 2, true)}
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                  {fmtPct(astroclip.i2s_recall_at_10, 2, true)}
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                  {fmtFixed(astroclip.i2s_med_rank, 0)}
                </td>
              </tr>
              <tr className="hover:bg-[var(--obs-elevated)]">
                <td className="whitespace-nowrap px-3 py-2 text-[var(--p-ink)]">
                  Spectrum to image (S2I)
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                  {fmtPct(astroclip.s2i_recall_at_1, 2, true)}
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                  {fmtPct(astroclip.s2i_recall_at_5, 2, true)}
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                  {fmtPct(astroclip.s2i_recall_at_10, 2, true)}
                </td>
                <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                  {fmtFixed(astroclip.s2i_med_rank, 0)}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </PanelCard>
    </>
  );
}
