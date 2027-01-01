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
import type { GenerativeAnomalyMetrics, SSLLabelEfficiency } from "@/lib/types";
import { fmtFixed, fmtPct, fmtSigned } from "@/lib/astroPhysics";

export interface SSLEfficiencyChartProps {
  ssl: SSLLabelEfficiency;
  generative: GenerativeAnomalyMetrics;
}

export function SSLEfficiencyChart({
  ssl,
  generative,
}: SSLEfficiencyChartProps) {
  const sslOption = useMemo<EChartsOption>(() => {
    const categories = ssl.fractions_pct.map((pct) => `${pct}%`);
    return {
      ...getObservatoryBaseOption(),
      grid: { left: 54, right: 20, top: 40, bottom: 44, containLabel: false },
      legend: {
        top: 6,
        right: 12,
        itemWidth: 16,
        itemHeight: 2,
        textStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
      },
      tooltip: buildTooltipOptions({
        trigger: "axis",
      }),
      xAxis: {
        ...buildBaseAxisOptions("Labeled training fraction"),
        type: "category",
        data: categories,
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
      },
      yAxis: {
        ...buildBaseAxisOptions("Macro-F1"),
        type: "value",
        min: 0,
        max: 1,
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
          name: "MAE fine-tuned",
          type: "line",
          symbol: "circle",
          symbolSize: 7,
          lineStyle: { color: OBS_CHART_COLORS.accent, width: 2.2 },
          itemStyle: { color: OBS_CHART_COLORS.accent },
          data: ssl.mae_finetune_macro_f1.map((v) => Number(v.toFixed(4))),
        },
        {
          name: "MAE linear probe",
          type: "line",
          symbol: "circle",
          symbolSize: 6,
          lineStyle: { color: OBS_CHART_COLORS.gold, width: 1.8 },
          itemStyle: { color: OBS_CHART_COLORS.gold },
          data: ssl.mae_linear_macro_f1.map((v) => Number(v.toFixed(4))),
        },
        {
          name: "Scratch ViT",
          type: "line",
          symbol: "circle",
          symbolSize: 6,
          lineStyle: {
            color: OBS_CHART_COLORS.muted,
            width: 1.8,
            type: "dashed",
          },
          itemStyle: { color: OBS_CHART_COLORS.muted },
          data: ssl.scratch_vit_macro_f1.map((v) => Number(v.toFixed(4))),
        },
      ],
    };
  }, [ssl]);

  const anomalyOption = useMemo<EChartsOption>(() => {
    const maxAef = Math.max(
      generative.anomaly_3sig_aef_1pct,
      generative.anomaly_3sig_aef_5pct,
      generative.anomaly_2sig_live_aef_1pct,
      generative.anomaly_2sig_live_aef_5pct,
      1,
    );
    const yCap = Math.ceil((maxAef * 1.2) * 2) / 2;

    return {
      ...getObservatoryBaseOption(),
      grid: { left: 48, right: 16, top: 38, bottom: 38, containLabel: false },
      legend: {
        top: 6,
        right: 10,
        itemWidth: 12,
        itemHeight: 8,
        textStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
      },
      tooltip: buildTooltipOptions({
        trigger: "axis",
        axisPointer: { type: "shadow" },
        valueFormatter: (value) =>
          typeof value === "number" ? `${value.toFixed(2)}x` : String(value ?? ""),
      }),
      xAxis: {
        type: "category",
        data: ["Top 1% (AEF@1%)", "Top 5% (AEF@5%)"],
        ...buildBaseAxisOptions(),
      },
      yAxis: {
        ...buildBaseAxisOptions("Enrichment"),
        type: "value",
        min: 0,
        max: yCap,
        nameLocation: "middle",
        nameGap: 34,
        nameTextStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
        axisLabel: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_MONO,
          fontSize: 11,
          formatter: (v: number) => `${v.toFixed(1)}x`,
        },
      },
      series: [
        {
          name: "3-signal offline",
          type: "bar",
          barMaxWidth: 36,
          itemStyle: { color: OBS_CHART_COLORS.cyan, borderRadius: [2, 2, 0, 0] },
          data: [
            Number(generative.anomaly_3sig_aef_1pct.toFixed(3)),
            Number(generative.anomaly_3sig_aef_5pct.toFixed(3)),
          ],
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
              formatter: "Random 1.0x",
              color: OBS_CHART_COLORS.gold,
              fontFamily: OBS_CHART_FONT_MONO,
              fontSize: 10,
            },
            data: [{ yAxis: 1 }],
          },
        },
        {
          name: "2-signal live ONNX",
          type: "bar",
          barMaxWidth: 36,
          itemStyle: { color: OBS_CHART_COLORS.accent, borderRadius: [2, 2, 0, 0] },
          data: [
            Number(generative.anomaly_2sig_live_aef_1pct.toFixed(3)),
            Number(generative.anomaly_2sig_live_aef_5pct.toFixed(3)),
          ],
        },
      ],
    };
  }, [generative]);

  const lowestGain =
    ssl.mae_finetune_macro_f1.length > 0 && ssl.scratch_vit_macro_f1.length > 0
      ? ssl.mae_finetune_macro_f1[0] - ssl.scratch_vit_macro_f1[0]
      : null;
  const highestGain =
    ssl.mae_finetune_macro_f1.length > 0 && ssl.scratch_vit_macro_f1.length > 0
      ? ssl.mae_finetune_macro_f1[ssl.mae_finetune_macro_f1.length - 1] -
        ssl.scratch_vit_macro_f1[ssl.scratch_vit_macro_f1.length - 1]
      : null;

  return (
    <>
      <PanelCard
        title="Self-supervised label efficiency"
        subtitle="MAE pretraining versus supervised ViT-Small across label budgets"
        titleSize="md"
        padded={false}
        className="col-span-12 lg:col-span-6"
        bodyClassName="flex flex-col"
      >
        <div className="min-h-[260px] flex-1 px-2 pt-2">
          <EChartBox
            option={sslOption}
            height={268}
            ariaLabel="MAE self-supervised label efficiency Macro-F1 chart"
          />
        </div>
        <div className="grid grid-cols-3 divide-x divide-[var(--obs-border)] border-t border-[var(--obs-border)] bg-[var(--obs-void)]">
          <div className="px-3 py-2.5">
            <p className="text-[11px] text-[var(--p-muted)]">MAE kNN-20 acc</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(ssl.mae_knn20_acc, 4)}
            </p>
          </div>
          <div className="px-3 py-2.5">
            <p className="text-[11px] text-[var(--p-muted)]">
              Gain at {ssl.fractions_pct[0] ?? 1}% labels
            </p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[#34D399]">
              {lowestGain !== null ? fmtSigned(lowestGain, 4) : "n/a"}
            </p>
          </div>
          <div className="px-3 py-2.5">
            <p className="text-[11px] text-[var(--p-muted)]">
              Gain at {ssl.fractions_pct[ssl.fractions_pct.length - 1] ?? 100}% labels
            </p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[#34D399]">
              {highestGain !== null ? fmtSigned(highestGain, 4) : "n/a"}
            </p>
          </div>
        </div>
      </PanelCard>

      <PanelCard
        title="Generative denoiser and anomaly enrichment"
        subtitle="Conditional denoising reconstruction and unsupervised enrichment factor"
        titleSize="md"
        padded={false}
        className="col-span-12 lg:col-span-6"
        bodyClassName="flex flex-col"
      >
        <div className="grid grid-cols-2 divide-x divide-y divide-[var(--obs-border)] border-b border-[var(--obs-border)] bg-[var(--obs-void)] sm:grid-cols-4 sm:divide-y-0">
          <div className="px-3 py-2.5">
            <p className="text-[11px] text-[var(--p-muted)]">Denoiser PSNR</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(generative.denoiser_psnr_db, 2)} dB
            </p>
          </div>
          <div className="px-3 py-2.5">
            <p className="text-[11px] text-[var(--p-muted)]">Denoiser SSIM</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(generative.denoiser_ssim, 3)}
            </p>
          </div>
          <div className="px-3 py-2.5">
            <p className="text-[11px] text-[var(--p-muted)]">Flux error</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--sci-cyan)]">
              {fmtPct(generative.denoiser_flux_err_pct, 2, false)}
            </p>
          </div>
          <div className="px-3 py-2.5">
            <p className="text-[11px] text-[var(--p-muted)]">3-signal AUROC</p>
            <p className="telemetry mt-0.5 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(generative.anomaly_3sig_auroc, 3)}
            </p>
          </div>
        </div>

        <div className="min-h-[210px] flex-1 px-2 pt-2">
          <EChartBox
            option={anomalyOption}
            height={216}
            ariaLabel="Anomaly enrichment factor comparing 3-signal offline and 2-signal live ONNX"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--obs-border)] bg-[var(--obs-void)] px-3 py-2 text-[12px] text-[var(--p-muted)]">
          <span>
            3-signal:{" "}
            <span className="telemetry text-[var(--p-ink)]">
              {fmtFixed(generative.anomaly_3sig_aef_1pct, 2)}x
            </span>{" "}
            @1% /{" "}
            <span className="telemetry text-[var(--p-ink)]">
              {fmtFixed(generative.anomaly_3sig_aef_5pct, 2)}x
            </span>{" "}
            @5%
          </span>
          <span>
            2-signal live:{" "}
            <span className="telemetry text-[var(--p-ink)]">
              {fmtFixed(generative.anomaly_2sig_live_aef_1pct, 2)}x
            </span>{" "}
            @1% /{" "}
            <span className="telemetry text-[var(--p-ink)]">
              {fmtFixed(generative.anomaly_2sig_live_aef_5pct, 2)}x
            </span>{" "}
            @5%
          </span>
        </div>
      </PanelCard>
    </>
  );
}
