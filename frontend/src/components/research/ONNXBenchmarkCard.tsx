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
import type { ONNXQuantizationEntry } from "@/lib/types";
import { fmtFixed, fmtMs, fmtSigned } from "@/lib/astroPhysics";

function fmtTinyDiff(value: number): string {
  if (!Number.isFinite(value)) return "n/a";
  if (value === 0) return "0";
  if (Math.abs(value) < 0.001) return value.toExponential(2);
  return value.toFixed(5);
}

export interface ONNXBenchmarkCardProps {
  entries: ONNXQuantizationEntry[];
}

export function ONNXBenchmarkCard({ entries }: ONNXBenchmarkCardProps) {
  const fp32FasterCount = useMemo(
    () => entries.filter((row) => row.onnx_fp32_ms < row.onnx_int8_ms).length,
    [entries],
  );

  const option = useMemo<EChartsOption>(() => {
    const ordered = [...entries].reverse();
    const labels = ordered.map((e) => e.model_key);

    return {
      ...getObservatoryBaseOption(),
      grid: { left: 162, right: 24, top: 36, bottom: 38, containLabel: false },
      legend: {
        top: 6,
        right: 12,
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
        valueFormatter: (val) =>
          typeof val === "number" ? `${val.toFixed(2)} ms` : String(val ?? ""),
      }),
      xAxis: {
        ...buildBaseAxisOptions("Single-sample CPU latency (ms)"),
        type: "value",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: {
          color: OBS_CHART_COLORS.muted,
          fontFamily: OBS_CHART_FONT_SANS,
          fontSize: 12,
        },
      },
      yAxis: {
        type: "category",
        data: labels,
        ...buildBaseAxisOptions(),
        axisLabel: {
          color: OBS_CHART_COLORS.ink,
          fontFamily: OBS_CHART_FONT_MONO,
          fontSize: 11,
        },
      },
      series: [
        {
          name: "PyTorch FP32",
          type: "bar",
          barMaxWidth: 12,
          itemStyle: { color: "#475569", borderRadius: [0, 2, 2, 0] },
          data: ordered.map((e) => e.pytorch_fp32_ms),
        },
        {
          name: "ONNX FP32",
          type: "bar",
          barMaxWidth: 12,
          itemStyle: { color: OBS_CHART_COLORS.accent, borderRadius: [0, 2, 2, 0] },
          data: ordered.map((e) => e.onnx_fp32_ms),
        },
        {
          name: "ONNX INT8",
          type: "bar",
          barMaxWidth: 12,
          itemStyle: { color: OBS_CHART_COLORS.cyan, borderRadius: [0, 2, 2, 0] },
          data: ordered.map((e) => e.onnx_int8_ms),
        },
      ],
    };
  }, [entries]);

  const chartHeight = Math.max(250, entries.length * 42 + 64);

  return (
    <PanelCard
      title="ONNX serving latency and quantization"
      subtitle="CPU runtime comparison across PyTorch FP32, ONNX FP32, and dynamic ONNX INT8"
      titleSize="md"
      padded={false}
      className="col-span-12"
    >
      <div className="border-b border-[var(--obs-border)] bg-[var(--obs-void)] px-3.5 py-2 text-[12px] leading-5 text-[var(--p-muted)]">
        Quantization note: models stay in FP32 when zero-drop FP32 executes faster than dynamic INT8 on CPU or when dynamic quantization leaves convolutional weights unquantized ({fp32FasterCount} of {entries.length} measured models are strictly faster in ONNX FP32).
      </div>

      <div className="px-2 pt-2">
        <EChartBox
          option={option}
          height={chartHeight}
          ariaLabel="Grouped horizontal latency comparison across PyTorch FP32, ONNX FP32, and ONNX INT8"
        />
      </div>

      <div className="w-full overflow-x-auto border-t border-[var(--obs-border)]">
        <table className="w-full border-collapse text-[13px]">
          <thead>
            <tr className="border-b border-[var(--obs-border)] bg-[var(--obs-surface)] text-[12px] text-[var(--p-muted)]">
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-left font-medium">
                Model key
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                PyTorch FP32
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                ONNX FP32
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                ONNX INT8
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                Faster ONNX
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                FP32 size
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                INT8 size
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-left font-medium">
                Metric
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                Delta (%)
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                FP32 max diff
              </th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">
                CAM max diff
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--obs-border)]">
            {entries.map((row) => {
              const fp32Wins = row.onnx_fp32_ms < row.onnx_int8_ms;
              return (
                <tr
                  key={row.model_key}
                  className="transition-[background-color] duration-[140ms] ease-[var(--ease-out)] hover:bg-[var(--obs-elevated)]"
                >
                  <td className="telemetry whitespace-nowrap px-3 py-2 font-medium text-[var(--p-ink)]">
                    {row.model_key}
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                    {fmtMs(row.pytorch_fp32_ms, 2)}
                  </td>
                  <td
                    className={`telemetry whitespace-nowrap px-3 py-2 text-right ${
                      fp32Wins ? "font-medium text-[var(--p-accent)]" : "text-[var(--p-ink)]"
                    }`}
                  >
                    {fmtMs(row.onnx_fp32_ms, 2)}
                  </td>
                  <td
                    className={`telemetry whitespace-nowrap px-3 py-2 text-right ${
                      !fp32Wins ? "font-medium text-[var(--sci-cyan)]" : "text-[var(--p-ink)]"
                    }`}
                  >
                    {fmtMs(row.onnx_int8_ms, 2)}
                  </td>
                  <td
                    className="whitespace-nowrap px-3 py-2 text-right text-[12px]"
                    style={{ color: fp32Wins ? "#5ab9fc" : "#22D3EE" }}
                  >
                    {fp32Wins ? "FP32" : "INT8"}
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                    {fmtFixed(row.fp32_size_mb, 2)} MB
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                    {fmtFixed(row.int8_size_mb, 2)} MB
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 text-[var(--p-muted)]">
                    {row.metric_name}
                  </td>
                  <td
                    className="telemetry whitespace-nowrap px-3 py-2 text-right"
                    style={{
                      color:
                        row.metric_delta_pct < 0
                          ? "#FBBF24"
                          : row.metric_delta_pct > 0
                            ? "#34D399"
                            : "var(--p-ink)",
                    }}
                  >
                    {fmtSigned(row.metric_delta_pct, 3)}%
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                    {fmtTinyDiff(row.max_fp32_abs_diff)}
                  </td>
                  <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                    {fmtTinyDiff(row.cam_max_abs_diff)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </PanelCard>
  );
}
