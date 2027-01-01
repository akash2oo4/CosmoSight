import * as echarts from "echarts/core";
import {
  BarChart,
  CustomChart,
  LineChart,
  ScatterChart,
  type BarSeriesOption,
  type CustomSeriesOption,
  type LineSeriesOption,
  type ScatterSeriesOption,
} from "echarts/charts";
import {
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TooltipComponent,
  type DataZoomComponentOption,
  type GridComponentOption,
  type LegendComponentOption,
  type MarkAreaComponentOption,
  type MarkLineComponentOption,
  type TooltipComponentOption,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { ComposeOption } from "echarts/core";

echarts.use([
  LineChart,
  BarChart,
  ScatterChart,
  CustomChart,
  GridComponent,
  TooltipComponent,
  MarkLineComponent,
  MarkAreaComponent,
  DataZoomComponent,
  LegendComponent,
  CanvasRenderer,
]);

export type EChartsOption = ComposeOption<
  | LineSeriesOption
  | BarSeriesOption
  | ScatterSeriesOption
  | CustomSeriesOption
  | GridComponentOption
  | TooltipComponentOption
  | MarkLineComponentOption
  | MarkAreaComponentOption
  | DataZoomComponentOption
  | LegendComponentOption
>;

export type EChartsInstance = ReturnType<typeof echarts.init>;

/** Shared dark non-violet palette matching src/styles/tokens.css. */
export const OBS_CHART_COLORS = {
  bg: "#0B0F1A",
  elevated: "#131824",
  ink: "#e9edf3",
  muted: "#8891a1",
  border: "rgba(148, 163, 184, 0.14)",
  borderStrong: "rgba(148, 163, 184, 0.28)",
  gridLine: "rgba(148, 163, 184, 0.10)",
  accent: "#5ab9fc",
  cyan: "#22D3EE",
  gold: "#FBBF24",
  coral: "#FB7185",
  emerald: "#34D399",
  blue: "#3B82F6",
} as const;

export const OBS_CHART_FONT_SANS = '"Epilogue", system-ui, sans-serif';
export const OBS_CHART_FONT_MONO =
  '"JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';

export function buildGridOptions(
  overrides?: GridComponentOption,
): GridComponentOption {
  return {
    left: 52,
    right: 18,
    top: 24,
    bottom: 34,
    containLabel: false,
    ...overrides,
  };
}

export function buildTooltipOptions(
  overrides?: TooltipComponentOption,
): TooltipComponentOption {
  return {
    trigger: "axis",
    backgroundColor: "#131824",
    borderColor: "rgba(148, 163, 184, 0.28)",
    borderWidth: 1,
    padding: [8, 10],
    textStyle: {
      color: "#e9edf3",
      fontFamily: OBS_CHART_FONT_MONO,
      fontSize: 12,
    },
    axisPointer: {
      lineStyle: {
        color: "rgba(90, 185, 252, 0.5)",
        width: 1,
        type: "dashed",
      },
    },
    ...overrides,
  };
}

export function buildBaseAxisOptions(name?: string) {
  return {
    name,
    nameTextStyle: {
      color: OBS_CHART_COLORS.muted,
      fontFamily: OBS_CHART_FONT_SANS,
      fontSize: 12,
      padding: [0, 0, 2, 0],
    },
    axisLine: {
      lineStyle: { color: OBS_CHART_COLORS.borderStrong },
    },
    axisTick: {
      lineStyle: { color: OBS_CHART_COLORS.borderStrong },
    },
    axisLabel: {
      color: OBS_CHART_COLORS.muted,
      fontFamily: OBS_CHART_FONT_MONO,
      fontSize: 11,
    },
    splitLine: {
      lineStyle: { color: OBS_CHART_COLORS.gridLine },
    },
  };
}

export function getObservatoryBaseOption(): EChartsOption {
  return {
    backgroundColor: "transparent",
    animationDuration: 220,
    animationEasing: "cubicOut",
    color: [
      OBS_CHART_COLORS.accent,
      OBS_CHART_COLORS.cyan,
      OBS_CHART_COLORS.gold,
      OBS_CHART_COLORS.coral,
      OBS_CHART_COLORS.emerald,
      OBS_CHART_COLORS.blue,
    ],
    textStyle: {
      color: OBS_CHART_COLORS.ink,
      fontFamily: OBS_CHART_FONT_SANS,
    },
    grid: buildGridOptions(),
    tooltip: buildTooltipOptions(),
  };
}

export { echarts };
