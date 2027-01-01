"use client";

import { useEffect, useRef, useState, type CSSProperties } from "react";
import {
  echarts,
  type EChartsInstance,
  type EChartsOption,
} from "@/lib/echartsSetup";

export interface EChartBoxProps {
  option: EChartsOption;
  className?: string;
  style?: CSSProperties;
  height?: number | string;
  loading?: boolean;
  ariaLabel?: string;
  onChartReady?: (chart: EChartsInstance) => void;
  onEvents?: Record<string, (params: unknown) => void>;
}

/**
 * ResizeObserver-driven echarts/core React wrapper with strict dispose() on unmount,
 * notMerge option updates, and prefers-reduced-motion compliance.
 */
export function EChartBox({
  option,
  className = "",
  style,
  height,
  loading = false,
  ariaLabel,
  onChartReady,
  onEvents,
}: EChartBoxProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<EChartsInstance | null>(null);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => setReducedMotion(mq.matches);
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const instance = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = instance;
    onChartReady?.(instance);

    let rafId = 0;
    const observer = new ResizeObserver(() => {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        instance.resize();
      });
    });
    observer.observe(el);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      observer.disconnect();
      instance.dispose();
      chartRef.current = null;
    };
    // onChartReady is intentionally excluded so instance lifecycle stays tied to mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const instance = chartRef.current;
    if (!instance) return;

    const nextOption: EChartsOption = reducedMotion
      ? { ...option, animation: false }
      : option;

    instance.setOption(nextOption, { notMerge: true });
  }, [option, reducedMotion]);

  useEffect(() => {
    const instance = chartRef.current;
    if (!instance) return;

    if (loading) {
      instance.showLoading("default", {
        text: "Loading...",
        color: "#5ab9fc",
        textColor: "#8891a1",
        maskColor: "rgba(11, 15, 26, 0.72)",
      });
    } else {
      instance.hideLoading();
    }
  }, [loading]);

  useEffect(() => {
    const instance = chartRef.current;
    if (!instance || !onEvents) return;

    const entries = Object.entries(onEvents);
    for (const [eventName, handler] of entries) {
      instance.on(eventName, handler);
    }

    return () => {
      for (const [eventName, handler] of entries) {
        instance.off(eventName, handler);
      }
    };
  }, [onEvents]);

  const mergedStyle: CSSProperties =
    height !== undefined ? { height, width: "100%", ...style } : { width: "100%", ...style };

  return (
    <div
      ref={containerRef}
      role={ariaLabel ? "img" : undefined}
      aria-label={ariaLabel}
      className={`min-h-0 min-w-0 ${className}`}
      style={mergedStyle}
    />
  );
}
