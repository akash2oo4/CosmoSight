"use client";

import {
  useCallback,
  useEffect,
  useState,
  type RefCallback,
  type RefObject,
} from "react";

export interface CanvasResizeState {
  width: number;
  height: number;
  dpr: number;
}

export interface UseCanvasResizeResult<T extends HTMLElement>
  extends CanvasResizeState {
  ref: RefCallback<T>;
}

const getClampedDpr = (): number => {
  if (typeof window === "undefined") return 1;
  return Math.min(window.devicePixelRatio || 1, 2);
};

/**
 * ResizeObserver hook returning { ref, width, height, dpr } with DPR capped at 2.
 * Uses a callback ref so conditionally mounted nodes (e.g. inside loading gates)
 * always attach ResizeObserver as soon as they mount.
 */
export function useCanvasResize<T extends HTMLElement = HTMLDivElement>(
  externalRef?: RefObject<T | null>,
): UseCanvasResizeResult<T> {
  const [element, setElement] = useState<T | null>(null);

  const ref = useCallback<RefCallback<T>>((node) => {
    setElement((prev) => (prev === node ? prev : node));
  }, []);

  const [size, setSize] = useState<CanvasResizeState>({
    width: 0,
    height: 0,
    dpr: 1,
  });

  useEffect(() => {
    const el = element ?? externalRef?.current ?? null;
    if (!el) return;

    const update = (nextWidth: number, nextHeight: number) => {
      const width = Math.max(0, Math.round(nextWidth));
      const height = Math.max(0, Math.round(nextHeight));
      const dpr = getClampedDpr();
      setSize((prev) => {
        if (
          prev.width === width &&
          prev.height === height &&
          prev.dpr === dpr
        ) {
          return prev;
        }
        return { width, height, dpr };
      });
    };

    const rect = el.getBoundingClientRect();
    update(rect.width, rect.height);

    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      update(entry.contentRect.width, entry.contentRect.height);
    });
    observer.observe(el);

    const onWindowResize = () => {
      const nextRect = el.getBoundingClientRect();
      update(nextRect.width, nextRect.height);
    };
    window.addEventListener("resize", onWindowResize);

    return () => {
      observer.disconnect();
      window.removeEventListener("resize", onWindowResize);
    };
  }, [element, externalRef]);

  return {
    ref,
    width: size.width,
    height: size.height,
    dpr: size.dpr,
  };
}
