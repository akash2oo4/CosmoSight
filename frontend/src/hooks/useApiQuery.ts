"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type DependencyList,
} from "react";
import { ApiClientError } from "@/lib/api";

export interface UseApiQueryOptions<T> {
  enabled?: boolean;
  initialData?: T | null;
}

export interface UseApiQueryResult<T> {
  data: T | null;
  loading: boolean;
  error: ApiClientError | Error | null;
  reload: () => void;
}

/**
 * Generic abort-safe async query hook that prevents stale responses from
 * overwriting newer state when dependencies change or components unmount.
 */
export function useApiQuery<T>(
  fetcher: (signal: AbortSignal) => Promise<T>,
  deps: DependencyList = [],
  options?: UseApiQueryOptions<T>,
): UseApiQueryResult<T> {
  const enabled = options?.enabled ?? true;
  const [data, setData] = useState<T | null>(options?.initialData ?? null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<ApiClientError | Error | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const requestIdRef = useRef(0);

  const reload = useCallback(() => {
    setReloadTick((t) => t + 1);
  }, []);

  useEffect(() => {
    if (!enabled) {
      setLoading(false);
      return;
    }

    const controller = new AbortController();
    const requestId = ++requestIdRef.current;

    setLoading(true);
    setError(null);

    fetcherRef
      .current(controller.signal)
      .then((result) => {
        if (controller.signal.aborted || requestId !== requestIdRef.current) {
          return;
        }
        setData(result);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted || requestId !== requestIdRef.current) {
          return;
        }
        if (err instanceof ApiClientError && err.code === "ABORTED") {
          return;
        }
        const normalized =
          err instanceof Error
            ? err
            : new Error("Unexpected query error.");
        setError(normalized);
        setLoading(false);
      });

    return () => {
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, reloadTick, ...deps]);

  return { data, loading, error, reload };
}
