"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { getHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

export type ObservatoryHealthStatus =
  | "checking"
  | "ok"
  | "waking"
  | "offline";

export interface UseHealthStatusResult {
  status: ObservatoryHealthStatus;
  health: HealthResponse | null;
  retrying: boolean;
  elapsedSeconds: number;
  error: string | null;
  retryNow: () => void;
}

const INITIAL_BACKOFF_MS = 1000;
const BACKOFF_MULTIPLIER = 1.5;
const MAX_BACKOFF_MS = 5000;
const MAX_WAKE_MS = 75_000;

export function useHealthStatus(): UseHealthStatusResult {
  const [status, setStatus] = useState<ObservatoryHealthStatus>("checking");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const startedAtRef = useRef<number>(Date.now());
  const attemptRef = useRef(0);
  const retryTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const clearScheduled = useCallback(() => {
    if (retryTimerRef.current !== null) {
      clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
  }, []);

  const runCheck = useCallback(
    async (isManual: boolean) => {
      clearScheduled();
      if (!mountedRef.current) return;

      if (isManual) {
        startedAtRef.current = Date.now();
        attemptRef.current = 0;
        setElapsedSeconds(0);
        setStatus("checking");
        setError(null);
      }

      const controller = new AbortController();
      abortRef.current = controller;
      setRetrying(attemptRef.current > 0 || isManual);

      try {
        const res = await getHealth({ signal: controller.signal });
        if (!mountedRef.current) return;

        setHealth(res);
        setRetrying(false);

        if (res.status === "ok") {
          setStatus("ok");
          setError(null);
          return;
        }

        // Degraded status triggers the same HF Spaces wake backoff window.
        throw new Error("Backend reported degraded status while loading models.");
      } catch (err) {
        if (!mountedRef.current) return;
        if (controller.signal.aborted) return;

        const message =
          err instanceof Error
            ? err.message
            : "Observatory API did not respond.";
        const elapsedMs = Date.now() - startedAtRef.current;
        setElapsedSeconds(Math.floor(elapsedMs / 1000));
        setError(message);

        if (elapsedMs >= MAX_WAKE_MS) {
          setStatus("offline");
          setRetrying(false);
          return;
        }

        setStatus("waking");
        const delay = Math.min(
          MAX_BACKOFF_MS,
          Math.round(
            INITIAL_BACKOFF_MS * Math.pow(BACKOFF_MULTIPLIER, attemptRef.current),
          ),
        );
        attemptRef.current += 1;
        setRetrying(true);

        retryTimerRef.current = setTimeout(() => {
          void runCheck(false);
        }, delay);
      }
    },
    [clearScheduled],
  );

  useEffect(() => {
    mountedRef.current = true;
    startedAtRef.current = Date.now();
    void runCheck(false);

    return () => {
      mountedRef.current = false;
      clearScheduled();
    };
  }, [runCheck, clearScheduled]);

  useEffect(() => {
    if (status !== "waking") return;
    const ticker = setInterval(() => {
      if (!mountedRef.current) return;
      setElapsedSeconds(
        Math.max(0, Math.floor((Date.now() - startedAtRef.current) / 1000)),
      );
    }, 1000);
    return () => clearInterval(ticker);
  }, [status]);

  const retryNow = useCallback(() => {
    void runCheck(true);
  }, [runCheck]);

  return {
    status,
    health,
    retrying,
    elapsedSeconds,
    error,
    retryNow,
  };
}
