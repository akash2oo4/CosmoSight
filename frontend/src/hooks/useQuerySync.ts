"use client";

import { useCallback } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";

export type QueryParamValue = string | number | boolean | null | undefined;

export interface UpdateQueryOptions {
  replace?: boolean;
  scroll?: boolean;
}

/**
 * Thin URL search-param read/update helper built on Next App Router navigation hooks.
 */
export function useQuerySync() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();

  const getParam = useCallback(
    (key: string, fallback = ""): string => {
      return searchParams.get(key) ?? fallback;
    },
    [searchParams],
  );

  const getNumberParam = useCallback(
    (key: string): number | null => {
      const raw = searchParams.get(key);
      if (raw === null || raw.trim() === "") return null;
      const n = Number(raw);
      return Number.isFinite(n) ? n : null;
    },
    [searchParams],
  );

  const setParams = useCallback(
    (
      updates: Record<string, QueryParamValue>,
      options?: UpdateQueryOptions,
    ) => {
      const next = new URLSearchParams(searchParams.toString());
      for (const [key, value] of Object.entries(updates)) {
        if (value === null || value === undefined || value === "") {
          next.delete(key);
        } else {
          next.set(key, String(value));
        }
      }
      const qs = next.toString();
      const target = qs ? `${pathname}?${qs}` : pathname;
      const scroll = options?.scroll ?? false;
      if (options?.replace === false) {
        router.push(target, { scroll });
      } else {
        router.replace(target, { scroll });
      }
    },
    [pathname, router, searchParams],
  );

  const setParam = useCallback(
    (key: string, value: QueryParamValue, options?: UpdateQueryOptions) => {
      setParams({ [key]: value }, options);
    },
    [setParams],
  );

  return {
    searchParams,
    getParam,
    getNumberParam,
    setParam,
    setParams,
  };
}
