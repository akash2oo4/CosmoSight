import type {
  AnomaliesResponse,
  ErrorEnvelope,
  GalaxyDetailResponse,
  HealthResponse,
  ResearchBenchmarksResponse,
  RetrievalMode,
  RetrievalResponse,
  SkyFieldResponse,
  SkyInferUploadResponse,
  TransitDetailResponse,
  TransitInferUploadResponse,
  TransitsListResponse,
  UniverseUmapResponse,
} from "./types";

const RAW_API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export const API_BASE = RAW_API_BASE.trim().replace(/\/+$/, "");

const GET_TIMEOUT_MS = 15_000;
const POST_TIMEOUT_MS = 30_000;
const MAX_GALAXY_CACHE = 24;

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  force?: boolean;
}

export interface SkyFieldParams {
  morphology?: number | null;
  z_min?: number | null;
  z_max?: number | null;
  min_anomaly?: number | null;
  limit?: number;
}

export interface TransitsListParams {
  label?: string | null;
  mission?: string | null;
  search?: string | null;
  limit?: number;
}

export interface TransitInferUploadOptions {
  periodDays?: number | null;
  t0Days?: number | null;
  durationHours?: number | null;
}

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: Record<string, unknown>;

  constructor(
    message: string,
    status: number,
    code: string,
    detail: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

export function resolveApiUrl(path: string): string {
  if (/^(https?:\/\/|data:|blob:)/i.test(path)) {
    return path;
  }
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

export function resolveImageSrc(val: string | null | undefined): string {
  if (!val) return "";
  if (/^(data:|blob:|https?:\/\/)/i.test(val)) {
    return val;
  }
  return resolveApiUrl(val);
}

// ---------------------------------------------------------------------------
// In-memory LRU and singleton caches
// ---------------------------------------------------------------------------
const galaxyDetailCache = new Map<string, GalaxyDetailResponse>();
let skyFieldSingleton: SkyFieldResponse | null = null;
let universeUmapSingleton: UniverseUmapResponse | null = null;
let transitsSingleton: TransitsListResponse | null = null;
let researchBenchmarksSingleton: ResearchBenchmarksResponse | null = null;

export function clearApiCache(): void {
  galaxyDetailCache.clear();
  skyFieldSingleton = null;
  universeUmapSingleton = null;
  transitsSingleton = null;
  researchBenchmarksSingleton = null;
}

function getCachedGalaxy(key: string): GalaxyDetailResponse | undefined {
  const hit = galaxyDetailCache.get(key);
  if (!hit) return undefined;
  galaxyDetailCache.delete(key);
  galaxyDetailCache.set(key, hit);
  return hit;
}

function setCachedGalaxy(key: string, value: GalaxyDetailResponse): void {
  if (galaxyDetailCache.has(key)) {
    galaxyDetailCache.delete(key);
  } else if (galaxyDetailCache.size >= MAX_GALAXY_CACHE) {
    const oldestKey = galaxyDetailCache.keys().next().value;
    if (oldestKey !== undefined) {
      galaxyDetailCache.delete(oldestKey);
    }
  }
  galaxyDetailCache.set(key, value);
}

function buildQueryString(
  entries: Record<string, string | number | boolean | null | undefined>,
): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(entries)) {
    if (value === undefined || value === null || value === "") continue;
    params.set(key, String(value));
  }
  const qs = params.toString();
  return qs ? `?${qs}` : "";
}

function isErrorEnvelope(payload: unknown): payload is ErrorEnvelope {
  if (typeof payload !== "object" || payload === null || !("error" in payload)) {
    return false;
  }
  const err = (payload as { error?: unknown }).error;
  return (
    typeof err === "object" &&
    err !== null &&
    "code" in err &&
    "message" in err
  );
}

async function requestJson<T>(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  externalSignal?: AbortSignal,
): Promise<T> {
  const controller = new AbortController();
  let timedOut = false;

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => {
    controller.abort();
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timer);
      throw new ApiClientError("Request was aborted.", 0, "ABORTED");
    }
    externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }

  try {
    const res = await fetch(resolveApiUrl(path), {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: "application/json",
        ...(init.headers ?? {}),
      },
    });

    const contentType = res.headers.get("content-type") ?? "";
    const isJson = contentType.includes("application/json");
    let body: unknown = null;
    if (isJson) {
      body = await res.json().catch(() => null);
    } else if (!res.ok) {
      const text = await res.text().catch(() => "");
      body = text || null;
    }

    if (!res.ok) {
      if (isErrorEnvelope(body)) {
        throw new ApiClientError(
          body.error.message,
          res.status,
          body.error.code,
          body.error.detail ?? {},
        );
      }
      const fallbackMsg =
        typeof body === "string" && body.trim()
          ? body.slice(0, 240)
          : `Request failed with status ${res.status}.`;
      throw new ApiClientError(fallbackMsg, res.status, `HTTP_${res.status}`);
    }

    return body as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (timedOut) {
      throw new ApiClientError(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s.`,
        0,
        "TIMEOUT_ERROR",
      );
    }
    if (err instanceof Error && err.name === "AbortError") {
      throw new ApiClientError("Request was aborted.", 0, "ABORTED");
    }
    const message =
      err instanceof Error ? err.message : "Network request failed.";
    throw new ApiClientError(message, 0, "NETWORK_ERROR");
  } finally {
    clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

// ---------------------------------------------------------------------------
// Endpoint 1: GET /health
// ---------------------------------------------------------------------------
export function getHealth(
  options?: RequestOptions & { strict?: boolean },
): Promise<HealthResponse> {
  const qs = buildQueryString({
    strict: options?.strict ? "true" : undefined,
  });
  return requestJson<HealthResponse>(
    `/health${qs}`,
    { method: "GET", cache: "no-store" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );
}

// ---------------------------------------------------------------------------
// Endpoint 2: GET /api/sky/field
// ---------------------------------------------------------------------------
export async function getSkyField(
  params?: SkyFieldParams,
  options?: RequestOptions,
): Promise<SkyFieldResponse> {
  const isDefault =
    !params ||
    ((params.morphology === undefined || params.morphology === null) &&
      (params.z_min === undefined || params.z_min === null) &&
      (params.z_max === undefined || params.z_max === null) &&
      (params.min_anomaly === undefined || params.min_anomaly === null) &&
      (params.limit === undefined || params.limit === 5000));

  if (isDefault && !options?.force && skyFieldSingleton) {
    return skyFieldSingleton;
  }

  const qs = buildQueryString({
    morphology: params?.morphology,
    z_min: params?.z_min,
    z_max: params?.z_max,
    min_anomaly: params?.min_anomaly,
    limit: params?.limit,
  });

  const data = await requestJson<SkyFieldResponse>(
    `/api/sky/field${qs}`,
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );

  if (isDefault) {
    skyFieldSingleton = data;
  }
  return data;
}

// ---------------------------------------------------------------------------
// Endpoint 3: GET /api/sky/object/{obj_id}
// ---------------------------------------------------------------------------
export async function getSkyObject(
  objId: string,
  options?: RequestOptions & { maxNeighbors?: number },
): Promise<GalaxyDetailResponse> {
  const maxNeighbors = options?.maxNeighbors ?? 10;
  const cacheKey = `${objId}:${maxNeighbors}`;
  if (!options?.force) {
    const cached = getCachedGalaxy(cacheKey);
    if (cached) return cached;
  }

  const qs = buildQueryString({
    max_neighbors: maxNeighbors !== 10 ? maxNeighbors : undefined,
  });

  const data = await requestJson<GalaxyDetailResponse>(
    `/api/sky/object/${encodeURIComponent(objId)}${qs}`,
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );
  setCachedGalaxy(cacheKey, data);
  return data;
}

// ---------------------------------------------------------------------------
// Endpoint 4: GET /api/sky/cutout/{obj_id}/{variant}
// ---------------------------------------------------------------------------
export function getSkyCutoutUrl(
  objId: string,
  variant: "raw" | "denoised" = "raw",
): string {
  return resolveApiUrl(
    `/api/sky/cutout/${encodeURIComponent(objId)}/${variant}`,
  );
}

// ---------------------------------------------------------------------------
// Endpoint 5: POST /api/sky/infer-upload
// ---------------------------------------------------------------------------
export function inferSkyUpload(
  file: File,
  includeDenoise = true,
  topKSpectra = 5,
  options?: RequestOptions,
): Promise<SkyInferUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("include_denoise", includeDenoise ? "true" : "false");
  form.append("top_k_spectra", String(topKSpectra));

  return requestJson<SkyInferUploadResponse>(
    "/api/sky/infer-upload",
    { method: "POST", body: form },
    options?.timeoutMs ?? POST_TIMEOUT_MS,
    options?.signal,
  );
}

// ---------------------------------------------------------------------------
// Endpoint 6: GET /api/universe/umap
// ---------------------------------------------------------------------------
export async function getUniverseUmap(
  limit = 5000,
  options?: RequestOptions,
): Promise<UniverseUmapResponse> {
  const isDefault = limit === 5000;
  if (isDefault && !options?.force && universeUmapSingleton) {
    return universeUmapSingleton;
  }

  const qs = buildQueryString({ limit: isDefault ? undefined : limit });
  const data = await requestJson<UniverseUmapResponse>(
    `/api/universe/umap${qs}`,
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );

  if (isDefault) {
    universeUmapSingleton = data;
  }
  return data;
}

// ---------------------------------------------------------------------------
// Endpoint 7: GET /api/retrieval/{mode}/{obj_id}
// ---------------------------------------------------------------------------
export function getRetrieval(
  mode: RetrievalMode,
  objId: string,
  k = 8,
  options?: RequestOptions,
): Promise<RetrievalResponse> {
  const qs = buildQueryString({ k });
  return requestJson<RetrievalResponse>(
    `/api/retrieval/${encodeURIComponent(mode)}/${encodeURIComponent(objId)}${qs}`,
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );
}

// ---------------------------------------------------------------------------
// Endpoint 8: GET /api/retrieval/anomalies
// ---------------------------------------------------------------------------
export function getAnomalies(
  limit = 20,
  offset = 0,
  options?: RequestOptions,
): Promise<AnomaliesResponse> {
  const qs = buildQueryString({ limit, offset });
  return requestJson<AnomaliesResponse>(
    `/api/retrieval/anomalies${qs}`,
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );
}

// ---------------------------------------------------------------------------
// Endpoint 9: GET /api/transits
// ---------------------------------------------------------------------------
export async function listTransits(
  params?: TransitsListParams,
  options?: RequestOptions,
): Promise<TransitsListResponse> {
  const isDefault =
    !params ||
    ((!params.label || params.label === "") &&
      (!params.mission || params.mission === "") &&
      (!params.search || params.search === "") &&
      (params.limit === undefined || params.limit === 300));

  if (isDefault && !options?.force && transitsSingleton) {
    return transitsSingleton;
  }

  const qs = buildQueryString({
    label: params?.label,
    mission: params?.mission,
    search: params?.search,
    limit: params?.limit,
  });

  const data = await requestJson<TransitsListResponse>(
    `/api/transits${qs}`,
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );

  if (isDefault) {
    transitsSingleton = data;
  }
  return data;
}

// ---------------------------------------------------------------------------
// Endpoint 10: GET /api/transits/{star_id}
// ---------------------------------------------------------------------------
export function getTransitDetail(
  starId: string,
  options?: RequestOptions,
): Promise<TransitDetailResponse> {
  return requestJson<TransitDetailResponse>(
    `/api/transits/${encodeURIComponent(starId)}`,
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );
}

// ---------------------------------------------------------------------------
// Endpoint 11: POST /api/transits/infer-upload
// ---------------------------------------------------------------------------
export function inferTransitUpload(
  file: File,
  opts?: TransitInferUploadOptions,
  options?: RequestOptions,
): Promise<TransitInferUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  if (
    opts?.periodDays !== undefined &&
    opts?.periodDays !== null &&
    Number.isFinite(opts.periodDays)
  ) {
    form.append("period_days", String(opts.periodDays));
  }
  if (
    opts?.t0Days !== undefined &&
    opts?.t0Days !== null &&
    Number.isFinite(opts.t0Days)
  ) {
    form.append("t0_days", String(opts.t0Days));
  }
  if (
    opts?.durationHours !== undefined &&
    opts?.durationHours !== null &&
    Number.isFinite(opts.durationHours)
  ) {
    form.append("duration_hours", String(opts.durationHours));
  }

  return requestJson<TransitInferUploadResponse>(
    "/api/transits/infer-upload",
    { method: "POST", body: form },
    options?.timeoutMs ?? POST_TIMEOUT_MS,
    options?.signal,
  );
}

// ---------------------------------------------------------------------------
// Endpoint 12: GET /api/research/benchmarks
// ---------------------------------------------------------------------------
export async function getResearchBenchmarks(
  options?: RequestOptions,
): Promise<ResearchBenchmarksResponse> {
  if (!options?.force && researchBenchmarksSingleton) {
    return researchBenchmarksSingleton;
  }

  const data = await requestJson<ResearchBenchmarksResponse>(
    "/api/research/benchmarks",
    { method: "GET" },
    options?.timeoutMs ?? GET_TIMEOUT_MS,
    options?.signal,
  );
  researchBenchmarksSingleton = data;
  return data;
}
