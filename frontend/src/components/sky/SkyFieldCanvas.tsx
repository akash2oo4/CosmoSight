"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Lock, Minus, Plus, RotateCcw, Unlock } from "lucide-react";
import { PanelCard } from "@/components/shell/PanelCard";
import { useCanvasResize } from "@/hooks/useCanvasResize";
import {
  ANOMALY_STOPS,
  REDSHIFT_STOPS,
  getMorphologyColor,
  getMorphologyRgb,
  sampleAnomalyRgb,
  sampleRedshiftRgb,
  type RgbTuple,
} from "@/lib/colormaps";
import { fmtFixed } from "@/lib/astroPhysics";
import type { SkyFieldObject, SkyFieldResponse } from "@/lib/types";

export type SkyColorMode = "morphology" | "redshift" | "anomaly";

export interface SkyFieldCanvasProps {
  field: SkyFieldResponse | null;
  loading: boolean;
  error: string | null;
  onRetry?: () => void;
  selectedObjId: string | null;
  onSelectObject: (obj: SkyFieldObject) => void;
  uploadModeActive?: boolean;
}

interface SpatialIndex {
  count: number;
  ra: Float32Array;
  dec: Float32Array;
  zTrue: Float32Array;
  zPred: Float32Array;
  morphId: Uint8Array;
  anomaly: Float32Array;
  magR: Float32Array;
  objects: SkyFieldObject[];
  idToIdx: Map<string, number>;
  raMin: number;
  raMax: number;
  decMin: number;
  decMax: number;
  gridSize: number;
  cellOffsets: Int32Array;
  cellIndices: Int32Array;
}

interface CameraState {
  cx: number;
  cy: number;
  zoom: number;
}

interface HoverState {
  idx: number;
  x: number;
  y: number;
}

const GRID_SIZE = 32;
const MIN_ZOOM = 0.8;
const MAX_ZOOM = 25;
const PICK_RADIUS_PX = 10;

function pickTickStep(span: number, targetTicks = 6): number {
  if (!Number.isFinite(span) || span <= 0) return 1;
  const raw = span / targetTicks;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  if (norm < 1.5) return 1 * mag;
  if (norm < 3.5) return 2 * mag;
  if (norm < 7.5) return 5 * mag;
  return 10 * mag;
}

function buildSpatialIndex(field: SkyFieldResponse): SpatialIndex {
  const objects = field.objects;
  const count = objects.length;
  const ra = new Float32Array(count);
  const dec = new Float32Array(count);
  const zTrue = new Float32Array(count);
  const zPred = new Float32Array(count);
  const morphId = new Uint8Array(count);
  const anomaly = new Float32Array(count);
  const magR = new Float32Array(count);
  const idToIdx = new Map<string, number>();

  let raMin = field.bounds.ra_min;
  let raMax = field.bounds.ra_max;
  let decMin = field.bounds.dec_min;
  let decMax = field.bounds.dec_max;

  if (count > 0 && (!Number.isFinite(raMin) || raMax <= raMin)) {
    raMin = Infinity;
    raMax = -Infinity;
    decMin = Infinity;
    decMax = -Infinity;
    for (let i = 0; i < count; i++) {
      const o = objects[i];
      if (o.ra < raMin) raMin = o.ra;
      if (o.ra > raMax) raMax = o.ra;
      if (o.dec < decMin) decMin = o.dec;
      if (o.dec > decMax) decMax = o.dec;
    }
  }
  if (raMax <= raMin) raMax = raMin + 1;
  if (decMax <= decMin) decMax = decMin + 1;

  const raSpan = raMax - raMin;
  const decSpan = decMax - decMin;
  const totalCells = GRID_SIZE * GRID_SIZE;
  const cellCounts = new Int32Array(totalCells);

  for (let i = 0; i < count; i++) {
    const o = objects[i];
    ra[i] = o.ra;
    dec[i] = o.dec;
    zTrue[i] = o.z_true;
    zPred[i] = o.z_pred;
    morphId[i] = o.morphology_id;
    anomaly[i] = o.anomaly_score;
    magR[i] = o.mag_r ?? Number.NaN;
    idToIdx.set(o.obj_id, i);

    const cx = Math.min(
      GRID_SIZE - 1,
      Math.max(0, Math.floor(((o.ra - raMin) / raSpan) * GRID_SIZE)),
    );
    const cy = Math.min(
      GRID_SIZE - 1,
      Math.max(0, Math.floor(((o.dec - decMin) / decSpan) * GRID_SIZE)),
    );
    cellCounts[cy * GRID_SIZE + cx]++;
  }

  const cellOffsets = new Int32Array(totalCells + 1);
  for (let c = 0; c < totalCells; c++) {
    cellOffsets[c + 1] = cellOffsets[c] + cellCounts[c];
  }

  const writeCursor = new Int32Array(cellOffsets);
  const cellIndices = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    const cx = Math.min(
      GRID_SIZE - 1,
      Math.max(0, Math.floor(((ra[i] - raMin) / raSpan) * GRID_SIZE)),
    );
    const cy = Math.min(
      GRID_SIZE - 1,
      Math.max(0, Math.floor(((dec[i] - decMin) / decSpan) * GRID_SIZE)),
    );
    const cell = cy * GRID_SIZE + cx;
    cellIndices[writeCursor[cell]++] = i;
  }

  return {
    count,
    ra,
    dec,
    zTrue,
    zPred,
    morphId,
    anomaly,
    magR,
    objects,
    idToIdx,
    raMin,
    raMax,
    decMin,
    decMax,
    gridSize: GRID_SIZE,
    cellOffsets,
    cellIndices,
  };
}

function getBaseScale(
  index: SpatialIndex,
  width: number,
  height: number,
): number {
  const padLeft = 44;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 26;
  const plotW = Math.max(10, width - padLeft - padRight);
  const plotH = Math.max(10, height - padTop - padBottom);
  const raSpan = Math.max(1e-4, index.raMax - index.raMin);
  const decSpan = Math.max(1e-4, index.decMax - index.decMin);
  return Math.min(plotW / raSpan, plotH / decSpan);
}

export function SkyFieldCanvas({
  field,
  loading,
  error,
  onRetry,
  selectedObjId,
  onSelectObject,
  uploadModeActive = false,
}: SkyFieldCanvasProps) {
  const [colorMode, setColorMode] = useState<SkyColorMode>("morphology");
  const [hover, setHover] = useState<HoverState | null>(null);
  const [isTouchOrNarrow, setIsTouchOrNarrow] = useState(false);
  const [panLocked, setPanLocked] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const { ref: wrapRef, width, height, dpr } = useCanvasResize<HTMLDivElement>();

  const index = useMemo(() => {
    if (!field) return null;
    return buildSpatialIndex(field);
  }, [field]);

  const cameraRef = useRef<CameraState>({ cx: 0, cy: 0, zoom: 1 });
  const initForIndexRef = useRef<SpatialIndex | null>(null);
  const rafRef = useRef(0);
  const dragRef = useRef<{
    active: boolean;
    pointerId: number;
    startX: number;
    startY: number;
    startCx: number;
    startCy: number;
    moved: boolean;
  }>({
    active: false,
    pointerId: -1,
    startX: 0,
    startY: 0,
    startCx: 0,
    startCy: 0,
    moved: false,
  });

  const colorCache = useMemo(() => {
    if (!index) return null;
    const colors = new Array<string>(index.count);
    for (let i = 0; i < index.count; i++) {
      let rgb: RgbTuple;
      if (colorMode === "morphology") {
        rgb = getMorphologyRgb(index.morphId[i]);
      } else if (colorMode === "redshift") {
        rgb = sampleRedshiftRgb(index.zTrue[i], 0, 0.45);
      } else {
        rgb = sampleAnomalyRgb(index.anomaly[i], 0, 1);
      }
      colors[i] = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
    }
    return colors;
  }, [index, colorMode]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const mqPointer = window.matchMedia("(pointer: coarse)");
    const mqWidth = window.matchMedia("(max-width: 1023px)");
    const sync = () => {
      const mobile = mqPointer.matches || mqWidth.matches;
      setIsTouchOrNarrow(mobile);
      setPanLocked(mobile);
    };
    sync();
    mqPointer.addEventListener("change", sync);
    mqWidth.addEventListener("change", sync);
    return () => {
      mqPointer.removeEventListener("change", sync);
      mqWidth.removeEventListener("change", sync);
    };
  }, []);

  if (index && initForIndexRef.current !== index) {
    initForIndexRef.current = index;
    cameraRef.current = {
      cx: (index.raMin + index.raMax) * 0.5,
      cy: (index.decMin + index.decMax) * 0.5,
      zoom: 1,
    };
  }

  const drawFrame = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !index || !colorCache || width <= 0 || height <= 0) return;

    const targetW = Math.max(1, Math.round(width * dpr));
    const targetH = Math.max(1, Math.round(height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background void fill
    ctx.fillStyle = "#05070D";
    ctx.fillRect(0, 0, width, height);

    const padLeft = 44;
    const padRight = 14;
    const padTop = 14;
    const padBottom = 26;
    const plotW = Math.max(10, width - padLeft - padRight);
    const plotH = Math.max(10, height - padTop - padBottom);
    const originX = padLeft + plotW * 0.5;
    const originY = padTop + plotH * 0.5;

    const cam = cameraRef.current;
    const scale = getBaseScale(index, width, height) * cam.zoom;

    const raLeft = cam.cx - (originX - padLeft) / scale;
    const raRight = cam.cx + (padLeft + plotW - originX) / scale;
    const decTop = cam.cy + (originY - padTop) / scale;
    const decBottom = cam.cy - (padTop + plotH - originY) / scale;

    // Clipped plot region
    ctx.save();
    ctx.beginPath();
    ctx.rect(padLeft, padTop, plotW, plotH);
    ctx.clip();

    // Adaptive RA/Dec graticule
    const raStep = pickTickStep(raRight - raLeft, Math.max(3, Math.floor(plotW / 76)));
    const decStep = pickTickStep(decTop - decBottom, Math.max(3, Math.floor(plotH / 64)));

    ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();

    const firstRa = Math.ceil(raLeft / raStep) * raStep;
    for (let r = firstRa; r <= raRight; r += raStep) {
      const x = Math.round(originX + (r - cam.cx) * scale) + 0.5;
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
    }
    const firstDec = Math.ceil(decBottom / decStep) * decStep;
    for (let d = firstDec; d <= decTop; d += decStep) {
      const y = Math.round(originY - (d - cam.cy) * scale) + 0.5;
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
    }
    ctx.stroke();

    // Draw galaxy points
    const radius = Math.min(4.4, Math.max(1.85, 1.85 + Math.log2(cam.zoom + 0.5) * 0.52));
    const twoPi = Math.PI * 2;
    const raArr = index.ra;
    const decArr = index.dec;
    const anomArr = index.anomaly;
    const globalAlpha = uploadModeActive ? 0.55 : 0.92;

    if (colorMode === "anomaly") {
      ctx.globalAlpha = uploadModeActive ? 0.5 : 0.85;
      for (let i = 0; i < index.count; i++) {
        const px = originX + (raArr[i] - cam.cx) * scale;
        const py = originY - (decArr[i] - cam.cy) * scale;
        if (px < padLeft - 6 || px > padLeft + plotW + 6 || py < padTop - 6 || py > padTop + plotH + 6) {
          continue;
        }
        const a = anomArr[i];
        const ptR = a >= 0.7 ? radius + 1.1 : radius * 0.95;
        ctx.fillStyle = colorCache[i];
        ctx.beginPath();
        ctx.arc(px, py, ptR, 0, twoPi);
        ctx.fill();
      }
    } else {
      ctx.globalAlpha = globalAlpha;
      const dSize = radius * 1.9;
      const half = dSize * 0.5;
      const useCircles = cam.zoom >= 2.2;
      for (let i = 0; i < index.count; i++) {
        const px = originX + (raArr[i] - cam.cx) * scale;
        const py = originY - (decArr[i] - cam.cy) * scale;
        if (px < padLeft - 6 || px > padLeft + plotW + 6 || py < padTop - 6 || py > padTop + plotH + 6) {
          continue;
        }
        ctx.fillStyle = colorCache[i];
        if (useCircles) {
          ctx.beginPath();
          ctx.arc(px, py, radius, 0, twoPi);
          ctx.fill();
        } else {
          ctx.fillRect(px - half, py - half, dSize, dSize);
        }
      }
    }

    ctx.globalAlpha = 1;

    // Hover highlight
    if (hover && hover.idx >= 0 && hover.idx < index.count) {
      const hx = originX + (raArr[hover.idx] - cam.cx) * scale;
      const hy = originY - (decArr[hover.idx] - cam.cy) * scale;
      ctx.strokeStyle = "#e9edf3";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(hx, hy, radius + 4, 0, twoPi);
      ctx.stroke();
    }

    // Selected #22D3EE reticle
    const selIdx = selectedObjId ? index.idToIdx.get(selectedObjId) : undefined;
    if (selIdx !== undefined) {
      const sx = originX + (raArr[selIdx] - cam.cx) * scale;
      const sy = originY - (decArr[selIdx] - cam.cy) * scale;
      ctx.strokeStyle = "#22D3EE";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(8, radius + 6), 0, twoPi);
      ctx.stroke();

      const inner = Math.max(10, radius + 8);
      const outer = inner + 6;
      ctx.beginPath();
      ctx.moveTo(sx - outer, sy);
      ctx.lineTo(sx - inner, sy);
      ctx.moveTo(sx + inner, sy);
      ctx.lineTo(sx + outer, sy);
      ctx.moveTo(sx, sy - outer);
      ctx.lineTo(sx, sy - inner);
      ctx.moveTo(sx, sy + inner);
      ctx.lineTo(sx, sy + outer);
      ctx.stroke();

      ctx.fillStyle = "#22D3EE";
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(2.6, radius * 0.9), 0, twoPi);
      ctx.fill();
    }

    ctx.restore();

    // Plot hairline frame
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padLeft + 0.5, padTop + 0.5, plotW - 1, plotH - 1);

    // Axis ticks in JetBrains Mono
    ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = "#8891a1";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const raDecimals = raStep < 0.1 ? 2 : raStep < 1 ? 1 : 0;
    for (let r = firstRa; r <= raRight; r += raStep) {
      const x = originX + (r - cam.cx) * scale;
      if (x < padLeft + 10 || x > padLeft + plotW - 10) continue;
      ctx.fillText(r.toFixed(raDecimals), x, padTop + plotH + 6);
    }

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const decDecimals = decStep < 0.1 ? 2 : decStep < 1 ? 1 : 0;
    for (let d = firstDec; d <= decTop; d += decStep) {
      const y = originY - (d - cam.cy) * scale;
      if (y < padTop + 8 || y > padTop + plotH - 8) continue;
      ctx.fillText(d.toFixed(decDecimals), padLeft - 6, y);
    }
  }, [index, colorCache, width, height, dpr, colorMode, hover, selectedObjId, uploadModeActive]);

  const scheduleDraw = useCallback(() => {
    if (rafRef.current) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = 0;
      drawFrame();
    });
  }, [drawFrame]);

  useEffect(() => {
    scheduleDraw();
  }, [scheduleDraw]);

  useEffect(() => {
    return () => {
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      }
    };
  }, []);

  const hitTest = useCallback(
    (localX: number, localY: number): number => {
      if (!index || width <= 0 || height <= 0) return -1;
      const padLeft = 44;
      const padRight = 14;
      const padTop = 14;
      const padBottom = 26;
      const plotW = Math.max(10, width - padLeft - padRight);
      const plotH = Math.max(10, height - padTop - padBottom);
      const originX = padLeft + plotW * 0.5;
      const originY = padTop + plotH * 0.5;

      const cam = cameraRef.current;
      const scale = getBaseScale(index, width, height) * cam.zoom;
      const worldX = cam.cx + (localX - originX) / scale;
      const worldY = cam.cy - (localY - originY) / scale;
      const worldRadius = PICK_RADIUS_PX / scale;

      const raSpan = index.raMax - index.raMin;
      const decSpan = index.decMax - index.decMin;
      const minCellX = Math.max(
        0,
        Math.floor(((worldX - worldRadius - index.raMin) / raSpan) * index.gridSize),
      );
      const maxCellX = Math.min(
        index.gridSize - 1,
        Math.floor(((worldX + worldRadius - index.raMin) / raSpan) * index.gridSize),
      );
      const minCellY = Math.max(
        0,
        Math.floor(((worldY - worldRadius - index.decMin) / decSpan) * index.gridSize),
      );
      const maxCellY = Math.min(
        index.gridSize - 1,
        Math.floor(((worldY + worldRadius - index.decMin) / decSpan) * index.gridSize),
      );

      let bestIdx = -1;
      let bestDistSq = PICK_RADIUS_PX * PICK_RADIUS_PX;

      for (let cy = minCellY; cy <= maxCellY; cy++) {
        const rowBase = cy * index.gridSize;
        for (let cx = minCellX; cx <= maxCellX; cx++) {
          const cell = rowBase + cx;
          const start = index.cellOffsets[cell];
          const end = index.cellOffsets[cell + 1];
          for (let k = start; k < end; k++) {
            const idx = index.cellIndices[k];
            const px = originX + (index.ra[idx] - cam.cx) * scale;
            const py = originY - (index.dec[idx] - cam.cy) * scale;
            const dx = px - localX;
            const dy = py - localY;
            const dSq = dx * dx + dy * dy;
            if (dSq < bestDistSq) {
              bestDistSq = dSq;
              bestIdx = idx;
            }
          }
        }
      }
      return bestIdx;
    },
    [index, width, height],
  );

  const zoomAt = useCallback(
    (factor: number, anchorX?: number, anchorY?: number) => {
      if (!index || width <= 0 || height <= 0) return;
      const padLeft = 44;
      const padRight = 14;
      const padTop = 14;
      const padBottom = 26;
      const plotW = Math.max(10, width - padLeft - padRight);
      const plotH = Math.max(10, height - padTop - padBottom);
      const originX = padLeft + plotW * 0.5;
      const originY = padTop + plotH * 0.5;

      const cam = cameraRef.current;
      const base = getBaseScale(index, width, height);
      const nextZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, cam.zoom * factor));
      if (Math.abs(nextZoom - cam.zoom) < 1e-4) return;

      const ax = anchorX ?? originX;
      const ay = anchorY ?? originY;
      const oldScale = base * cam.zoom;
      const newScale = base * nextZoom;
      const worldX = cam.cx + (ax - originX) / oldScale;
      const worldY = cam.cy - (ay - originY) / oldScale;

      cam.zoom = nextZoom;
      cam.cx = worldX - (ax - originX) / newScale;
      cam.cy = worldY + (ay - originY) / newScale;
      scheduleDraw();
    },
    [index, width, height, scheduleDraw],
  );

  const resetView = useCallback(() => {
    if (!index) return;
    cameraRef.current = {
      cx: (index.raMin + index.raMax) * 0.5,
      cy: (index.decMin + index.decMax) * 0.5,
      zoom: 1,
    };
    scheduleDraw();
  }, [index, scheduleDraw]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      if (isTouchOrNarrow && panLocked) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const lx = e.clientX - rect.left;
      const ly = e.clientY - rect.top;
      const factor = Math.exp(-e.deltaY * 0.0018);
      zoomAt(factor, lx, ly);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [isTouchOrNarrow, panLocked, zoomAt]);

  const handlePointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const rect = e.currentTarget.getBoundingClientRect();
    const lx = e.clientX - rect.left;
    const ly = e.clientY - rect.top;
    if (isTouchOrNarrow && panLocked) {
      return;
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      pointerId: e.pointerId,
      startX: lx,
      startY: ly,
      startCx: cameraRef.current.cx,
      startCy: cameraRef.current.cy,
      moved: false,
    };
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const lx = e.clientX - rect.left;
    const ly = e.clientY - rect.top;

    if (dragRef.current.active && dragRef.current.pointerId === e.pointerId && index) {
      const dx = lx - dragRef.current.startX;
      const dy = ly - dragRef.current.startY;
      if (Math.hypot(dx, dy) > 3) {
        dragRef.current.moved = true;
      }
      const scale = getBaseScale(index, width, height) * cameraRef.current.zoom;
      cameraRef.current.cx = dragRef.current.startCx - dx / scale;
      cameraRef.current.cy = dragRef.current.startCy + dy / scale;
      setHover(null);
      scheduleDraw();
      return;
    }

    const hitIdx = hitTest(lx, ly);
    if (hitIdx >= 0) {
      setHover({ idx: hitIdx, x: lx, y: ly });
    } else if (hover !== null) {
      setHover(null);
    }
  };

  const handlePointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const lx = e.clientX - rect.left;
    const ly = e.clientY - rect.top;

    if (dragRef.current.active && dragRef.current.pointerId === e.pointerId) {
      const wasClick = !dragRef.current.moved;
      dragRef.current.active = false;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if capture already released.
      }
      if (wasClick && index) {
        const hitIdx = hitTest(lx, ly);
        if (hitIdx >= 0) {
          onSelectObject(index.objects[hitIdx]);
        }
      }
      return;
    }

    if (isTouchOrNarrow && panLocked && index) {
      const hitIdx = hitTest(lx, ly);
      if (hitIdx >= 0) {
        onSelectObject(index.objects[hitIdx]);
      }
    }
  };

  const hoveredObj =
    hover && index && hover.idx >= 0 ? index.objects[hover.idx] : null;

  const tooltipLeft = hover ? Math.min(Math.max(8, hover.x + 12), Math.max(8, width - 210)) : 0;
  const tooltipTop = hover ? (hover.y > height - 104 ? Math.max(8, hover.y - 96) : hover.y + 12) : 0;

  return (
    <PanelCard
      title="Sky field"
      subtitle={
        field
          ? `${field.total.toLocaleString()} catalog galaxies · RA/Dec (deg)`
          : "Loading sky catalog"
      }
      loading={loading && !field}
      loadingLabel="Loading sky field..."
      error={error}
      onRetry={onRetry}
      padded={false}
      className="min-h-[360px] flex-1"
      actions={
        <div className="flex items-center gap-1.5">
          {isTouchOrNarrow ? (
            <button
              type="button"
              onClick={() => setPanLocked((v) => !v)}
              aria-pressed={!panLocked}
              title={panLocked ? "Unlock pan and zoom" : "Lock pan for page scroll"}
              className="obs-btn !min-h-[30px] !px-2 text-[12px]"
            >
              {panLocked ? <Lock size={13} /> : <Unlock size={13} />}
              <span>{panLocked ? "Pan locked" : "Pan active"}</span>
            </button>
          ) : null}
          <div className="obs-seg" role="group" aria-label="Canvas zoom controls">
            <button
              type="button"
              className="obs-seg__btn !px-2"
              onClick={() => zoomAt(1.35)}
              aria-label="Zoom in"
              title="Zoom in"
            >
              <Plus size={14} />
            </button>
            <button
              type="button"
              className="obs-seg__btn !px-2"
              onClick={() => zoomAt(1 / 1.35)}
              aria-label="Zoom out"
              title="Zoom out"
            >
              <Minus size={14} />
            </button>
            <button
              type="button"
              className="obs-seg__btn !px-2"
              onClick={resetView}
              aria-label="Reset sky field view"
              title="Reset view"
            >
              <RotateCcw size={13} />
            </button>
          </div>
        </div>
      }
    >
      <div className="flex h-full min-h-[300px] flex-col">
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--obs-border)] px-3.5 py-2">
          <div className="obs-seg" role="group" aria-label="Sky field color mode">
            {(
              [
                ["morphology", "Morphology"],
                ["redshift", "Redshift z"],
                ["anomaly", "Anomaly"],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                aria-pressed={colorMode === mode}
                onClick={() => setColorMode(mode)}
                className="obs-seg__btn !text-[12px]"
              >
                {label}
              </button>
            ))}
          </div>
          {uploadModeActive ? (
            <span className="text-[12px] text-[var(--sci-cyan)]">
              Click a dot to return to catalog
            </span>
          ) : null}
        </div>

        <div
          ref={wrapRef}
          className="relative min-h-[240px] flex-1 overflow-hidden bg-[var(--obs-void)]"
        >
          <canvas
            ref={canvasRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerLeave={() => {
              if (!dragRef.current.active) setHover(null);
            }}
            className={`block h-full w-full ${
              isTouchOrNarrow && panLocked
                ? "cursor-pointer touch-pan-y"
                : "cursor-crosshair touch-none"
            }`}
            aria-label="Interactive RA and Dec galaxy sky field canvas"
          />

          {hoveredObj ? (
            <div
              className="pointer-events-none absolute z-10 w-[198px] rounded-[2px] border border-[var(--obs-border-strong)] bg-[rgba(11,15,26,0.94)] px-2.5 py-2 text-[12px] leading-4 text-[var(--p-ink)]"
              style={{ left: tooltipLeft, top: tooltipTop }}
            >
              <div className="telemetry truncate font-medium text-[var(--sci-cyan)]">
                {hoveredObj.obj_id}
              </div>
              <div className="mt-1 flex items-center gap-1.5 text-[var(--p-muted)]">
                <span
                  aria-hidden="true"
                  className="inline-block h-2 w-2 shrink-0 rounded-full"
                  style={{
                    backgroundColor: getMorphologyColor(hoveredObj.morphology_id),
                  }}
                />
                <span className="truncate">{hoveredObj.morphology_label}</span>
              </div>
              <div className="telemetry mt-1 grid grid-cols-2 gap-x-2 gap-y-0.5 text-[11px] text-[var(--p-ink)]">
                <span className="text-[var(--p-muted)]">z</span>
                <span className="text-right">{fmtFixed(hoveredObj.z_true, 4)}</span>
                <span className="text-[var(--p-muted)]">Anomaly</span>
                <span className="text-right">
                  {fmtFixed(hoveredObj.anomaly_score, 3)}
                </span>
              </div>
            </div>
          ) : null}
        </div>

        <div className="flex shrink-0 items-center justify-between gap-3 border-t border-[var(--obs-border)] px-3.5 py-1.5 text-[12px] text-[var(--p-muted)]">
          {colorMode === "morphology" ? (
            <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--morph-0)]" />
                Disturbed
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--morph-2)]" />
                Smooth
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--morph-5)]" />
                Spiral
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--morph-8)]" />
                Edge-on
              </span>
            </div>
          ) : colorMode === "redshift" ? (
            <div className="flex w-full items-center gap-2">
              <span className="telemetry text-[11px]">0.00</span>
              <div
                className="h-2 flex-1 rounded-[1px]"
                style={{
                  background: `linear-gradient(90deg, ${REDSHIFT_STOPS.join(", ")})`,
                }}
              />
              <span className="telemetry text-[11px]">0.45</span>
            </div>
          ) : (
            <div className="flex w-full items-center gap-2">
              <span className="telemetry text-[11px]">0.00</span>
              <div
                className="h-2 flex-1 rounded-[1px]"
                style={{
                  background: `linear-gradient(90deg, ${ANOMALY_STOPS.join(", ")})`,
                }}
              />
              <span className="telemetry text-[11px]">1.00</span>
            </div>
          )}
          <span className="telemetry shrink-0 text-[11px] text-[var(--p-muted)]">
            RA / Dec
          </span>
        </div>
      </div>
    </PanelCard>
  );
}
