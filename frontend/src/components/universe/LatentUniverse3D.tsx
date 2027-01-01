"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import Link from "next/link";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { ArrowUpRight, Lock, RotateCcw, Unlock } from "lucide-react";
import { PanelCard } from "@/components/shell/PanelCard";
import { useCanvasResize } from "@/hooks/useCanvasResize";
import { resolveImageSrc } from "@/lib/api";
import { fmtFixed } from "@/lib/astroPhysics";
import {
  ANOMALY_STOPS,
  REDSHIFT_STOPS,
  getMorphologyColor,
  getMorphologyRgb,
  sampleAnomalyRgb,
  sampleRedshiftRgb,
  type RgbTuple,
} from "@/lib/colormaps";
import type { UniversePoint, UniverseUmapResponse } from "@/lib/types";

export type UniverseColorMode = "morphology" | "redshift" | "anomaly";

export interface LatentUniverse3DProps {
  umap: UniverseUmapResponse | null;
  loading: boolean;
  error: string | null;
  onRetry?: () => void;
  selectedObjId: string | null;
  onSelectObject: (objId: string) => void;
}

interface NormalizedCloud {
  count: number;
  positions: Float32Array;
  zTrue: Float32Array;
  morphId: Uint8Array;
  anomaly: Float32Array;
  points: UniversePoint[];
  idToIdx: Map<string, number>;
}

interface HoverInfo {
  idx: number;
  x: number;
  y: number;
}

const DEFAULT_CAM_POS = new THREE.Vector3(0, 1.35, 5.1);
const PICK_RADIUS_PX = 14;
const IDLE_STOP_MS = 2000;

const VERT_SHADER = /* glsl */ `
  attribute vec3 aColor;
  attribute float aSize;
  attribute float aState;
  uniform float uDpr;
  varying vec3 vColor;
  varying float vState;

  void main() {
    vColor = aColor;
    vState = aState;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    float dist = max(0.8, -mvPos.z);
    float sizePx = aSize * uDpr * (5.2 / dist);
    if (aState > 1.5) {
      sizePx = max(sizePx * 1.9, 14.0 * uDpr);
    } else if (aState > 0.5) {
      sizePx = max(sizePx * 1.5, 11.0 * uDpr);
    }
    gl_PointSize = clamp(sizePx, 2.2 * uDpr, 28.0 * uDpr);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const FRAG_SHADER = /* glsl */ `
  varying vec3 vColor;
  varying float vState;

  void main() {
    vec2 p = gl_PointCoord - vec2(0.5);
    float r = length(p);
    if (r > 0.5) discard;

    if (vState > 1.5) {
      // Selected galaxy: bright cyan core + crisp ring
      float core = 1.0 - smoothstep(0.14, 0.22, r);
      float ring = smoothstep(0.32, 0.36, r) * (1.0 - smoothstep(0.42, 0.49, r));
      vec3 cyan = vec3(0.133, 0.827, 0.933);
      float alpha = max(core * 0.98, ring * 0.95);
      gl_FragColor = vec4(cyan, alpha);
      return;
    }

    if (vState > 0.5) {
      // Hovered galaxy: soft halo + bright center
      float core = 1.0 - smoothstep(0.16, 0.28, r);
      float ring = smoothstep(0.34, 0.39, r) * (1.0 - smoothstep(0.44, 0.49, r));
      vec3 col = mix(vColor, vec3(0.914, 0.929, 0.953), 0.55);
      float alpha = max(core * 0.95, ring * 0.85);
      gl_FragColor = vec4(col, alpha);
      return;
    }

    float soft = 1.0 - smoothstep(0.18, 0.5, r);
    float core = 1.0 - smoothstep(0.0, 0.22, r);
    float alpha = soft * 0.78 + core * 0.18;
    vec3 col = vColor * (0.92 + core * 0.28);
    gl_FragColor = vec4(col, alpha);
  }
`;

function normalizeCloud(umap: UniverseUmapResponse): NormalizedCloud {
  const pts = umap.points;
  const count = pts.length;
  const positions = new Float32Array(count * 3);
  const zTrue = new Float32Array(count);
  const morphId = new Uint8Array(count);
  const anomaly = new Float32Array(count);
  const idToIdx = new Map<string, number>();

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < count; i++) {
    const p = pts[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
    if (p.z < minZ) minZ = p.z;
    if (p.z > maxZ) maxZ = p.z;
  }

  const cx = count > 0 ? (minX + maxX) * 0.5 : 0;
  const cy = count > 0 ? (minY + maxY) * 0.5 : 0;
  const cz = count > 0 ? (minZ + maxZ) * 0.5 : 0;
  const span = Math.max(1e-4, maxX - minX, maxY - minY, maxZ - minZ);
  const scale = 3.6 / span;

  for (let i = 0; i < count; i++) {
    const p = pts[i];
    const off = i * 3;
    positions[off] = (p.x - cx) * scale;
    positions[off + 1] = (p.y - cy) * scale;
    positions[off + 2] = (p.z - cz) * scale;
    zTrue[i] = p.z_true;
    morphId[i] = p.morphology_id;
    anomaly[i] = p.anomaly_score;
    idToIdx.set(p.obj_id, i);
  }

  return { count, positions, zTrue, morphId, anomaly, points: pts, idToIdx };
}

function fillColorBuffer(
  cloud: NormalizedCloud,
  colorMode: UniverseColorMode,
  out: Float32Array,
): void {
  for (let i = 0; i < cloud.count; i++) {
    let rgb: RgbTuple;
    if (colorMode === "morphology") {
      rgb = getMorphologyRgb(cloud.morphId[i]);
    } else if (colorMode === "redshift") {
      rgb = sampleRedshiftRgb(cloud.zTrue[i], 0, 0.45);
    } else {
      rgb = sampleAnomalyRgb(cloud.anomaly[i], 0, 1);
    }
    const off = i * 3;
    out[off] = rgb[0] / 255;
    out[off + 1] = rgb[1] / 255;
    out[off + 2] = rgb[2] / 255;
  }
}

export function LatentUniverse3D({
  umap,
  loading,
  error,
  onRetry,
  selectedObjId,
  onSelectObject,
}: LatentUniverse3DProps) {
  const [colorMode, setColorMode] = useState<UniverseColorMode>("morphology");
  const [useFallback2D, setUseFallback2D] = useState(false);
  const [hover, setHover] = useState<HoverInfo | null>(null);
  const [isTouchOrNarrow, setIsTouchOrNarrow] = useState(false);
  const [orbitLocked, setOrbitLocked] = useState(false);

  const webglCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const { ref: containerRef, width, height, dpr } = useCanvasResize<HTMLDivElement>();

  const cloud = useMemo(() => {
    if (!umap) return null;
    return normalizeCloud(umap);
  }, [umap]);

  const selectedIdx = useMemo(() => {
    if (!cloud || !selectedObjId) return -1;
    return cloud.idToIdx.get(selectedObjId) ?? -1;
  }, [cloud, selectedObjId]);

  const selectedPoint =
    cloud && selectedIdx >= 0 ? cloud.points[selectedIdx] : null;
  const hoveredPoint =
    cloud && hover && hover.idx >= 0 ? cloud.points[hover.idx] : null;

  // Refs for WebGL scene & demand-driven loop
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const geomRef = useRef<THREE.BufferGeometry | null>(null);
  const matRef = useRef<THREE.ShaderMaterial | null>(null);
  const mvpRef = useRef<THREE.Matrix4>(new THREE.Matrix4());
  const wakeRef = useRef<() => void>(() => {});
  const rafRef = useRef(0);
  const lastActiveRef = useRef(0);
  const draggingRef = useRef(false);
  const pointerDownPosRef = useRef<{ x: number; y: number } | null>(null);

  // Refs for 2D fallback camera
  const fbCamRef = useRef({ yaw: 0.45, pitch: 0.28, zoom: 1 });
  const fbRafRef = useRef(0);
  const fbDragRef = useRef({
    active: false,
    pointerId: -1,
    startX: 0,
    startY: 0,
    startYaw: 0,
    startPitch: 0,
    moved: false,
  });

  useEffect(() => {
    if (typeof window === "undefined") return;
    const mqPointer = window.matchMedia("(pointer: coarse)");
    const mqWidth = window.matchMedia("(max-width: 1023px)");
    const sync = () => {
      const mobile = mqPointer.matches || mqWidth.matches;
      setIsTouchOrNarrow(mobile);
      setOrbitLocked(mobile);
    };
    sync();
    mqPointer.addEventListener("change", sync);
    mqWidth.addEventListener("change", sync);
    return () => {
      mqPointer.removeEventListener("change", sync);
      mqWidth.removeEventListener("change", sync);
    };
  }, []);

  // -------------------------------------------------------------------------
  // WebGL initialization + demand-driven rAF + strict cleanup
  // -------------------------------------------------------------------------
  useEffect(() => {
    if (useFallback2D || !cloud) return;
    const canvas = webglCanvasRef.current;
    if (!canvas) return;

    let renderer: THREE.WebGLRenderer;
    try {
      const testCtx =
        canvas.getContext("webgl2", { antialias: true, alpha: false }) ??
        canvas.getContext("webgl", { antialias: true, alpha: false });
      if (!testCtx) {
        setUseFallback2D(true);
        return;
      }
      renderer = new THREE.WebGLRenderer({
        canvas,
        context: testCtx,
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
      });
    } catch {
      setUseFallback2D(true);
      return;
    }

    renderer.setClearColor(0x05070d, 1);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 16 / 9, 0.05, 80);
    camera.position.copy(DEFAULT_CAM_POS);

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = true;
    controls.minDistance = 1.1;
    controls.maxDistance = 14;
    controls.target.set(0, 0, 0);

    // Build single-draw-call BufferGeometry for all galaxies
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(cloud.positions, 3),
    );

    const colors = new Float32Array(cloud.count * 3);
    fillColorBuffer(cloud, "morphology", colors);
    geometry.setAttribute("aColor", new THREE.BufferAttribute(colors, 3));

    const sizes = new Float32Array(cloud.count);
    for (let i = 0; i < cloud.count; i++) {
      sizes[i] = cloud.anomaly[i] >= 0.7 ? 6.2 : 4.2;
    }
    geometry.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));

    const states = new Float32Array(cloud.count);
    geometry.setAttribute("aState", new THREE.BufferAttribute(states, 1));

    const material = new THREE.ShaderMaterial({
      vertexShader: VERT_SHADER,
      fragmentShader: FRAG_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uDpr: { value: Math.min(window.devicePixelRatio || 1, 2) },
      },
    });

    const points = new THREE.Points(geometry, material);
    scene.add(points);

    rendererRef.current = renderer;
    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    geomRef.current = geometry;
    matRef.current = material;

    const renderTick = () => {
      rafRef.current = 0;
      if (document.hidden) return;
      controls.update();
      renderer.render(scene, camera);

      const now = performance.now();
      if (draggingRef.current || now - lastActiveRef.current < IDLE_STOP_MS) {
        rafRef.current = requestAnimationFrame(renderTick);
      }
    };

    const wake = () => {
      lastActiveRef.current = performance.now();
      if (!rafRef.current && !document.hidden) {
        rafRef.current = requestAnimationFrame(renderTick);
      }
    };
    wakeRef.current = wake;

    const onControlsStart = () => {
      draggingRef.current = true;
      wake();
    };
    const onControlsEnd = () => {
      draggingRef.current = false;
      wake();
    };
    const onVisibilityChange = () => {
      if (document.hidden && rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      } else if (!document.hidden) {
        wake();
      }
    };
    const onContextLost = (event: Event) => {
      event.preventDefault();
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      }
      setUseFallback2D(true);
    };

    controls.addEventListener("change", wake);
    controls.addEventListener("start", onControlsStart);
    controls.addEventListener("end", onControlsEnd);
    document.addEventListener("visibilitychange", onVisibilityChange);
    canvas.addEventListener("webglcontextlost", onContextLost);

    wake();

    return () => {
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      }
      controls.removeEventListener("change", wake);
      controls.removeEventListener("start", onControlsStart);
      controls.removeEventListener("end", onControlsEnd);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      canvas.removeEventListener("webglcontextlost", onContextLost);

      controls.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      try {
        renderer.forceContextLoss();
      } catch {
        // Ignore if context already lost.
      }
      rendererRef.current = null;
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      geomRef.current = null;
      matRef.current = null;
    };
  }, [cloud, useFallback2D]);

  // Keep WebGL viewport size and DPR synced with ResizeObserver
  useEffect(() => {
    if (useFallback2D) return;
    const renderer = rendererRef.current;
    const camera = cameraRef.current;
    const material = matRef.current;
    if (!renderer || !camera || !material || width <= 0 || height <= 0) return;

    renderer.setPixelRatio(dpr);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    material.uniforms.uDpr.value = dpr;
    wakeRef.current();
  }, [useFallback2D, width, height, dpr]);

  // Update OrbitControls enabled state when touch lock toggles
  useEffect(() => {
    const controls = controlsRef.current;
    if (!controls) return;
    controls.enabled = !(isTouchOrNarrow && orbitLocked);
  }, [isTouchOrNarrow, orbitLocked]);

  // Update per-vertex colors when colorMode changes
  useEffect(() => {
    if (useFallback2D || !cloud) return;
    const geom = geomRef.current;
    if (!geom) return;
    const attr = geom.getAttribute("aColor") as THREE.BufferAttribute | undefined;
    if (!attr) return;
    fillColorBuffer(cloud, colorMode, attr.array as Float32Array);
    attr.needsUpdate = true;
    wakeRef.current();
  }, [cloud, colorMode, useFallback2D]);

  // Update selected/hovered state attribute in the single Points draw call
  const hoverIdx = hover?.idx ?? -1;
  useEffect(() => {
    if (useFallback2D || !cloud) return;
    const geom = geomRef.current;
    if (!geom) return;
    const attr = geom.getAttribute("aState") as THREE.BufferAttribute | undefined;
    if (!attr) return;
    const arr = attr.array as Float32Array;
    arr.fill(0);
    if (hoverIdx >= 0 && hoverIdx < cloud.count) {
      arr[hoverIdx] = 1;
    }
    if (selectedIdx >= 0 && selectedIdx < cloud.count) {
      arr[selectedIdx] = 2;
    }
    attr.needsUpdate = true;
    wakeRef.current();
  }, [cloud, selectedIdx, hoverIdx, useFallback2D]);

  // O(N) screen-space 2D projected hit-testing for WebGL (<0.25 ms for 4k pts)
  const hitTestWebGL = useCallback(
    (localX: number, localY: number): number => {
      if (!cloud || !cameraRef.current || width <= 0 || height <= 0) return -1;
      const camera = cameraRef.current;
      camera.updateMatrixWorld();
      const mvp = mvpRef.current;
      mvp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      const m = mvp.elements;

      const m0 = m[0];
      const m1 = m[1];
      const m3 = m[3];
      const m4 = m[4];
      const m5 = m[5];
      const m7 = m[7];
      const m8 = m[8];
      const m9 = m[9];
      const m11 = m[11];
      const m12 = m[12];
      const m13 = m[13];
      const m15 = m[15];

      const halfW = width * 0.5;
      const halfH = height * 0.5;
      const pos = cloud.positions;

      let bestIdx = -1;
      let bestDistSq = PICK_RADIUS_PX * PICK_RADIUS_PX;

      for (let i = 0; i < cloud.count; i++) {
        const off = i * 3;
        const x = pos[off];
        const y = pos[off + 1];
        const z = pos[off + 2];

        const cw = m3 * x + m7 * y + m11 * z + m15;
        if (cw <= 0.001) continue;
        const invW = 1 / cw;
        const ndcX = (m0 * x + m4 * y + m8 * z + m12) * invW;
        if (ndcX < -1.06 || ndcX > 1.06) continue;
        const ndcY = (m1 * x + m5 * y + m9 * z + m13) * invW;
        if (ndcY < -1.06 || ndcY > 1.06) continue;

        const sx = (ndcX + 1) * halfW;
        const sy = (1 - ndcY) * halfH;
        const dx = sx - localX;
        const dy = sy - localY;
        const dSq = dx * dx + dy * dy;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIdx = i;
        }
      }
      return bestIdx;
    },
    [cloud, width, height],
  );

  // -------------------------------------------------------------------------
  // Automatic 2D Canvas rotatable azimuth fallback when WebGL is unavailable
  // -------------------------------------------------------------------------
  const drawFallback2D = useCallback(() => {
    if (!useFallback2D || !cloud || width <= 0 || height <= 0) return;
    const canvas = fallbackCanvasRef.current;
    if (!canvas) return;
    const targetW = Math.max(1, Math.round(width * dpr));
    const targetH = Math.max(1, Math.round(height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#05070D";
    ctx.fillRect(0, 0, width, height);

    const { yaw, pitch, zoom } = fbCamRef.current;
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);

    const cxScreen = width * 0.5;
    const cyScreen = height * 0.5;
    const scale = Math.min(width, height) * 0.22 * zoom;
    const pos = cloud.positions;

    // Subtle axes cross
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cxScreen - scale * 1.4, cyScreen);
    ctx.lineTo(cxScreen + scale * 1.4, cyScreen);
    ctx.moveTo(cxScreen, cyScreen - scale * 1.4);
    ctx.lineTo(cxScreen, cyScreen + scale * 1.4);
    ctx.stroke();

    for (let i = 0; i < cloud.count; i++) {
      const off = i * 3;
      const x = pos[off];
      const y = pos[off + 1];
      const z = pos[off + 2];

      const rx = x * cy - z * sy;
      const rz1 = x * sy + z * cy;
      const ry = y * cp - rz1 * sp;
      const rz = y * sp + rz1 * cp;

      const persp = 6.2 / Math.max(1.2, 6.2 - rz);
      const sx = cxScreen + rx * scale * persp;
      const py = cyScreen - ry * scale * persp;

      let rgb: RgbTuple;
      if (colorMode === "morphology") {
        rgb = getMorphologyRgb(cloud.morphId[i]);
      } else if (colorMode === "redshift") {
        rgb = sampleRedshiftRgb(cloud.zTrue[i], 0, 0.45);
      } else {
        rgb = sampleAnomalyRgb(cloud.anomaly[i], 0, 1);
      }
      const r = Math.max(1.4, (cloud.anomaly[i] >= 0.7 ? 3.1 : 2.1) * persp);
      ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.84)`;
      ctx.fillRect(sx - r * 0.5, py - r * 0.5, r, r);
    }

    const drawReticle = (idx: number, color: string, rad: number) => {
      const off = idx * 3;
      const x = pos[off];
      const y = pos[off + 1];
      const z = pos[off + 2];
      const rx = x * cy - z * sy;
      const rz1 = x * sy + z * cy;
      const ry = y * cp - rz1 * sp;
      const rz = y * sp + rz1 * cp;
      const persp = 6.2 / Math.max(1.2, 6.2 - rz);
      const sx = cxScreen + rx * scale * persp;
      const py = cyScreen - ry * scale * persp;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, py, rad, 0, Math.PI * 2);
      ctx.stroke();
    };

    if (hoverIdx >= 0 && hoverIdx < cloud.count) {
      drawReticle(hoverIdx, "#e9edf3", 7);
    }
    if (selectedIdx >= 0 && selectedIdx < cloud.count) {
      drawReticle(selectedIdx, "#22D3EE", 9);
    }
  }, [useFallback2D, cloud, width, height, dpr, colorMode, hoverIdx, selectedIdx]);

  const scheduleFallback = useCallback(() => {
    if (fbRafRef.current) return;
    fbRafRef.current = requestAnimationFrame(() => {
      fbRafRef.current = 0;
      drawFallback2D();
    });
  }, [drawFallback2D]);

  useEffect(() => {
    if (useFallback2D) {
      scheduleFallback();
    }
  }, [useFallback2D, scheduleFallback]);

  useEffect(() => {
    return () => {
      if (fbRafRef.current) {
        cancelAnimationFrame(fbRafRef.current);
        fbRafRef.current = 0;
      }
    };
  }, []);

  const hitTestFallback2D = useCallback(
    (localX: number, localY: number): number => {
      if (!cloud || width <= 0 || height <= 0) return -1;
      const { yaw, pitch, zoom } = fbCamRef.current;
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);
      const cxScreen = width * 0.5;
      const cyScreen = height * 0.5;
      const scale = Math.min(width, height) * 0.22 * zoom;
      const pos = cloud.positions;

      let bestIdx = -1;
      let bestDistSq = PICK_RADIUS_PX * PICK_RADIUS_PX;
      for (let i = 0; i < cloud.count; i++) {
        const off = i * 3;
        const x = pos[off];
        const y = pos[off + 1];
        const z = pos[off + 2];
        const rx = x * cy - z * sy;
        const rz1 = x * sy + z * cy;
        const ry = y * cp - rz1 * sp;
        const rz = y * sp + rz1 * cp;
        const persp = 6.2 / Math.max(1.2, 6.2 - rz);
        const sx = cxScreen + rx * scale * persp;
        const py = cyScreen - ry * scale * persp;
        const dx = sx - localX;
        const dy = py - localY;
        const dSq = dx * dx + dy * dy;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIdx = i;
        }
      }
      return bestIdx;
    },
    [cloud, width, height],
  );

  // Wheel listener for 2D fallback
  useEffect(() => {
    if (!useFallback2D) return;
    const canvas = fallbackCanvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      if (isTouchOrNarrow && orbitLocked) return;
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * 0.0018);
      fbCamRef.current.zoom = Math.min(
        5,
        Math.max(0.55, fbCamRef.current.zoom * factor),
      );
      scheduleFallback();
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [useFallback2D, isTouchOrNarrow, orbitLocked, scheduleFallback]);

  const handleResetCamera = () => {
    if (useFallback2D) {
      fbCamRef.current = { yaw: 0.45, pitch: 0.28, zoom: 1 };
      scheduleFallback();
      return;
    }
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    camera.position.copy(DEFAULT_CAM_POS);
    controls.target.set(0, 0, 0);
    controls.update();
    wakeRef.current();
  };

  // Pointer handlers for WebGL canvas (hover + click pick without stealing drag)
  const onWebGLPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    pointerDownPosRef.current = { x: e.clientX, y: e.clientY };
  };

  const onWebGLPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (draggingRef.current) {
      setHover(null);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    const lx = e.clientX - rect.left;
    const ly = e.clientY - rect.top;
    const idx = hitTestWebGL(lx, ly);
    if (idx >= 0) {
      setHover({ idx, x: lx, y: ly });
    } else if (hover !== null) {
      setHover(null);
    }
  };

  const onWebGLPointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const start = pointerDownPosRef.current;
    pointerDownPosRef.current = null;
    if (!start || !cloud) return;
    if (Math.hypot(e.clientX - start.x, e.clientY - start.y) > 5) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const idx = hitTestWebGL(e.clientX - rect.left, e.clientY - rect.top);
    if (idx >= 0) {
      onSelectObject(cloud.points[idx].obj_id);
    }
  };

  // Pointer handlers for 2D fallback canvas
  const onFbPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (isTouchOrNarrow && orbitLocked) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    fbDragRef.current = {
      active: true,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startYaw: fbCamRef.current.yaw,
      startPitch: fbCamRef.current.pitch,
      moved: false,
    };
  };

  const onFbPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const lx = e.clientX - rect.left;
    const ly = e.clientY - rect.top;
    if (fbDragRef.current.active && fbDragRef.current.pointerId === e.pointerId) {
      const dx = e.clientX - fbDragRef.current.startX;
      const dy = e.clientY - fbDragRef.current.startY;
      if (Math.hypot(dx, dy) > 4) fbDragRef.current.moved = true;
      fbCamRef.current.yaw = fbDragRef.current.startYaw + dx * 0.008;
      fbCamRef.current.pitch = Math.max(
        -1.35,
        Math.min(1.35, fbDragRef.current.startPitch + dy * 0.008),
      );
      setHover(null);
      scheduleFallback();
      return;
    }
    const idx = hitTestFallback2D(lx, ly);
    if (idx >= 0) {
      setHover({ idx, x: lx, y: ly });
    } else if (hover !== null) {
      setHover(null);
    }
  };

  const onFbPointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const lx = e.clientX - rect.left;
    const ly = e.clientY - rect.top;
    if (fbDragRef.current.active && fbDragRef.current.pointerId === e.pointerId) {
      const wasClick = !fbDragRef.current.moved;
      fbDragRef.current.active = false;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore.
      }
      if (wasClick && cloud) {
        const idx = hitTestFallback2D(lx, ly);
        if (idx >= 0) onSelectObject(cloud.points[idx].obj_id);
      }
      return;
    }
    if (isTouchOrNarrow && orbitLocked && cloud) {
      const idx = hitTestFallback2D(lx, ly);
      if (idx >= 0) onSelectObject(cloud.points[idx].obj_id);
    }
  };

  const tooltipLeft = hover
    ? Math.min(Math.max(8, hover.x + 12), Math.max(8, width - 210))
    : 0;
  const tooltipTop = hover
    ? hover.y > height - 104
      ? Math.max(8, hover.y - 96)
      : hover.y + 12
    : 0;

  return (
    <PanelCard
      title="3D latent universe"
      subtitle={
        umap
          ? `${umap.total.toLocaleString()} galaxies · AstroCLIP UMAP embedding`
          : "Loading 3D embedding..."
      }
      loading={loading && !umap}
      loadingLabel="Loading 3D latent manifold..."
      error={error}
      onRetry={onRetry}
      padded={false}
      className="h-[460px] lg:h-[clamp(500px,62vh,640px)]"
      actions={
        <div className="flex flex-wrap items-center gap-1.5">
          {isTouchOrNarrow ? (
            <button
              type="button"
              onClick={() => setOrbitLocked((v) => !v)}
              aria-pressed={!orbitLocked}
              className="obs-btn !min-h-[30px] !px-2 text-[12px]"
            >
              {orbitLocked ? <Lock size={13} /> : <Unlock size={13} />}
              <span>{orbitLocked ? "Orbit locked" : "Orbit active"}</span>
            </button>
          ) : null}
          <button
            type="button"
            onClick={handleResetCamera}
            aria-label="Reset camera"
            className="obs-btn !min-h-[30px] !px-2.5 text-[12px]"
          >
            <RotateCcw size={13} />
            <span>Reset camera</span>
          </button>
        </div>
      }
    >
      <div className="flex h-full min-h-0 flex-col">
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--obs-border)] px-3.5 py-2">
          <div className="obs-seg" role="group" aria-label="3D point coloring mode">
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

          <div className="flex items-center gap-3 text-[12px] text-[var(--p-muted)]">
            {useFallback2D ? (
              <span>2D projection fallback</span>
            ) : (
              <span>Drag to orbit · scroll to zoom</span>
            )}
          </div>
        </div>

        <div
          ref={containerRef}
          className="relative min-h-0 flex-1 overflow-hidden bg-[var(--obs-void)]"
        >
          {useFallback2D ? (
            <canvas
              ref={fallbackCanvasRef}
              onPointerDown={onFbPointerDown}
              onPointerMove={onFbPointerMove}
              onPointerUp={onFbPointerUp}
              onPointerLeave={() => {
                if (!fbDragRef.current.active) setHover(null);
              }}
              aria-label="Interactive 2D rotatable projection of the galaxy latent universe"
              className={`block h-full w-full ${
                isTouchOrNarrow && orbitLocked
                  ? "cursor-pointer touch-pan-y"
                  : "cursor-grab touch-none active:cursor-grabbing"
              }`}
            />
          ) : (
            <canvas
              ref={webglCanvasRef}
              onPointerDown={onWebGLPointerDown}
              onPointerMove={onWebGLPointerMove}
              onPointerUp={onWebGLPointerUp}
              onPointerLeave={() => setHover(null)}
              aria-label="Interactive WebGL 3D point cloud of the galaxy latent universe"
              className={`block h-full w-full ${
                isTouchOrNarrow && orbitLocked
                  ? "cursor-pointer touch-pan-y"
                  : "cursor-grab touch-none active:cursor-grabbing"
              }`}
            />
          )}

          {hoveredPoint ? (
            <div
              className="pointer-events-none absolute z-10 w-[198px] rounded-[2px] border border-[var(--obs-border-strong)] bg-[rgba(11,15,26,0.94)] px-2.5 py-2 text-[12px] leading-4 text-[var(--p-ink)]"
              style={{ left: tooltipLeft, top: tooltipTop }}
            >
              <div className="telemetry truncate font-medium text-[var(--sci-cyan)]">
                {hoveredPoint.obj_id}
              </div>
              <div className="mt-0.5 flex items-center gap-1.5 text-[var(--p-muted)]">
                <span
                  aria-hidden="true"
                  className="inline-block h-2 w-2 shrink-0 rounded-full"
                  style={{
                    backgroundColor: getMorphologyColor(hoveredPoint.morphology_id),
                  }}
                />
                <span className="truncate">{hoveredPoint.morphology_label}</span>
              </div>
              <div className="telemetry mt-1 flex items-center justify-between text-[11px]">
                <span className="text-[var(--p-muted)]">
                  z {fmtFixed(hoveredPoint.z_true, 4)}
                </span>
                <span className="text-[var(--p-ink)]">
                  a {fmtFixed(hoveredPoint.anomaly_score, 3)}
                </span>
              </div>
            </div>
          ) : null}

          {selectedPoint ? (
            <div className="absolute bottom-3 left-3 z-10 flex max-w-[calc(100%-24px)] items-center gap-2.5 rounded-[2px] border border-[var(--obs-border-strong)] bg-[rgba(11,15,26,0.90)] p-2 backdrop-blur-sm">
              <img
                src={resolveImageSrc(selectedPoint.cutout_raw_url)}
                alt={`Cutout for ${selectedPoint.obj_id}`}
                className="h-12 w-12 shrink-0 rounded-[2px] border border-[var(--obs-border)] bg-[var(--obs-void)] object-cover"
              />
              <div className="min-w-0">
                <div className="telemetry truncate text-[12px] font-medium text-[var(--sci-cyan)]">
                  {selectedPoint.obj_id}
                </div>
                <div className="truncate text-[12px] text-[var(--p-ink)]">
                  {selectedPoint.morphology_label}
                </div>
                <div className="telemetry text-[11px] text-[var(--p-muted)]">
                  z {fmtFixed(selectedPoint.z_true, 4)} · anomaly{" "}
                  {fmtFixed(selectedPoint.anomaly_score, 3)}
                </div>
                <Link
                  href={`/app/sky?obj=${encodeURIComponent(selectedPoint.obj_id)}`}
                  className="mt-0.5 inline-flex items-center gap-1 text-[12px] font-medium text-[var(--p-accent)] transition-colors duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] hover:text-[#86ccff]"
                >
                  <span>Inspect in Sky Explorer</span>
                  <ArrowUpRight size={12} />
                </Link>
              </div>
            </div>
          ) : null}
        </div>

        <div className="flex shrink-0 items-center justify-between gap-3 border-t border-[var(--obs-border)] px-3.5 py-1.5 text-[12px] text-[var(--p-muted)]">
          {colorMode === "morphology" ? (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--morph-0)]" />
                Disturbed / Merging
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
        </div>
      </div>
    </PanelCard>
  );
}
