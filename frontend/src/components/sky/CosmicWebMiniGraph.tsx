"use client";

import { useMemo, useState } from "react";
import { PanelCard } from "@/components/shell/PanelCard";
import { fmtFixed, fmtPct } from "@/lib/astroPhysics";
import { getMorphologyColor, lerpRgb, hexToRgb, rgbToCss } from "@/lib/colormaps";
import type { CosmicWebDetail, CosmicWebNode } from "@/lib/types";

export interface CosmicWebMiniGraphProps {
  cosmicWeb: CosmicWebDetail | null | undefined;
  isUploadMode?: boolean;
  nearestObjId?: string | null;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  onSelectObject: (objId: string) => void;
}

const SVG_W = 320;
const SVG_H = 190;
const CX = 160;
const CY = 95;
const MAX_RX = 118;
const MAX_RY = 68;

const COLOR_LOW = hexToRgb("#334155");
const COLOR_MID = hexToRgb("#5AB9FC");
const COLOR_HIGH = hexToRgb("#22D3EE");

function edgeStroke(normWeight: number): string {
  if (normWeight <= 0.5) {
    return rgbToCss(lerpRgb(COLOR_LOW, COLOR_MID, normWeight * 2));
  }
  return rgbToCss(lerpRgb(COLOR_MID, COLOR_HIGH, (normWeight - 0.5) * 2));
}

export function CosmicWebMiniGraph({
  cosmicWeb,
  isUploadMode = false,
  nearestObjId = null,
  loading = false,
  error = null,
  onRetry,
  onSelectObject,
}: CosmicWebMiniGraphProps) {
  const [hoveredNode, setHoveredNode] = useState<CosmicWebNode | null>(null);

  const layout = useMemo(() => {
    if (!cosmicWeb || cosmicWeb.nodes.length === 0) {
      return { nodes: [], edges: [], maxExtentArcmin: 1 };
    }

    // Center node + up to 10 neighbors
    const center = cosmicWeb.nodes.find((n) => n.is_center) ?? cosmicWeb.nodes[0];
    const neighbors = cosmicWeb.nodes
      .filter((n) => n.obj_id !== center.obj_id)
      .slice(0, 10);
    const visibleNodes = [center, ...neighbors];

    let maxExtent = 0.5;
    for (const n of neighbors) {
      const dist = Math.hypot(n.delta_ra_arcmin, n.delta_dec_arcmin);
      if (dist > maxExtent) maxExtent = dist;
    }

    const posScale = Math.min(MAX_RX / maxExtent, MAX_RY / maxExtent);
    const posMap = new Map<string, { x: number; y: number; node: CosmicWebNode }>();

    const placed = visibleNodes.map((node) => {
      const x = node.is_center ? CX : CX + node.delta_ra_arcmin * posScale;
      const y = node.is_center ? CY : CY - node.delta_dec_arcmin * posScale;
      posMap.set(node.obj_id, { x, y, node });
      return { node, x, y };
    });

    let maxWeight = 0.001;
    for (const e of cosmicWeb.edges) {
      if (e.gatv2_attn_weight > maxWeight) maxWeight = e.gatv2_attn_weight;
    }

    const placedEdges = cosmicWeb.edges
      .map((edge) => {
        const src = posMap.get(edge.src_obj_id);
        const dst = posMap.get(edge.dst_obj_id);
        if (!src || !dst) return null;
        const norm = Math.max(0, Math.min(1, edge.gatv2_attn_weight / maxWeight));
        return { edge, src, dst, norm };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);

    return {
      nodes: placed,
      edges: placedEdges,
      maxExtentArcmin: maxExtent,
    };
  }, [cosmicWeb]);

  return (
    <PanelCard
      title="Cosmic web neighborhood"
      subtitle={
        isUploadMode
          ? "Catalog coordinates unavailable"
          : cosmicWeb
            ? `${Math.max(0, layout.nodes.length - 1)} neighbors · GATv2 attention edges`
            : "Local sky graph"
      }
      loading={!isUploadMode && loading && !cosmicWeb}
      loadingLabel="Loading neighborhood..."
      error={!isUploadMode ? error : null}
      onRetry={onRetry}
      padded={false}
      className="shrink-0"
    >
      {isUploadMode ? (
        <div className="flex min-h-[168px] flex-col items-center justify-center gap-3 px-4 py-5 text-center">
          <p className="max-w-[260px] text-[13px] leading-5 text-[var(--p-muted)]">
            Sky coordinates required for 3D cosmic-web neighborhood
          </p>
          {nearestObjId ? (
            <button
              type="button"
              onClick={() => onSelectObject(nearestObjId)}
              className="obs-btn obs-btn--primary"
            >
              Jump to nearest catalog match
            </button>
          ) : null}
        </div>
      ) : cosmicWeb && layout.nodes.length > 0 ? (
        <div className="flex flex-col">
          <div className="relative bg-[var(--obs-void)] px-2 pt-1">
            <svg
              viewBox={`0 0 ${SVG_W} ${SVG_H}`}
              className="mx-auto block h-auto max-h-[168px] w-full"
              role="img"
              aria-label="Cosmic web neighbor graph centered on the selected galaxy"
            >
              {/* Concentric angular distance guides */}
              <circle
                cx={CX}
                cy={CY}
                r={36}
                fill="none"
                stroke="rgba(148, 163, 184, 0.10)"
                strokeDasharray="2 3"
              />
              <circle
                cx={CX}
                cy={CY}
                r={68}
                fill="none"
                stroke="rgba(148, 163, 184, 0.10)"
                strokeDasharray="2 3"
              />
              <text
                x={SVG_W - 8}
                y={14}
                textAnchor="end"
                fill="#8891a1"
                fontSize="9"
                fontFamily="JetBrains Mono, ui-monospace, monospace"
              >
                R = {fmtFixed(layout.maxExtentArcmin, 1)}&apos;
              </text>

              {/* Edges weighted by GATv2 attention */}
              {layout.edges.map(({ edge, src, dst, norm }, idx) => (
                <line
                  key={`${edge.src_obj_id}-${edge.dst_obj_id}-${idx}`}
                  x1={src.x}
                  y1={src.y}
                  x2={dst.x}
                  y2={dst.y}
                  stroke={edgeStroke(norm)}
                  strokeWidth={0.8 + norm * 2.4}
                  strokeOpacity={0.22 + norm * 0.72}
                />
              ))}

              {/* Nodes */}
              {layout.nodes.map(({ node, x, y }) => {
                const fill = getMorphologyColor(node.morphology_id);
                const r = node.is_center ? 7 : 4.8;
                const isHovered = hoveredNode?.obj_id === node.obj_id;
                return (
                  <g
                    key={node.obj_id}
                    role={node.is_center ? undefined : "button"}
                    tabIndex={node.is_center ? undefined : 0}
                    aria-label={
                      node.is_center
                        ? `Selected galaxy ${node.obj_id}`
                        : `Select neighbor ${node.obj_id}, z ${fmtFixed(node.z_true, 3)}`
                    }
                    className={node.is_center ? "" : "cursor-pointer outline-none"}
                    onMouseEnter={() => setHoveredNode(node)}
                    onMouseLeave={() => setHoveredNode(null)}
                    onClick={() => {
                      if (!node.is_center) onSelectObject(node.obj_id);
                    }}
                    onKeyDown={(e) => {
                      if (
                        !node.is_center &&
                        (e.key === "Enter" || e.key === " ")
                      ) {
                        e.preventDefault();
                        onSelectObject(node.obj_id);
                      }
                    }}
                  >
                    <circle cx={x} cy={y} r={11} fill="transparent" />
                    {node.is_center ? (
                      <circle
                        cx={x}
                        cy={y}
                        r={r + 3.5}
                        fill="none"
                        stroke="#22D3EE"
                        strokeWidth={1.5}
                      />
                    ) : isHovered ? (
                      <circle
                        cx={x}
                        cy={y}
                        r={r + 3}
                        fill="none"
                        stroke="#e9edf3"
                        strokeWidth={1.2}
                      />
                    ) : null}
                    <circle
                      cx={x}
                      cy={y}
                      r={r}
                      fill={fill}
                      stroke="#05070D"
                      strokeWidth={1}
                    />
                  </g>
                );
              })}
            </svg>

            {hoveredNode ? (
              <div className="pointer-events-none absolute top-2 left-2 rounded-[2px] border border-[var(--obs-border-strong)] bg-[rgba(11,15,26,0.92)] px-2 py-1 text-[11px]">
                <div className="telemetry text-[var(--sci-cyan)]">
                  {hoveredNode.obj_id}
                </div>
                <div className="telemetry text-[var(--p-muted)]">
                  z {fmtFixed(hoveredNode.z_true, 4)} · env{" "}
                  {fmtPct(hoveredNode.gnn_env_prob, 0, true)}
                </div>
              </div>
            ) : null}
          </div>

          <div className="grid grid-cols-2 gap-x-3 gap-y-1 border-t border-[var(--obs-border)] px-3 py-2 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[var(--p-muted)]">GNN env</span>
              <span className="telemetry text-[var(--sci-cyan)]">
                {fmtPct(cosmicWeb.gnn_env_prob, 1, true)}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-[var(--p-muted)]">Node-MLP</span>
              <span className="telemetry text-[var(--p-ink)]">
                {fmtPct(cosmicWeb.mlp_env_prob, 1, true)}
              </span>
            </div>
            {cosmicWeb.dn4000 !== null ? (
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--p-muted)]">DN4000</span>
                <span className="telemetry text-[var(--p-ink)]">
                  {fmtFixed(cosmicWeb.dn4000, 2)}
                </span>
              </div>
            ) : null}
            {cosmicWeb.ew_halpha_a !== null ? (
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--p-muted)]">EW(Hα)</span>
                <span className="telemetry text-[var(--p-ink)]">
                  {fmtFixed(cosmicWeb.ew_halpha_a, 1)} A
                </span>
              </div>
            ) : null}
          </div>
        </div>
      ) : (
        <div className="flex min-h-[120px] items-center justify-center px-4 text-[13px] text-[var(--p-muted)]">
          No local cosmic-web neighbors available.
        </div>
      )}
    </PanelCard>
  );
}
