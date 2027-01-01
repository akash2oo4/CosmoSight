"use client";

import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react";
import { PanelCard } from "@/components/shell/PanelCard";
import type {
  GNNLeaderboardEntry,
  SequenceLeaderboardEntry,
  VisionLeaderboardEntry,
} from "@/lib/types";
import { fmtFixed, fmtMs, fmtSigned } from "@/lib/astroPhysics";

type TableTab = "all" | "vision" | "sequence" | "gnn";
type GnnRegimeFilter = "all" | "full_test" | "interior_core" | "photometric_ablation";
type SortDir = "asc" | "desc";

interface SortState<K extends string> {
  key: K;
  dir: SortDir;
}

const REGIME_LABELS: Record<string, string> = {
  full_test: "Full test",
  interior_core: "Interior core",
  photometric_ablation: "Photometric ablation",
};

const PARADIGM_LABELS: Record<string, string> = {
  classic_ml: "Classic ML",
  cnn: "CNN",
  vit: "ViT",
  ssl_vit: "SSL ViT",
  cnn1d: "1D CNN",
  transformer: "Transformer",
};

function compareValues(a: string | number, b: string | number, dir: SortDir): number {
  const factor = dir === "asc" ? 1 : -1;
  if (typeof a === "string" && typeof b === "string") {
    return a.localeCompare(b) * factor;
  }
  const na = Number(a);
  const nb = Number(b);
  if (!Number.isFinite(na) && !Number.isFinite(nb)) return 0;
  if (!Number.isFinite(na)) return 1;
  if (!Number.isFinite(nb)) return -1;
  return (na - nb) * factor;
}

function SortHeaderButton<K extends string>({
  label,
  colKey,
  sort,
  align = "right",
  onToggle,
}: {
  label: string;
  colKey: K;
  sort: SortState<K>;
  align?: "left" | "right";
  onToggle: (key: K) => void;
}) {
  const active = sort.key === colKey;
  return (
    <th
      scope="col"
      aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}
      className={`whitespace-nowrap px-3 py-2 font-medium text-[var(--p-muted)] ${
        align === "left" ? "text-left" : "text-right"
      }`}
    >
      <button
        type="button"
        onClick={() => onToggle(colKey)}
        className={`inline-flex items-center gap-1 text-[12px] font-medium transition-[color] duration-[140ms] ease-[var(--ease-out)] hover:text-[var(--p-ink)] ${
          active ? "text-[var(--p-ink)]" : "text-[var(--p-muted)]"
        }`}
      >
        <span>{label}</span>
        {active ? (
          sort.dir === "asc" ? (
            <ArrowUp className="h-3 w-3 shrink-0 text-[var(--p-accent)]" aria-hidden="true" />
          ) : (
            <ArrowDown className="h-3 w-3 shrink-0 text-[var(--p-accent)]" aria-hidden="true" />
          )
        ) : (
          <ArrowUpDown className="h-3 w-3 shrink-0 opacity-45" aria-hidden="true" />
        )}
      </button>
    </th>
  );
}

export interface AblationLeaderboardsProps {
  vision: VisionLeaderboardEntry[];
  sequence: SequenceLeaderboardEntry[];
  gnn: GNNLeaderboardEntry[];
}

export function AblationLeaderboards({
  vision,
  sequence,
  gnn,
}: AblationLeaderboardsProps) {
  const [tab, setTab] = useState<TableTab>("all");
  const [gnnRegime, setGnnRegime] = useState<GnnRegimeFilter>("all");

  const [visionSort, setVisionSort] = useState<SortState<keyof VisionLeaderboardEntry>>({
    key: "macro_f1",
    dir: "desc",
  });
  const [seqSort, setSeqSort] = useState<SortState<keyof SequenceLeaderboardEntry>>({
    key: "pr_auc",
    dir: "desc",
  });
  const [gnnSort, setGnnSort] = useState<SortState<keyof GNNLeaderboardEntry>>({
    key: "auroc",
    dir: "desc",
  });

  const toggleVisionSort = (key: keyof VisionLeaderboardEntry) => {
    setVisionSort((prev) =>
      prev.key === key
        ? { key, dir: prev.dir === "desc" ? "asc" : "desc" }
        : { key, dir: key === "ece" || key === "model" ? "asc" : "desc" },
    );
  };

  const toggleSeqSort = (key: keyof SequenceLeaderboardEntry) => {
    setSeqSort((prev) =>
      prev.key === key
        ? { key, dir: prev.dir === "desc" ? "asc" : "desc" }
        : { key, dir: key === "cpu_latency_ms" || key === "model" ? "asc" : "desc" },
    );
  };

  const toggleGnnSort = (key: keyof GNNLeaderboardEntry) => {
    setGnnSort((prev) =>
      prev.key === key
        ? { key, dir: prev.dir === "desc" ? "asc" : "desc" }
        : { key, dir: key === "model" || key === "regime" ? "asc" : "desc" },
    );
  };

  const visionBaseline = useMemo(
    () => vision.find((r) => r.paradigm === "classic_ml") ?? null,
    [vision],
  );

  const visionBestMacroF1 = useMemo(() => {
    if (vision.length === 0) return -Infinity;
    return Math.max(...vision.map((r) => r.macro_f1));
  }, [vision]);

  const sortedVision = useMemo(() => {
    return [...vision].sort((a, b) => {
      const av = a[visionSort.key];
      const bv = b[visionSort.key];
      return compareValues(
        typeof av === "boolean" ? (av ? 1 : 0) : av,
        typeof bv === "boolean" ? (bv ? 1 : 0) : bv,
        visionSort.dir,
      );
    });
  }, [vision, visionSort]);

  const seqBaseline = useMemo(
    () => sequence.find((r) => r.paradigm === "classic_ml") ?? null,
    [sequence],
  );

  const sortedSequence = useMemo(() => {
    return [...sequence].sort((a, b) =>
      compareValues(a[seqSort.key], b[seqSort.key], seqSort.dir),
    );
  }, [sequence, seqSort]);

  const gnnBaselineByRegime = useMemo(() => {
    const map = new Map<string, GNNLeaderboardEntry>();
    for (const row of gnn) {
      if (row.model.toLowerCase().includes("mlp")) {
        map.set(row.regime, row);
      }
    }
    return map;
  }, [gnn]);

  const filteredGnn = useMemo(() => {
    const base =
      gnnRegime === "all" ? gnn : gnn.filter((row) => row.regime === gnnRegime);
    return [...base].sort((a, b) =>
      compareValues(a[gnnSort.key], b[gnnSort.key], gnnSort.dir),
    );
  }, [gnn, gnnRegime, gnnSort]);

  const showVision = tab === "all" || tab === "vision";
  const showSequence = tab === "all" || tab === "sequence";
  const showGnn = tab === "all" || tab === "gnn";

  const tabControl = (
    <div role="tablist" aria-label="Leaderboard task selector" className="obs-seg flex-wrap">
      {(
        [
          { id: "all", label: "All tasks" },
          { id: "vision", label: "Vision (GZ10)" },
          { id: "sequence", label: "Sequence (TESS)" },
          { id: "gnn", label: "Cosmic web (GNN)" },
        ] as const
      ).map((item) => (
        <button
          key={item.id}
          type="button"
          role="tab"
          aria-selected={tab === item.id}
          onClick={() => setTab(item.id)}
          className="obs-seg__btn text-[12px]"
        >
          {item.label}
        </button>
      ))}
    </div>
  );

  return (
    <PanelCard
      title="Ablation leaderboards"
      subtitle="Click any column header to sort; deltas are computed live against each task baseline"
      titleSize="md"
      padded={false}
      className="col-span-12"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--obs-border)] bg-[var(--obs-surface)] px-3.5 py-2">
        {tabControl}
      </div>
      <div className="divide-y divide-[var(--obs-border)]">
        {showVision ? (
          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline justify-between gap-2 bg-[var(--obs-void)] px-3.5 py-2">
              <h3 className="text-[13px] font-medium text-[var(--p-ink)]">
                Vision morphology (Galaxy10 DECaLS)
              </h3>
              <p className="text-[12px] text-[var(--p-muted)]">
                Top Macro-F1 and serving ONNX checkpoint compared against classic ML baseline
              </p>
            </div>
            <div className="w-full overflow-x-auto">
              <table className="w-full border-collapse text-[13px]">
                <thead>
                  <tr className="border-y border-[var(--obs-border)] bg-[var(--obs-surface)]">
                    <SortHeaderButton
                      label="Model"
                      colKey="model"
                      sort={visionSort}
                      align="left"
                      onToggle={toggleVisionSort}
                    />
                    <SortHeaderButton
                      label="Paradigm"
                      colKey="paradigm"
                      sort={visionSort}
                      align="left"
                      onToggle={toggleVisionSort}
                    />
                    <SortHeaderButton
                      label="Params (M)"
                      colKey="params_m"
                      sort={visionSort}
                      onToggle={toggleVisionSort}
                    />
                    <SortHeaderButton
                      label="Macro-F1"
                      colKey="macro_f1"
                      sort={visionSort}
                      onToggle={toggleVisionSort}
                    />
                    <th scope="col" className="whitespace-nowrap px-3 py-2 text-right text-[12px] font-medium text-[var(--p-muted)]">
                      Δ vs baseline
                    </th>
                    <SortHeaderButton
                      label="Top-1 acc"
                      colKey="top1_acc"
                      sort={visionSort}
                      onToggle={toggleVisionSort}
                    />
                    <SortHeaderButton
                      label="Merger PR-AUC"
                      colKey="merger_pr_auc"
                      sort={visionSort}
                      onToggle={toggleVisionSort}
                    />
                    <SortHeaderButton
                      label="ECE"
                      colKey="ece"
                      sort={visionSort}
                      onToggle={toggleVisionSort}
                    />
                    <SortHeaderButton
                      label="Img/s"
                      colKey="throughput_img_s"
                      sort={visionSort}
                      onToggle={toggleVisionSort}
                    />
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--obs-border)]">
                  {sortedVision.map((row) => {
                    const isBest =
                      Number.isFinite(visionBestMacroF1) &&
                      row.macro_f1 === visionBestMacroF1;
                    const isBase = visionBaseline?.model === row.model;
                    const deltaF1 =
                      visionBaseline && !isBase
                        ? row.macro_f1 - visionBaseline.macro_f1
                        : null;

                    return (
                      <tr
                        key={row.model}
                        className={`transition-[background-color] duration-[140ms] ease-[var(--ease-out)] hover:bg-[var(--obs-elevated)] ${
                          isBest
                            ? "bg-[rgba(90,185,252,0.06)]"
                            : row.is_serving
                              ? "bg-[rgba(34,211,238,0.05)]"
                              : ""
                        }`}
                      >
                        <td
                          className={`whitespace-nowrap border-l-2 px-3 py-2 ${
                            isBest
                              ? "border-l-[var(--p-accent)]"
                              : row.is_serving
                                ? "border-l-[var(--sci-cyan)]"
                                : "border-l-transparent"
                          }`}
                        >
                          <div className="flex items-baseline gap-2">
                            <span className="font-medium text-[var(--p-ink)]">
                              {row.model}
                            </span>
                            {isBest ? (
                              <span className="text-[11px] text-[var(--p-accent)]">
                                Best
                              </span>
                            ) : null}
                            {row.is_serving ? (
                              <span className="text-[11px] text-[var(--sci-cyan)]">
                                Serving ONNX
                              </span>
                            ) : null}
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 text-[var(--p-muted)]">
                          {PARADIGM_LABELS[row.paradigm] ?? row.paradigm}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                          {row.params_m > 0 ? fmtFixed(row.params_m, 2) : "n/a"}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right font-medium text-[var(--p-ink)]">
                          {fmtFixed(row.macro_f1, 4)}
                        </td>
                        <td
                          className="telemetry whitespace-nowrap px-3 py-2 text-right"
                          style={{
                            color:
                              deltaF1 === null
                                ? "var(--p-muted)"
                                : deltaF1 >= 0
                                  ? "#34D399"
                                  : "#FB7185",
                          }}
                        >
                          {isBase ? "ref" : deltaF1 !== null ? fmtSigned(deltaF1, 4) : "n/a"}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.top1_acc, 4)}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.merger_pr_auc, 4)}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.ece, 4)}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                          {Math.round(row.throughput_img_s).toLocaleString()}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}

        {showSequence ? (
          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline justify-between gap-2 bg-[var(--obs-void)] px-3.5 py-2">
              <h3 className="text-[13px] font-medium text-[var(--p-ink)]">
                Sequence transit classification (TESS)
              </h3>
              <p className="text-[12px] text-[var(--p-muted)]">
                Neural serving ONNX CPU latencies appear in the quantization benchmark section below
              </p>
            </div>
            <div className="w-full overflow-x-auto">
              <table className="w-full border-collapse text-[13px]">
                <thead>
                  <tr className="border-y border-[var(--obs-border)] bg-[var(--obs-surface)]">
                    <SortHeaderButton
                      label="Model"
                      colKey="model"
                      sort={seqSort}
                      align="left"
                      onToggle={toggleSeqSort}
                    />
                    <SortHeaderButton
                      label="Paradigm"
                      colKey="paradigm"
                      sort={seqSort}
                      align="left"
                      onToggle={toggleSeqSort}
                    />
                    <SortHeaderButton
                      label="Params (M)"
                      colKey="params_m"
                      sort={seqSort}
                      onToggle={toggleSeqSort}
                    />
                    <SortHeaderButton
                      label="PR-AUC"
                      colKey="pr_auc"
                      sort={seqSort}
                      onToggle={toggleSeqSort}
                    />
                    <th scope="col" className="whitespace-nowrap px-3 py-2 text-right text-[12px] font-medium text-[var(--p-muted)]">
                      Δ vs baseline
                    </th>
                    <SortHeaderButton
                      label="ROC-AUC"
                      colKey="roc_auc"
                      sort={seqSort}
                      onToggle={toggleSeqSort}
                    />
                    <SortHeaderButton
                      label="Recall@1% FPR"
                      colKey="recall_at_1pct_fpr"
                      sort={seqSort}
                      onToggle={toggleSeqSort}
                    />
                    <SortHeaderButton
                      label="Macro-F1"
                      colKey="macro_f1"
                      sort={seqSort}
                      onToggle={toggleSeqSort}
                    />
                    <SortHeaderButton
                      label="CPU latency"
                      colKey="cpu_latency_ms"
                      sort={seqSort}
                      onToggle={toggleSeqSort}
                    />
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--obs-border)]">
                  {sortedSequence.map((row) => {
                    const isBase = seqBaseline?.model === row.model;
                    const deltaPr =
                      seqBaseline && !isBase ? row.pr_auc - seqBaseline.pr_auc : null;
                    return (
                      <tr
                        key={row.model}
                        className="transition-[background-color] duration-[140ms] ease-[var(--ease-out)] hover:bg-[var(--obs-elevated)]"
                      >
                        <td className="whitespace-nowrap px-3 py-2 font-medium text-[var(--p-ink)]">
                          {row.model}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 text-[var(--p-muted)]">
                          {PARADIGM_LABELS[row.paradigm] ?? row.paradigm}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                          {row.params_m > 0 ? fmtFixed(row.params_m, 2) : "n/a"}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right font-medium text-[var(--p-ink)]">
                          {fmtFixed(row.pr_auc, 4)}
                        </td>
                        <td
                          className="telemetry whitespace-nowrap px-3 py-2 text-right"
                          style={{
                            color:
                              deltaPr === null
                                ? "var(--p-muted)"
                                : deltaPr >= 0
                                  ? "#34D399"
                                  : "#FB7185",
                          }}
                        >
                          {isBase ? "ref" : deltaPr !== null ? fmtSigned(deltaPr, 4) : "n/a"}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.roc_auc, 4)}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.recall_at_1pct_fpr, 4)}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.macro_f1, 4)}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                          {row.cpu_latency_ms > 0 ? fmtMs(row.cpu_latency_ms, 3) : "see ONNX"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}

        {showGnn ? (
          <div className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-2 bg-[var(--obs-void)] px-3.5 py-2">
              <div className="min-w-0">
                <h3 className="text-[13px] font-medium text-[var(--p-ink)]">
                  Cosmic web graph neural networks
                </h3>
                <p className="text-[12px] text-[var(--p-muted)]">
                  Deltas compare each graph model against the Isolated Node-MLP within the same evaluation regime
                </p>
              </div>
              <div
                role="group"
                aria-label="Filter GNN evaluation regime"
                className="obs-seg flex-wrap"
              >
                {(
                  [
                    { id: "all", label: "All" },
                    { id: "full_test", label: "Full test" },
                    { id: "interior_core", label: "Interior core" },
                    { id: "photometric_ablation", label: "Photometric ablation" },
                  ] as const
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    aria-pressed={gnnRegime === item.id}
                    onClick={() => setGnnRegime(item.id)}
                    className="obs-seg__btn text-[12px]"
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="w-full overflow-x-auto">
              <table className="w-full border-collapse text-[13px]">
                <thead>
                  <tr className="border-y border-[var(--obs-border)] bg-[var(--obs-surface)]">
                    <SortHeaderButton
                      label="Model"
                      colKey="model"
                      sort={gnnSort}
                      align="left"
                      onToggle={toggleGnnSort}
                    />
                    <SortHeaderButton
                      label="Regime"
                      colKey="regime"
                      sort={gnnSort}
                      align="left"
                      onToggle={toggleGnnSort}
                    />
                    <SortHeaderButton
                      label="Params (M)"
                      colKey="params_m"
                      sort={gnnSort}
                      onToggle={toggleGnnSort}
                    />
                    <SortHeaderButton
                      label="AUROC"
                      colKey="auroc"
                      sort={gnnSort}
                      onToggle={toggleGnnSort}
                    />
                    <th scope="col" className="whitespace-nowrap px-3 py-2 text-right text-[12px] font-medium text-[var(--p-muted)]">
                      Δ AUROC
                    </th>
                    <SortHeaderButton
                      label="PR-AUC"
                      colKey="pr_auc"
                      sort={gnnSort}
                      onToggle={toggleGnnSort}
                    />
                    <th scope="col" className="whitespace-nowrap px-3 py-2 text-right text-[12px] font-medium text-[var(--p-muted)]">
                      Δ PR-AUC
                    </th>
                    <SortHeaderButton
                      label="F1"
                      colKey="f1"
                      sort={gnnSort}
                      onToggle={toggleGnnSort}
                    />
                    <th scope="col" className="whitespace-nowrap px-3 py-2 text-right text-[12px] font-medium text-[var(--p-muted)]">
                      Δ F1
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--obs-border)]">
                  {filteredGnn.map((row) => {
                    const baseline = gnnBaselineByRegime.get(row.regime) ?? null;
                    const isBase = baseline?.model === row.model;
                    const dAuroc =
                      baseline && !isBase ? row.auroc - baseline.auroc : null;
                    const dPr =
                      baseline && !isBase ? row.pr_auc - baseline.pr_auc : null;
                    const dF1 = baseline && !isBase ? row.f1 - baseline.f1 : null;

                    const deltaColor = (d: number | null) =>
                      d === null
                        ? "var(--p-muted)"
                        : d > 0
                          ? "#34D399"
                          : d < 0
                            ? "#FB7185"
                            : "var(--p-muted)";

                    return (
                      <tr
                        key={`${row.model}-${row.regime}`}
                        className="transition-[background-color] duration-[140ms] ease-[var(--ease-out)] hover:bg-[var(--obs-elevated)]"
                      >
                        <td className="whitespace-nowrap px-3 py-2 font-medium text-[var(--p-ink)]">
                          {row.model}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 text-[var(--p-muted)]">
                          {REGIME_LABELS[row.regime] ?? row.regime}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-muted)]">
                          {fmtFixed(row.params_m, 3)}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.auroc, 4)}
                        </td>
                        <td
                          className="telemetry whitespace-nowrap px-3 py-2 text-right"
                          style={{ color: deltaColor(dAuroc) }}
                        >
                          {isBase ? "ref" : dAuroc !== null ? fmtSigned(dAuroc, 4) : "n/a"}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.pr_auc, 4)}
                        </td>
                        <td
                          className="telemetry whitespace-nowrap px-3 py-2 text-right"
                          style={{ color: deltaColor(dPr) }}
                        >
                          {isBase ? "ref" : dPr !== null ? fmtSigned(dPr, 4) : "n/a"}
                        </td>
                        <td className="telemetry whitespace-nowrap px-3 py-2 text-right text-[var(--p-ink)]">
                          {fmtFixed(row.f1, 4)}
                        </td>
                        <td
                          className="telemetry whitespace-nowrap px-3 py-2 text-right"
                          style={{ color: deltaColor(dF1) }}
                        >
                          {isBase ? "ref" : dF1 !== null ? fmtSigned(dF1, 4) : "n/a"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}
      </div>
    </PanelCard>
  );
}
