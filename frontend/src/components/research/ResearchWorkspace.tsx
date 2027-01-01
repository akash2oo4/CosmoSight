"use client";

import { getResearchBenchmarks } from "@/lib/api";
import { useApiQuery } from "@/hooks/useApiQuery";
import { PanelCard } from "@/components/shell/PanelCard";
import { fmtFixed } from "@/lib/astroPhysics";
import { AblationLeaderboards } from "./AblationLeaderboards";
import { SSLEfficiencyChart } from "./SSLEfficiencyChart";
import { CalibrationAndRedshiftCharts } from "./CalibrationAndRedshiftCharts";
import { ONNXBenchmarkCard } from "./ONNXBenchmarkCard";

function formatSplitCounts(counts: Record<string, number>): string {
  const train = counts.train;
  const val = counts.val;
  const test = counts.test;
  const parts: string[] = [];
  if (Number.isFinite(train)) parts.push(train.toLocaleString());
  if (Number.isFinite(val)) parts.push(val.toLocaleString());
  if (Number.isFinite(test)) parts.push(test.toLocaleString());
  return parts.length > 0 ? parts.join(" / ") : "n/a";
}

function formatUtcTimestamp(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

export function ResearchWorkspace() {
  const query = useApiQuery(
    (signal) => getResearchBenchmarks({ signal }),
    [],
  );

  if (query.loading && !query.data) {
    return (
      <div className="mx-auto max-w-[1440px] px-4 py-4">
        <PanelCard
          title="Research benchmarks"
          loading
          loadingLabel="Loading live evaluation metrics from /api/research/benchmarks..."
        >
          <div className="h-[220px]" />
        </PanelCard>
      </div>
    );
  }

  if (query.error || !query.data) {
    return (
      <div className="mx-auto max-w-[1440px] px-4 py-4">
        <PanelCard
          title="Research benchmarks"
          error={query.error?.message ?? "Unable to load research benchmarks."}
          onRetry={query.reload}
        >
          <div />
        </PanelCard>
      </div>
    );
  }

  const data = query.data;
  const ds = data.datasets;
  const skyClean = ds.sky_leakage_overlap_count === 0;
  const starClean = ds.star_leakage_overlap_count === 0;

  return (
    <main className="mx-auto grid w-full max-w-[1440px] grid-cols-12 gap-4 px-4 py-4">
      {/* 1. Top audit strip */}
      <PanelCard
        title="Dataset split and leakage audit"
        subtitle={`Schema ${data.schema_version} · Generated ${formatUtcTimestamp(data.generated_at_utc)}`}
        titleSize="md"
        padded={false}
        className="col-span-12"
      >
        <div className="grid grid-cols-2 divide-x divide-y divide-[var(--obs-border)] sm:grid-cols-4 xl:grid-cols-7 xl:divide-y-0">
          <div className="px-3.5 py-3">
            <p className="text-[12px] text-[var(--p-muted)]">HEALPix grid</p>
            <p className="telemetry mt-1 text-[14px] font-medium text-[var(--p-ink)]">
              Order {ds.healpix_order} · N{ds.healpix_nside}
            </p>
          </div>
          <div className="px-3.5 py-3">
            <p className="text-[12px] text-[var(--p-muted)]">Min boundary gap</p>
            <p className="telemetry mt-1 text-[14px] font-medium text-[var(--p-ink)]">
              {fmtFixed(ds.min_boundary_gap_deg, 2)}°
            </p>
          </div>
          <div className="px-3.5 py-3">
            <p className="text-[12px] text-[var(--p-muted)]">Sky overlap</p>
            <p
              className="telemetry mt-1 text-[14px] font-medium"
              style={{ color: skyClean ? "#34D399" : "#FB7185" }}
            >
              {ds.sky_leakage_overlap_count}
            </p>
          </div>
          <div className="px-3.5 py-3">
            <p className="text-[12px] text-[var(--p-muted)]">Star-ID overlap</p>
            <p
              className="telemetry mt-1 text-[14px] font-medium"
              style={{ color: starClean ? "#34D399" : "#FB7185" }}
            >
              {ds.star_leakage_overlap_count}
            </p>
          </div>
          <div className="px-3.5 py-3">
            <p className="text-[12px] text-[var(--p-muted)]">MMU train / val / test</p>
            <p className="telemetry mt-1 text-[13px] font-medium text-[var(--p-ink)]">
              {formatSplitCounts(ds.mmu_counts)}
            </p>
          </div>
          <div className="px-3.5 py-3">
            <p className="text-[12px] text-[var(--p-muted)]">GZ10 train / val / test</p>
            <p className="telemetry mt-1 text-[13px] font-medium text-[var(--p-ink)]">
              {formatSplitCounts(ds.gz10_counts)}
            </p>
          </div>
          <div className="px-3.5 py-3">
            <p className="text-[12px] text-[var(--p-muted)]">TESS train / val / test</p>
            <p className="telemetry mt-1 text-[13px] font-medium text-[var(--p-ink)]">
              {formatSplitCounts(ds.tess_counts)}
            </p>
            {Number.isFinite(ds.tess_counts.unique_stars) ? (
              <p className="telemetry mt-0.5 text-[11px] text-[var(--p-muted)]">
                {ds.tess_counts.unique_stars.toLocaleString()} unique stars
              </p>
            ) : null}
          </div>
        </div>
      </PanelCard>

      {/* 2. Ablation leaderboards */}
      <AblationLeaderboards
        vision={data.vision_leaderboard}
        sequence={data.sequence_leaderboard}
        gnn={data.gnn_leaderboard}
      />

      {/* 3. SSL label efficiency & generative/anomaly summary */}
      <SSLEfficiencyChart
        ssl={data.ssl_label_efficiency}
        generative={data.generative_anomaly}
      />

      {/* 4. Posterior PIT calibration & AstroCLIP redshift scatter */}
      <CalibrationAndRedshiftCharts
        mdn={data.uncertainty_mdn}
        astroclip={data.astroclip}
      />

      {/* 5. ONNX serving latency & quantization */}
      <ONNXBenchmarkCard entries={data.onnx_quantization} />
    </main>
  );
}
