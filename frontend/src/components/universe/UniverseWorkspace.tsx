"use client";

import { useCallback, useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { AnomalyStrip } from "@/components/universe/AnomalyStrip";
import { CrossModalSearchPanel } from "@/components/universe/CrossModalSearchPanel";
import { useApiQuery } from "@/hooks/useApiQuery";
import { useQuerySync } from "@/hooks/useQuerySync";
import { getUniverseUmap } from "@/lib/api";

const LatentUniverse3D = dynamic(
  () =>
    import("@/components/universe/LatentUniverse3D").then(
      (mod) => mod.LatentUniverse3D,
    ),
  {
    ssr: false,
    loading: () => (
      <section className="obs-panel flex h-[460px] flex-col items-center justify-center text-[13px] text-[var(--p-muted)] lg:h-[clamp(500px,62vh,640px)]">
        Initializing 3D latent universe...
      </section>
    ),
  },
);

export function UniverseWorkspace() {
  const { getParam, setParam } = useQuerySync();
  const urlObjId = getParam("obj");

  const [selectedObjId, setSelectedObjId] = useState<string | null>(
    urlObjId || null,
  );

  useEffect(() => {
    if (urlObjId && urlObjId !== selectedObjId) {
      setSelectedObjId(urlObjId);
    }
  }, [urlObjId, selectedObjId]);

  const umapQuery = useApiQuery(
    (signal) => getUniverseUmap(5000, { signal }),
    [],
  );

  useEffect(() => {
    if (
      !selectedObjId &&
      umapQuery.data &&
      umapQuery.data.points.length > 0
    ) {
      const firstId = umapQuery.data.points[0].obj_id;
      setSelectedObjId(firstId);
      setParam("obj", firstId, { replace: true });
    }
  }, [selectedObjId, umapQuery.data, setParam]);

  const handleSelectObject = useCallback(
    (objId: string) => {
      setSelectedObjId(objId);
      setParam("obj", objId, { replace: true });
    },
    [setParam],
  );

  return (
    <div className="flex min-h-[calc(100vh-var(--obs-header-h))] flex-col gap-3 p-2 sm:p-3">
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <LatentUniverse3D
          umap={umapQuery.data}
          loading={umapQuery.loading}
          error={umapQuery.error?.message ?? null}
          onRetry={umapQuery.reload}
          selectedObjId={selectedObjId}
          onSelectObject={handleSelectObject}
        />
        <CrossModalSearchPanel
          queryObjId={selectedObjId}
          onSelectObject={handleSelectObject}
        />
      </div>

      <AnomalyStrip
        selectedObjId={selectedObjId}
        onLocateIn3D={handleSelectObject}
      />
    </div>
  );
}
