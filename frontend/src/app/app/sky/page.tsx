import { Suspense } from "react";
import { SkyWorkspace } from "@/components/sky/SkyWorkspace";

export default function SkyExplorerPage() {
  return (
    <Suspense
      fallback={
        <div
          role="status"
          className="flex min-h-[calc(100vh-var(--obs-header-h))] items-center justify-center text-[13px] text-[var(--p-muted)]"
        >
          Loading Sky Explorer...
        </div>
      }
    >
      <SkyWorkspace />
    </Suspense>
  );
}
