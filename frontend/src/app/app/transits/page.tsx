import { Suspense } from "react";
import { TransitsWorkspace } from "@/components/transits/TransitsWorkspace";

export default function TransitsPage() {
  return (
    <Suspense
      fallback={
        <div
          role="status"
          className="flex min-h-[calc(100vh-var(--obs-header-h))] items-center justify-center p-6 text-[13px] text-[var(--p-muted)]"
        >
          Loading Exoplanet Transits workspace...
        </div>
      }
    >
      <TransitsWorkspace />
    </Suspense>
  );
}
