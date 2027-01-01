import { Suspense } from "react";
import { UniverseWorkspace } from "@/components/universe/UniverseWorkspace";

export default function UniversePage() {
  return (
    <Suspense
      fallback={
        <div
          role="status"
          className="flex min-h-[calc(100vh-var(--obs-header-h))] items-center justify-center text-[13px] text-[var(--p-muted)]"
        >
          Loading Latent Universe...
        </div>
      }
    >
      <UniverseWorkspace />
    </Suspense>
  );
}
