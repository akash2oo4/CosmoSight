import { Suspense } from "react";
import { ResearchWorkspace } from "@/components/research/ResearchWorkspace";

export default function ResearchPage() {
  return (
    <Suspense
      fallback={
        <div
          role="status"
          className="flex min-h-[calc(100vh-var(--obs-header-h))] items-center justify-center p-6 text-[13px] text-[var(--p-muted)]"
        >
          Loading DL Research Lab benchmarks...
        </div>
      }
    >
      <ResearchWorkspace />
    </Suspense>
  );
}
