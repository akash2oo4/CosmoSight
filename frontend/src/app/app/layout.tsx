import { Suspense, type ReactNode } from "react";
import { ObservatoryShell } from "@/components/shell/ObservatoryShell";

export default function ObservatoryAppLayout({
  children,
}: {
  children: ReactNode;
}) {
  return (
    <ObservatoryShell>
      <Suspense fallback={null}>{children}</Suspense>
    </ObservatoryShell>
  );
}
