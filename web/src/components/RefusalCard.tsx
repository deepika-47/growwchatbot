import { Info, LockKeyhole } from "lucide-react";
import type { ReactNode } from "react";

interface RefusalCardProps {
  children: ReactNode;
  label?: string;
  tone?: "neutral" | "amber" | "blue";
  actions?: ReactNode;
}

const TONES = {
  neutral: "border-line bg-white",
  amber: "border-amber-200 bg-amber-50",
  blue: "border-sky-200 bg-sky-50",
} as const;

export function RefusalCard({
  children,
  label,
  tone = "neutral",
  actions,
}: RefusalCardProps) {
  const Icon = tone === "amber" ? LockKeyhole : Info;

  return (
    <div className={`rounded-card border p-4 ${TONES[tone]}`}>
      {label ? (
        <p className="mb-2 text-xs font-medium uppercase tracking-wide text-muted">
          {label}
        </p>
      ) : null}
      <div className="flex gap-3">
        <Icon aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-muted" />
        <div className="min-w-0 text-[15px] leading-[1.65] text-ink">{children}</div>
      </div>
      {actions ? <div className="mt-3 pl-7">{actions}</div> : null}
    </div>
  );
}
