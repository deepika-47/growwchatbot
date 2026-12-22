import { useEffect, useState } from "react";

export function TypingDots() {
  const [showLabel, setShowLabel] = useState(false);

  useEffect(() => {
    const timer = window.setTimeout(() => setShowLabel(true), 800);
    return () => window.clearTimeout(timer);
  }, []);

  return (
    <div className="flex min-h-[1.5rem] items-center gap-2 text-sm text-muted">
      <span className="flex items-center gap-1" aria-hidden="true">
        <span className="typing-dot h-1.5 w-1.5 rounded-full bg-muted" />
        <span className="typing-dot h-1.5 w-1.5 rounded-full bg-muted" />
        <span className="typing-dot h-1.5 w-1.5 rounded-full bg-muted" />
      </span>
      {showLabel ? <span>Searching official pages…</span> : null}
    </div>
  );
}
