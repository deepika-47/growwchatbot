import { ExternalLink } from "lucide-react";

import { OFFICIAL_URL, type Citation } from "../lib/types";

export function CitationChip({ citation }: { citation: Citation }) {
  const href = /^https?:\/\//i.test(citation.url) ? citation.url : OFFICIAL_URL;

  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={`Open source: ${citation.title}`}
      className="mt-3 inline-flex max-w-full items-center gap-2 rounded-card border border-line px-3 py-2 text-sm text-ink transition-colors hover:border-groww hover:bg-groww-soft"
    >
      <ExternalLink aria-hidden="true" className="h-4 w-4 shrink-0 text-groww" />
      <span className="truncate">{citation.title}</span>
    </a>
  );
}
