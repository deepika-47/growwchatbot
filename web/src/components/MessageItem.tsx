import { Check, Copy, ThumbsUp } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { CitationChip } from "./CitationChip";
import { RefusalCard } from "./RefusalCard";
import { TypingDots } from "./TypingDots";
import {
  FALLBACK_SCHEMES,
  OFFICIAL_URL,
  inferKind,
  type ChatMessage,
  type Scheme,
} from "../lib/types";

interface MessageItemProps {
  message: ChatMessage;
  schemes: Scheme[];
  onRetry(): void;
  onSchemePick(displayName: string): void;
}

function Linkified({ text }: { text: string }) {
  const parts = text.split(/(https?:\/\/[^\s]+)/g);
  return (
    <>
      {parts.map((part, index) =>
        /^https?:\/\//i.test(part) ? (
          <a
            key={index}
            href={part}
            target="_blank"
            rel="noopener noreferrer"
            className="text-groww-dark underline decoration-groww/40 underline-offset-2"
          >
            {part}
          </a>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </>
  );
}

function Body({ text }: { text: string }): ReactNode {
  return <span className="whitespace-pre-wrap break-words">{Linkified({ text })}</span>;
}

export function MessageItem({
  message,
  schemes,
  onRetry,
  onSchemePick,
}: MessageItemProps) {
  const [copied, setCopied] = useState(false);
  const [helpful, setHelpful] = useState(false);
  const kind = inferKind(message);
  const chips = schemes.length > 0 ? schemes : FALLBACK_SCHEMES;

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1600);
    return () => window.clearTimeout(timer);
  }, [copied]);

  if (message.role === "user") {
    return (
      <div className="flex justify-end py-3">
        <div className="max-w-[80%] whitespace-pre-wrap break-words rounded-2xl bg-surface px-4 py-2.5 text-[15px] leading-[1.6] text-ink">
          {message.text}
        </div>
      </div>
    );
  }

  const body = <Body text={message.text} />;

  return (
    <div
      className="min-h-[3.5rem] py-3"
      aria-live="polite"
      aria-busy={message.streaming === true}
    >
      {kind === "refusal" ? (
        <div className="mb-2 inline-flex items-center gap-1.5 rounded-full bg-groww-soft px-2.5 py-0.5 text-xs font-medium text-groww-dark">
          <span aria-hidden="true">●</span> Facts-only
        </div>
      ) : null}

      {kind === "refusal" ? (
        <RefusalCard>{body}</RefusalCard>
      ) : kind === "pii_blocked" ? (
        <RefusalCard tone="amber" label="Private information">
          {body}
        </RefusalCard>
      ) : kind === "not_found" ? (
        <RefusalCard label="Not found">{body}</RefusalCard>
      ) : kind === "error" ? (
        <RefusalCard
          label="Connection issue"
          actions={
            <div className="flex flex-wrap items-center gap-4 text-sm">
              <button
                type="button"
                onClick={onRetry}
                className="rounded-lg bg-groww px-3 py-1.5 font-medium text-white hover:bg-groww-dark"
              >
                Retry
              </button>
              <a
                href={OFFICIAL_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-groww-dark underline decoration-groww/40 underline-offset-2"
              >
                Open the official page
              </a>
            </div>
          }
        >
          {body}
        </RefusalCard>
      ) : (
        <>
          {message.streaming && !message.text ? (
            <TypingDots />
          ) : (
            <p className="text-[15px] leading-[1.65] text-ink sm:text-base">{body}</p>
          )}

          {kind === "clarification" && !message.streaming ? (
            <div className="mt-4 flex flex-wrap gap-2" aria-label="Choose a scheme">
              {chips.map((scheme) => (
                <button
                  key={scheme.scheme_id}
                  type="button"
                  onClick={() => onSchemePick(scheme.display_name)}
                  title={scheme.display_name}
                  className="rounded-full border border-line px-3 py-1.5 text-sm text-ink transition-colors hover:border-groww hover:bg-groww-soft"
                >
                  {scheme.short_name}
                </button>
              ))}
            </div>
          ) : null}

          {message.citation && kind === "answer" && !message.streaming ? (
            <CitationChip citation={message.citation} />
          ) : null}

          {message.lastUpdated && kind === "answer" && !message.streaming ? (
            <p className="mt-2 text-xs text-muted">
              Last updated from sources: {message.lastUpdated}
            </p>
          ) : null}

          {!message.streaming && message.text && kind === "answer" ? (
            <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-muted">
              <button
                type="button"
                onClick={async () => {
                  try {
                    await navigator.clipboard.writeText(message.text);
                    setCopied(true);
                  } catch {
                    setCopied(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-md hover:text-ink"
                aria-label={copied ? "Copied answer" : "Copy answer"}
              >
                {copied ? (
                  <Check aria-hidden="true" className="h-3.5 w-3.5" />
                ) : (
                  <Copy aria-hidden="true" className="h-3.5 w-3.5" />
                )}
                {copied ? "Copied" : "Copy"}
              </button>
              <button
                type="button"
                onClick={() => setHelpful((value) => !value)}
                aria-pressed={helpful}
                className="inline-flex items-center gap-1.5 rounded-md hover:text-ink"
              >
                <ThumbsUp aria-hidden="true" className="h-3.5 w-3.5" />
                {helpful ? "Thanks for the feedback" : "Was this helpful?"}
              </button>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}
