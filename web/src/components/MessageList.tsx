import { useLayoutEffect, useRef } from "react";

import { MessageItem } from "./MessageItem";
import type { ChatMessage, Scheme } from "../lib/types";

interface MessageListProps {
  messages: ChatMessage[];
  schemes: Scheme[];
  onRetry(): void;
  onSchemePick(displayName: string): void;
}

export function MessageList({
  messages,
  schemes,
  onRetry,
  onSchemePick,
}: MessageListProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);

  useLayoutEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    if (messages.at(-1)?.role === "user") stickToBottom.current = true;
    if (stickToBottom.current) container.scrollTop = container.scrollHeight;
  }, [messages]);

  return (
    <div
      ref={containerRef}
      role="log"
      aria-label="Conversation"
      aria-live="polite"
      onScroll={(event) => {
        const element = event.currentTarget;
        stickToBottom.current =
          element.scrollHeight - element.scrollTop - element.clientHeight < 96;
      }}
      className="h-full overflow-y-auto overscroll-contain"
    >
      <div className="mx-auto w-full max-w-content px-4 py-6 sm:py-8">
        {messages.map((message) => (
          <MessageItem
            key={message.id}
            message={message}
            schemes={schemes}
            onRetry={onRetry}
            onSchemePick={onSchemePick}
          />
        ))}
      </div>
    </div>
  );
}
