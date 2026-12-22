import { RefreshCw, WifiOff } from "lucide-react";

import { Composer } from "./Composer";
import { DisclaimerBar } from "./DisclaimerBar";
import { MessageList } from "./MessageList";
import { WelcomeState } from "./WelcomeState";
import type { ChatMessage, Scheme } from "../lib/types";

interface ChatViewProps {
  messages: ChatMessage[];
  schemes: Scheme[];
  streaming: boolean;
  offline: boolean;
  onSend(message: string): void;
  onRetry(): void;
  onRetryConnection(): void;
  onSchemePick(displayName: string): void;
}

export function ChatView({
  messages,
  schemes,
  streaming,
  offline,
  onSend,
  onRetry,
  onRetryConnection,
  onSchemePick,
}: ChatViewProps) {
  return (
    <>
      <main className="min-h-0 flex-1">
        {messages.length === 0 ? (
          <div className="h-full overflow-y-auto overscroll-contain">
            <div className="mx-auto w-full max-w-content px-4 py-6 sm:py-8">
              <WelcomeState disabled={offline || streaming} onPick={onSend} />
            </div>
          </div>
        ) : (
          <MessageList
            messages={messages}
            schemes={schemes}
            onRetry={onRetry}
            onSchemePick={onSchemePick}
          />
        )}
      </main>

      <footer className="sticky bottom-0 z-10 shrink-0 border-t border-line bg-white/95 pb-[env(safe-area-inset-bottom)] backdrop-blur">
        <div className="mx-auto w-full max-w-content px-4 pb-3 pt-3">
          {offline ? (
            <div
              role="status"
              className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-card border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900"
            >
              <span className="inline-flex items-center gap-2">
                <WifiOff aria-hidden="true" className="h-4 w-4" />
                The assistant is offline. Retry to reconnect.
              </span>
              <button
                type="button"
                onClick={onRetryConnection}
                className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-white px-2.5 py-1 font-medium text-amber-900 hover:bg-amber-100"
              >
                <RefreshCw aria-hidden="true" className="h-3.5 w-3.5" />
                Retry connection
              </button>
            </div>
          ) : null}
          <Composer disabled={offline || streaming} onSend={onSend} />
          <DisclaimerBar />
        </div>
      </footer>
    </>
  );
}
