import { useCallback, useEffect, useRef, useState } from "react";

import { ChatView } from "./components/ChatView";
import { ApiError, getHealth, getSchemes, streamChat } from "./lib/api";
import {
  createSessionId,
  FALLBACK_SCHEMES,
  OFFICIAL_URL,
  PII_USER_REDACTION,
  stringValue,
  type ChatMessage,
  type SSEEvent,
  type Scheme,
  type StreamError,
} from "./lib/types";

function nextId(prefix: string): string {
  const suffix =
    typeof crypto !== "undefined" && "randomUUID" in crypto
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  return `${prefix}-${suffix}`;
}

function errorCopy(code: string): string {
  if (code === "RATE_LIMITED") {
    return "Too many requests. Try again in a moment.";
  }
  if (code === "INDEX_NOT_READY") {
    return "The source index is still loading. Try again in a moment.";
  }
  if (code === "PII_BLOCKED") {
    return "I can't accept personal or account information. Please ask without PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.";
  }
  return `I couldn't reach the source right now. Try again, or open the official page: ${OFFICIAL_URL}`;
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [schemes, setSchemes] = useState<Scheme[]>(FALLBACK_SCHEMES);
  const [streaming, setStreaming] = useState(false);
  const [offline, setOffline] = useState(false);

  const sessionIdRef = useRef(createSessionId());
  const lastQuestionRef = useRef("");
  const abortRef = useRef<AbortController | null>(null);

  const patchAssistant = useCallback(
    (id: string, patch: (message: ChatMessage) => ChatMessage) => {
      setMessages((previous) =>
        previous.map((message) => (message.id === id ? patch(message) : message)),
      );
    },
    [],
  );

  const checkHealth = useCallback(async () => {
    try {
      const health = await getHealth();
      setOffline(!health.index_loaded);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    void checkHealth();
    const timer = window.setInterval(() => void checkHealth(), 30_000);
    return () => window.clearInterval(timer);
  }, [checkHealth]);

  useEffect(() => {
    let active = true;
    void getSchemes()
      .then((payload) => {
        if (active && payload.schemes.length > 0) setSchemes(payload.schemes);
      })
      .catch(() => {
        // The bundled five-scheme list keeps chips available when offline.
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const send = useCallback(
    async (question: string) => {
      const message = question.trim();
      if (!message || streaming || offline || message.length > 500) return;

      lastQuestionRef.current = message;
      const userId = nextId("user");
      const assistantId = nextId("assistant");
      setMessages((previous) => [
        ...previous,
        { id: userId, role: "user", text: message },
        { id: assistantId, role: "assistant", text: "", streaming: true },
      ]);
      setStreaming(true);

      const markError = (code: string, retryable: boolean) => {
        patchAssistant(assistantId, (current) => ({
          ...current,
          kind: "error",
          text: errorCopy(code),
          streaming: false,
          citation: null,
          lastUpdated: null,
          error: { code, retryable } satisfies StreamError,
        }));
        if (code === "PII_BLOCKED") {
          setMessages((previous) =>
            previous.map((item) =>
              item.id === userId ? { ...item, text: PII_USER_REDACTION } : item,
            ),
          );
        }
      };

      const handleEvent = (event: SSEEvent) => {
        switch (event.name) {
          case "meta": {
            const intent = stringValue(event.data.intent);
            const schemeId = stringValue(event.data.scheme_id) ?? null;
            patchAssistant(assistantId, (current) => ({
              ...current,
              intent,
              schemeId,
            }));
            if (intent === "pii_blocked") {
              setMessages((previous) =>
                previous.map((item) =>
                  item.id === userId ? { ...item, text: PII_USER_REDACTION } : item,
                ),
              );
            }
            break;
          }
          case "token": {
            // Preserve whitespace: streamed tokens may end with a space.
            const token = typeof event.data.t === "string" ? event.data.t : "";
            if (!token) break;
            patchAssistant(assistantId, (current) => ({
              ...current,
              text: current.text + token,
            }));
            break;
          }
          case "citation": {
            const title = stringValue(event.data.title);
            const url = stringValue(event.data.url);
            if (!title || !url) break;
            patchAssistant(assistantId, (current) => ({
              ...current,
              citation: { title, url },
            }));
            break;
          }
          case "footer": {
            const lastUpdated = stringValue(event.data.last_updated);
            if (!lastUpdated) break;
            patchAssistant(assistantId, (current) => ({ ...current, lastUpdated }));
            break;
          }
          case "replace": {
            const answer = stringValue(event.data.answer);
            if (!answer) break;
            patchAssistant(assistantId, (current) => ({
              ...current,
              text: answer,
              replaced: true,
            }));
            break;
          }
          case "done": {
            patchAssistant(assistantId, (current) => ({
              ...current,
              streaming: false,
              validator: stringValue(event.data.validator),
            }));
            break;
          }
          case "error": {
            markError(
              stringValue(event.data.code) ?? "INTERNAL",
              event.data.retryable === true,
            );
            break;
          }
        }
      };

      const controller = new AbortController();
      abortRef.current = controller;
      try {
        await streamChat(
          { message, session_id: sessionIdRef.current },
          { onEvent: handleEvent },
          controller.signal,
        );
      } catch (error) {
        if (error instanceof Error && error.name === "AbortError") return;
        markError(
          error instanceof ApiError ? error.code : "INTERNAL",
          error instanceof ApiError ? error.retryable : false,
        );
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
          setStreaming(false);
        }
      }
    },
    [offline, patchAssistant, streaming],
  );

  const retry = useCallback(() => {
    void send(lastQuestionRef.current);
  }, [send]);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    sessionIdRef.current = createSessionId();
    lastQuestionRef.current = "";
    setMessages([]);
    setStreaming(false);
  }, []);

  const pickScheme = useCallback(
    (displayName: string) => {
      void send(`What is the exit load on ${displayName}?`);
    },
    [send],
  );

  return (
    <div className="flex h-dvh min-h-0 flex-col bg-white text-ink">
      <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center border-b border-line bg-white/95 backdrop-blur">
        <div className="mx-auto flex w-full max-w-content items-center justify-between gap-3 px-4">
          <div className="flex min-w-0 items-center gap-2">
            <span
              aria-hidden="true"
              className="h-2.5 w-2.5 shrink-0 rounded-full bg-groww"
            />
            <span className="truncate text-sm font-semibold tracking-tight">
              Groww <span className="font-normal text-muted">MF FAQ Assistant</span>
            </span>
            <span className="hidden rounded-full border border-groww/25 bg-groww-soft px-2 py-0.5 text-[11px] font-medium text-groww-dark sm:inline">
              Facts-only
            </span>
          </div>
          <button
            type="button"
            onClick={newChat}
            className="shrink-0 rounded-lg border border-line px-3 py-1.5 text-sm font-medium text-ink hover:border-groww hover:text-groww-dark"
          >
            New chat
          </button>
        </div>
      </header>

      <ChatView
        messages={messages}
        schemes={schemes}
        streaming={streaming}
        offline={offline}
        onSend={(question) => void send(question)}
        onRetry={retry}
        onRetryConnection={() => void checkHealth()}
        onSchemePick={pickScheme}
      />
    </div>
  );
}
