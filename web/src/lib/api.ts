import { frames } from "./sse";
import type { Health, Scheme, SSEEvent, Source } from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  readonly code: string;
  readonly retryable: boolean;
  readonly status: number;

  constructor(
    message: string,
    code: string,
    retryable: boolean,
    status: number,
  ) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.retryable = retryable;
    this.status = status;
  }
}

async function requestJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) {
    throw new ApiError(
      "The service is unavailable.",
      "SERVICE_UNAVAILABLE",
      true,
      response.status,
    );
  }
  return (await response.json()) as T;
}

export function getHealth(signal?: AbortSignal): Promise<Health> {
  return requestJson<Health>("/api/health", signal);
}

export function getSchemes(signal?: AbortSignal): Promise<{ schemes: Scheme[] }> {
  return requestJson<{ schemes: Scheme[] }>("/api/schemes", signal);
}

export function getSources(signal?: AbortSignal): Promise<{ sources: Source[] }> {
  return requestJson<{ sources: Source[] }>("/api/sources", signal);
}

export interface ChatRequest {
  message: string;
  session_id?: string;
}

export interface StreamHandlers {
  onEvent(event: SSEEvent): void;
}

export async function streamChat(
  payload: ChatRequest,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    let code = "INTERNAL";
    let message = "I couldn't reach the source right now.";
    let retryable = false;
    try {
      const body = (await response.json()) as Record<string, unknown>;
      if (typeof body.code === "string") code = body.code;
      if (typeof body.message === "string") message = body.message;
      retryable = body.retryable === true;
    } catch {
      // A non-JSON error still gets a fixed, non-sensitive message.
    }
    throw new ApiError(message, code, retryable, response.status);
  }

  for await (const event of frames(response)) {
    handlers.onEvent(event);
  }
}
