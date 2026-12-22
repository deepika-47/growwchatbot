import type { SSEEvent, SSEEventName } from "./types";

const EVENT_NAMES: readonly SSEEventName[] = [
  "meta",
  "token",
  "citation",
  "footer",
  "replace",
  "done",
  "error",
];

const KNOWN_EVENTS = new Set<string>(EVENT_NAMES);

export function parseFrame(raw: string): SSEEvent | null {
  const lines = raw.split(/\r?\n/);
  let name = "";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      name = line.slice("event:".length).trim();
      continue;
    }
    if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).replace(/^ /, ""));
    }
  }

  if (!KNOWN_EVENTS.has(name) || dataLines.length === 0) return null;
  const data: unknown = JSON.parse(dataLines.join("\n"));
  if (typeof data !== "object" || data === null || Array.isArray(data)) {
    throw new Error("SSE data must be a JSON object.");
  }
  return { name: name as SSEEventName, data: data as Record<string, unknown> };
}

/** Reads SSE frames across arbitrary chunk boundaries and a final unterminated frame. */
export async function* frames(res: Response): AsyncGenerator<SSEEvent> {
  if (!res.body) throw new Error("The stream response has no body.");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;

    buf += decoder.decode(value, { stream: true });
    buf = buf.replace(/\r\n/g, "\n");
    if (buf.endsWith("\r")) buf = buf.slice(0, -1);

    const parts = buf.split("\n\n");
    buf = parts.pop() ?? "";
    for (const part of parts) {
      const event = parseFrame(part);
      if (event) yield event;
    }
  }

  buf += decoder.decode();
  if (buf.trim()) {
    const event = parseFrame(buf);
    if (event) yield event;
  }
}
