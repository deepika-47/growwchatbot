export type MessageKind =
  | "answer"
  | "refusal"
  | "clarification"
  | "pii_blocked"
  | "not_found"
  | "error";

export type SSEEventName =
  | "meta"
  | "token"
  | "citation"
  | "footer"
  | "replace"
  | "done"
  | "error";

export interface Citation {
  title: string;
  url: string;
}

export interface Scheme {
  scheme_id: string;
  display_name: string;
  short_name: string;
  category: string;
  page_type: "amc" | "scheme";
  url: string;
  aliases: string[];
}

export interface Source {
  url: string;
  title: string;
  scheme_id: string;
}

export interface Health {
  status: string;
  index_loaded: boolean;
  chunks: number;
  model: string;
  llm: string;
  prompt_version: string;
  uptime_s: number;
  version: string;
}

export interface SSEEvent {
  name: SSEEventName;
  data: Record<string, unknown>;
}

export interface StreamError {
  code: string;
  retryable: boolean;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  intent?: string;
  schemeId?: string | null;
  kind?: MessageKind;
  citation?: Citation | null;
  lastUpdated?: string | null;
  streaming?: boolean;
  replaced?: boolean;
  validator?: string;
  error?: StreamError;
}

export const OFFICIAL_URL = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds";
export const SEBI_URL = "https://investor.sebi.gov.in/";
export const PII_USER_REDACTION = "Personal information removed from this demo chat.";
export const MAX_MESSAGE_CHARS = 500;

export const EXAMPLE_QUESTIONS = [
  "What is the exit load on HDFC Flexi Cap Fund?",
  "What is the lock-in period for HDFC ELSS Tax Saver Fund?",
  "What is the minimum SIP for HDFC Mid Cap Fund?",
];

export const FALLBACK_SCHEMES: Scheme[] = [
  {
    scheme_id: "hdfc-large-cap",
    display_name: "HDFC Large Cap Fund - Direct Growth",
    short_name: "Large Cap",
    category: "large_cap",
    page_type: "scheme",
    url: "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    aliases: [],
  },
  {
    scheme_id: "hdfc-flexi-cap",
    display_name: "HDFC Flexi Cap Fund - Direct Plan Growth",
    short_name: "Flexi Cap",
    category: "flexi_cap",
    page_type: "scheme",
    url: "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
    aliases: [],
  },
  {
    scheme_id: "hdfc-elss",
    display_name: "HDFC ELSS Tax Saver Fund - Direct Plan Growth",
    short_name: "ELSS",
    category: "elss",
    page_type: "scheme",
    url: "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
    aliases: [],
  },
  {
    scheme_id: "hdfc-mid-cap",
    display_name: "HDFC Mid Cap Fund - Direct Growth",
    short_name: "Mid Cap",
    category: "mid_cap",
    page_type: "scheme",
    url: "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    aliases: [],
  },
  {
    scheme_id: "amc-hdfc",
    display_name: "HDFC Mutual Fund",
    short_name: "HDFC MF",
    category: "amc",
    page_type: "amc",
    url: OFFICIAL_URL,
    aliases: [],
  },
];

export function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

export function inferKind(
  message: Pick<ChatMessage, "kind" | "intent" | "text" | "citation">,
): MessageKind {
  if (message.kind) return message.kind;

  const intent = message.intent?.toLowerCase() ?? "";
  const text = message.text.toLowerCase();
  const url = message.citation?.url ?? "";

  if (intent === "pii_blocked" || text.includes("can't accept personal")) {
    return "pii_blocked";
  }
  if (intent === "clarify" || intent === "clarification") {
    return "clarification";
  }
  if (
    intent === "advice" ||
    intent === "performance" ||
    intent === "out_of_scope" ||
    url.includes("investor.sebi.gov.in") ||
    text.includes("can't recommend") ||
    text.includes("don't provide return comparisons") ||
    text.includes("i answer factual questions about hdfc")
  ) {
    return "refusal";
  }
  if (text.includes("isn't in my current sources")) {
    return "not_found";
  }
  return "answer";
}

export function createSessionId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `session-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}
