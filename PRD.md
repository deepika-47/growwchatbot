# PRD — Groww Mutual Fund FAQ Assistant

**A facts-only RAG assistant for HDFC Mutual Fund schemes, built on official Groww pages.**

| Field | Value |
|---|---|
| Product | Groww MF FAQ Assistant (demo) |
| Version | 1.0 (Draft for build) |
| Date | 2026-11-29 |
| Owner | Project team |
| Platform | Web (desktop + mobile responsive) |
| Status | Ready for implementation |
| Source of truth | This document + the 5 locked source URLs in §5.3 |

---

## 1. Summary

A small, single-purpose chat assistant that answers factual questions about **HDFC Mutual Fund** and **five of its schemes**, using **only five official Groww pages** as its knowledge base. It answers questions about expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and statement downloads. Every answer carries exactly **one source link** and a "Last updated from sources" date.

It refuses investment advice, performance comparisons, and anything outside its corpus. It never accepts or stores personal data.

The build is deliberately transparent about RAG: **Loading → Chunking → Embedding → Retrieval → Generation** are separate, inspectable stages, each shipped as its own implementation phase.

---

## 2. Problem & opportunity

Retail investors comparing mutual fund schemes ask the same narrow factual questions repeatedly. Support and content teams answer them manually, and generic chatbots answer them unreliably because they blend sources, invent numbers, or drift into advice.

**Opportunity:** a tightly scoped, citation-first assistant that is *boringly correct* on a small set of facts. Small corpus, hard guardrails, visible sources. That is more useful to a support team than a broad assistant that is sometimes wrong.

**Why this scope works for a demo:** 5 pages, ~50 chunks, one embedding model, one vector store, one LLM. Every failure is traceable to a specific stage.

---

## 3. Goals and non-goals

### 3.1 Goals

| ID | Goal |
|---|---|
| G1 | Answer factual MF questions for 5 HDFC schemes with **≥95% accuracy** against a golden set |
| G2 | Attach **exactly one** valid source link to **100%** of answers |
| G3 | Refuse advice/opinion/performance questions **100%** of the time, politely |
| G4 | Block and never store PII, with **zero** retention |
| G5 | Make each RAG stage independently runnable and inspectable |
| G6 | Deliver a UI that looks production-grade and Groww-consistent |
| G7 | Keep answers to **≤3 sentences** plus a metadata footer |

### 3.2 Success metrics

| Metric | Target | Measured by |
|---|---|---|
| Factual accuracy (golden set, n=30) | ≥95% | Offline eval harness |
| Citation validity (link is one of the 5 whitelisted URLs) | 100% | Automated validator |
| Citation presence | 100% | Automated validator |
| Advice-refusal correctness (n=10 adversarial) | 100% | Offline eval |
| PII block rate (n=12 patterns) | 100% | Unit tests |
| Unsupported-question fabrication rate | 0% | Offline eval |
| p95 end-to-end latency | ≤4.0s | Load test |
| p95 time-to-first-token | ≤1.5s | Load test |
| Answer body length | ≤3 sentences | Automated validator |

### 3.3 Non-goals

- Not a financial advisor. No recommendations, rankings, or "best fund" answers.
- Not a portfolio tracker. No holdings, no account linking, no login.
- Not a returns calculator. No performance computation or comparison.
- Not a general MF chatbot. Only HDFC Mutual Fund, only the 5 listed pages.
- Not multilingual in v1. English only.
- Not persistent. No chat history stored server-side.

---

## 4. Users & jobs to be done

| User | Job to be done | What success feels like |
|---|---|---|
| **Retail investor comparing schemes** | "What's the exit load and minimum SIP for this fund?" | Gets a one-line answer and a link they can verify in 5 seconds |
| **Support agent** | "Answer this repeat question fast, with a citation I can paste" | Copies answer + link into a ticket without editing |
| **Content / compliance reviewer** | "Prove the assistant isn't giving advice or making claims" | Sees refusals, citations, and a clean audit trail |

**Primary scenario:** a user lands on the page with a specific scheme in mind and a specific fact to check.

---

## 5. Scope

### 5.1 In scope

- One AMC: **HDFC Mutual Fund**
- Five schemes: 1 large cap, 1 flexi cap, 1 ELSS, 1 mid cap, plus the AMC overview page
- Factual Q&A across: expense ratio, exit load, minimum SIP, minimum lumpsum, ELSS lock-in, riskometer, benchmark, scheme category/plan type, AMC-level facts, statement-download guidance
- Single-turn and limited multi-turn (pronoun resolution, max 2 prior turns)
- Citation + freshness footer on every answer
- Advice/PII/out-of-scope refusal paths

### 5.2 Out of scope

- Any page not listed in §5.3
- Crawling, following, or ingesting internal links from those pages
- NAV, AUM, or returns as *stated values* (volatile — see §6.7)
- Comparisons between schemes or against benchmarks
- Tax computation, capital-gains calculation
- User accounts, login, saved chats, analytics on user identity
- Voice input, file upload, image input

### 5.3 Corpus (locked)

| # | Page | Entity | URL | Facts this page must answer |
|---|---|---|---|---|
| 1 | AMC overview | HDFC Mutual Fund | `https://groww.in/mutual-funds/amc/hdfc-mutual-funds` | Fund house profile, AMC-level facts, scheme list, downloads/statements section if present |
| 2 | Large Cap | HDFC Large Cap Fund – Direct Growth | `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth` | Expense ratio, exit load, min SIP, riskometer, benchmark, category |
| 3 | Flexi Cap | HDFC Flexi Cap Fund – Direct Plan Growth | `https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth` | Expense ratio, exit load, min SIP, riskometer, benchmark, category |
| 4 | ELSS | HDFC ELSS Tax Saver Fund – Direct Plan Growth | `https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth` | Expense ratio, exit load, min SIP, **3-year lock-in**, riskometer, benchmark |
| 5 | Mid Cap | HDFC Mid Cap Fund – Direct Growth | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` | Expense ratio, exit load, min SIP, riskometer, benchmark, category |

**Hard rule:** the ingestion job MUST fetch exactly these 5 URLs. It MUST NOT follow links found on them. Every chunk's `source_url` MUST be one of these 5 strings — this is the citation whitelist.

### 5.4 Source rules

1. Public pages only. No logged-in views, no app back-end, no screenshots as sources.
2. No third-party blogs, aggregators, or news as sources.
3. The answer's citation MUST come from the retrieved chunk's metadata, not from the LLM's memory.
4. If a fact is not in the retrieved context, the assistant says so. It does not guess, infer, or use parametric knowledge.

---

## 6. Product requirements

### 6.1 Core conversation flow

```
User message
   │
   ├─► [1] Input guard: PII scan ──────────────► block + PII message
   │
   ├─► [2] Intent classify ──► advice/opinion ──► refuse + education link
   │                       └─► performance ─────► refuse + scheme link
   │                       └─► out of scope ────► redirect message
   │
   ├─► [3] Scheme resolution (from 5 schemes) ──► ambiguous? ask 1 clarifying Q
   │
   ├─► [4] Retrieve (Chroma, filtered) ────────► below threshold? "not in sources" + link
   │
   ├─► [5] Generate (Groq) ─────────────────────► draft answer
   │
   ├─► [6] Output validator ───────────────────► fail? regenerate once → fallback
   │
   └─► Render answer + 1 citation + footer
```

### 6.2 Supported intents

| Intent | Example | Route | Required behavior |
|---|---|---|---|
| Scheme fact lookup | "Expense ratio of HDFC Flexi Cap?" | RAG | Grounded answer, 1 citation |
| Scheme-scoped multi-fact | "Exit load and minimum SIP for ELSS?" | RAG | Answer both, still ≤3 sentences |
| AMC-level fact | "How many schemes does HDFC MF offer?" | RAG (AMC page) | Answer + AMC citation |
| Statement / download help | "How do I download my capital gains statement?" | RAG or link-out | Steps or pointer + citation (see Q1) |
| Scheme clarification | "What's the exit load?" (no scheme named) | Clarify | Ask which of the 5 schemes, in one sentence |
| Advice / opinion | "Should I buy HDFC ELSS?" | Refuse | Facts-only message + SEBI investor education link |
| Performance / comparison | "Which fund gave the best 5Y return?" | Refuse | No performance claims; link to the scheme page |
| PII submission | "My PAN is ABCDE1234F" | Block | PII message; do not echo the value |
| Out of scope | "What's the weather?" | Refuse | One-line redirect to supported topics |
| Greeting | "Hi" | Welcome | Short greeting + 3 example questions |

### 6.3 Answer contract

Every successful answer MUST render as three parts:

1. **Body** — ≤3 sentences, plain language, no bullet lists, no tables.
2. **Citation** — exactly one link, formatted as `Source: <Page title> — groww.in`.
3. **Footer** — `Last updated from sources: YYYY-MM-DD` (the latest `fetched_at` among cited chunks).

The footer is metadata and does **not** count toward the 3-sentence limit.

**Example shape** (values are placeholders and MUST come from retrieved text, never hard-coded):

> The exit load on HDFC Flexi Cap Fund – Direct Plan (Growth) is `{value from source}`.
>
> Source: [HDFC Flexi Cap Fund Direct Plan Growth — groww.in](https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth)
>
> Last updated from sources: 2026-11-29

**Rules**

- MUST NOT open with "Great question", "Sure", "As an AI", or restate the question.
- MUST NOT use hedging that implies advice ("you should", "consider", "it may be wise").
- MUST NOT include a number that does not appear verbatim in the retrieved context.
- MUST NOT cite more than one URL. If two pages are relevant, cite the primary one.
- MUST NOT mention the retrieval process, chunks, embeddings, or the model.

### 6.4 Refusal policy

Refusals are neutral, not apologetic, and always offer a path forward.

**Advice refusal (required template):**

> I can only share factual details from official HDFC Mutual Fund scheme pages, so I can't recommend whether to buy, sell, or hold. You can read SEBI's investor education material here: https://investor.sebi.gov.in/

**Performance refusal:**

> I don't provide return comparisons or performance claims. The scheme's official page has the latest published data: `<scheme page link>`

**Out of scope:**

> I answer factual questions about HDFC Mutual Fund schemes only — for example expense ratio, exit load, minimum SIP, lock-in, riskometer, benchmark, or statement downloads.

**Rules**

- Refusals MUST NOT be styled as errors (no red, no warning icon).
- Refusals MUST NOT include a partial answer to the refused question.
- Refusals MUST NOT be followed by a suggestion of what to buy.
- Educational links MUST be official (SEBI investor education, or the AMC page in the corpus).

### 6.5 PII policy

**Never accept, echo, log, or store:** PAN, Aadhaar, bank/mutual-fund folio or account numbers, OTPs, email addresses, phone numbers, dates of birth, or addresses.

| Stage | Behavior |
|---|---|
| Detection | Regex + lightweight heuristics on the raw user message, before any model call |
| Response | `I can't accept personal or account information. Please ask your question without PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.` |
| Echo | The detected value MUST NOT be repeated back |
| Logging | Log only `{event: "pii_blocked", pattern_type: "pan"}` — never the value |
| Storage | No message persistence anywhere (no DB, no file, no analytics payload) |
| Session | In-memory only; cleared on refresh; server keeps no transcript |

**Patterns to cover (minimum):** PAN (`[A-Z]{5}[0-9]{4}[A-Z]`), Aadhaar (12 digits with optional spacing), 10-digit Indian mobile, email, 6-digit OTP in an OTP context, 9–18 digit account/folio numbers, IFSC.

### 6.6 Clarification & unknown handling

- If no scheme is named and the question is scheme-specific, ask **one** clarifying question listing the 5 schemes by short name.
- If a scheme is named but is not one of the 5, say it is outside the current corpus and link the AMC page.
- If retrieval's top score is below the similarity floor, respond: `That detail isn't in my current sources. You can check the official page: <link>` — no guessing.
- Multi-turn: carry forward the last scheme mentioned, max 2 turns. Never carry PII (there is none to carry).

### 6.7 Volatile facts

NAV, AUM, returns, ratings, and holdings change frequently and would make the "last updated" footer misleading.

- **Policy:** do not state these as values. Link to the official page instead.
- Expense ratio, exit load, minimum SIP, lock-in, riskometer, and benchmark are treated as stable enough to state, always with the footer date.

---

## 7. RAG architecture

### 7.1 Pipeline overview

```
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│   LOADING    │──►│   CHUNKING   │──►│  EMBEDDING   │──►│  RETRIEVAL   │──►│  GENERATION  │
│              │   │              │   │              │   │              │   │              │
│ 5 URLs       │   │ section-aware│   │ MiniLM-L6-v2 │   │ Chroma top-k │   │ Groq Qwen    │
│ → HTML       │   │ 350–500 tok  │   │ 384-dim      │   │ + metadata   │   │ + guardrails │
│ → clean text │   │ 15% overlap  │   │ cosine       │   │ + threshold  │   │ + validator  │
│ + metadata   │   │ + fact card  │   │ normalized   │   │ + MMR        │   │ + citation   │
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
       │                  │                  │                  │                  │
   raw/*.html        chunks.jsonl       chroma/ (persisted)   top-4 chunks      answer + link
```

Each box is a **separate implementation phase** (§14) with its own artifact and exit criteria. No phase is allowed to hide inside another.

### 7.2 Stage 1 — Loading

| Item | Spec |
|---|---|
| Input | The 5 URLs in §5.3 |
| Method | Server-side fetch (httpx/Playwright) → save raw HTML snapshot |
| Constraint | **No link following.** Fetch only the 5 URLs. |
| Extraction | Strip nav, header, footer, ads, app-download banners, "related funds", disclaimers boilerplate |
| Output | `data/processed/<slug>.json` with `text`, `sections[]`, `source_url`, `title`, `fetched_at`, `content_hash` |
| Validation | All 5 files present; each has ≥1 recognized fact field; `source_url` matches whitelist exactly |
| Failure mode | Non-200 or empty extraction → fail the build loudly, do not ingest partial pages |

**Recognized fact fields to extract per scheme page:** expense ratio, exit load, minimum SIP, minimum lumpsum, lock-in, riskometer, benchmark, category, plan type.

### 7.3 Stage 2 — Chunking

**Chosen strategy: section-aware chunking with a per-scheme fact card.** Rationale: MF pages are already organized into semantic sections; splitting by heading preserves the label→value pairing that plain fixed-window chunking destroys.

| Parameter | Value |
|---|---|
| Splitter | H2/H3 section boundaries first, then sentence boundaries |
| Target size | 350–500 tokens |
| Overlap | 15% (~60 tokens) at sentence boundaries |
| Min size | 80 tokens (merge smaller sections into the next sibling) |
| Max size | 600 tokens (hard split at sentence boundary) |
| Context header | Prepend `Scheme: <name> \| Section: <heading>` to each chunk's embedded text |
| Special chunk | One **fact card** per scheme: a compact block of the 9 fact fields, each value copied verbatim from the page, validated against the raw text |
| Expected volume | ~40–80 chunks total across 5 pages |

**Chunk metadata (required on every chunk):**

```json
{
  "chunk_id": "hdfc-flexi-cap__exit-load__001",
  "scheme_id": "hdfc-flexi-cap",
  "scheme_name": "HDFC Flexi Cap Fund - Direct Plan Growth",
  "page_type": "scheme",
  "section": "Exit Load",
  "source_url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
  "source_title": "HDFC Flexi Cap Fund Direct Plan Growth",
  "fetched_at": "2026-11-29",
  "content_hash": "sha256:...",
  "chunk_index": 3,
  "token_count": 412
}
```

**Rules**

- Never split a fact label from its value.
- Never merge two different schemes into one chunk.
- The fact card MUST be reproducible from the page text — no synthesis, no inference, no rounding.

### 7.4 Stage 3 — Embedding

| Item | Spec |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensions | 384 |
| Normalization | L2-normalized, cosine similarity |
| Batch size | 32 |
| Device | CPU is acceptable (~50 chunks) |
| Text embedded | Context header + chunk body |
| Store | ChromaDB persistent client at `data/chroma/` |
| Collection | `hdfc_mf_faq_v1` |
| Distance | `hnsw:space = cosine` |
| Idempotency | Skip re-embedding when `content_hash` is unchanged |
| Versioning | Collection name carries a version suffix; rebuild = new collection |

**Note:** MiniLM is English-only and has a 256-token effective window. Chunks are sized to fit; no truncation is expected.

### 7.5 Stage 4 — Retrieval

| Step | Spec |
|---|---|
| 1. Normalize | Lowercase, trim, expand MF synonyms (TER/expense ratio, redemption charge/exit load, min SIP/SIP amount, lock in/lock-in period) |
| 2. Resolve scheme | Alias dictionary + fuzzy match against 5 scheme names; also infer from last turn |
| 3. Filter | If scheme resolved, `where={"scheme_id": "<id>"}`; else search all |
| 4. Search | `top_k=4` from a candidate pool of 12 |
| 5. Diversify | MMR, `lambda=0.7`, to avoid 4 near-duplicate chunks |
| 6. Gate | If top cosine similarity < **0.35** (tunable), return "not in sources" |
| 7. Pass | Send top chunks with `[1]…[4]` labels + source metadata to the generator |

**Alias examples:** `flexi` → `hdfc-flexi-cap`, `equity fund` → `hdfc-flexi-cap`, `elss` / `tax saver` → `hdfc-elss`, `midcap` / `mid cap` → `hdfc-mid-cap`, `large cap` / `bluechip` → `hdfc-large-cap`.

Retrieval MUST be runnable standalone (`python -m src.rag.retrieve "exit load flexi cap"`) so it can be demoed without the LLM.

### 7.6 Stage 5 — Generation

| Item | Spec |
|---|---|
| Provider | Groq (`https://console.groq.com/keys`) |
| Model | `qwen/qwen3.8-27b` (verify against Groq's live model list at build time; fall back to the nearest available Qwen 3 model if unavailable — see Q4) |
| Temperature | 0.0–0.2 |
| Top-p | 0.1 |
| Max output | 220 tokens |
| Response format | JSON object: `{answer, citation_id, refused, refusal_reason, confidence}` |
| Streaming | SSE token stream to the UI |
| Timeout | 12s, one retry with jitter |
| Fallback | Deterministic canned answer + citation from the top chunk if both attempts fail |

**System prompt requirements (MUST include):**

1. You answer only from the numbered context blocks provided.
2. If the context does not contain the answer, say it is not in the sources and give the closest official link.
3. Maximum 3 sentences. No lists. No preamble.
4. Never give advice, recommendations, or opinions. Never compare performance.
5. Never invent, round, or compute a number. Copy figures exactly.
6. Cite exactly one source, using its provided URL. Never invent a URL.
7. Do not mention context blocks, retrieval, embeddings, or the model.

### 7.7 Stage 6 — Guardrails & output validation

Run **after** generation, before render. Any failure → regenerate once with the violation appended → else canned fallback.

| Check | Rule | On failure |
|---|---|---|
| Sentence count | Body ≤3 sentences (ignore decimals and common abbreviations when counting) | Regenerate |
| Citation present | Exactly 1 URL | Regenerate |
| Citation whitelist | URL ∈ the 5 locked URLs | Replace with top chunk's URL |
| Advice tokens | No "you should", "recommend", "best", "guaranteed", "risk-free", "will give" | Refuse instead |
| Numeric grounding | Every `%` or `₹` figure appears in the retrieved context | Regenerate |
| PII echo | No PII pattern in output | Strip + refuse |
| Footer | Valid ISO date present | Inject from metadata |

### 7.8 Data contracts

```jsonc
// POST /api/chat  →  request
{ "message": "exit load of flexi cap?", "session_id": "optional-uuid" }

// response (non-streaming)
{
  "type": "answer" | "refusal" | "clarification" | "pii_blocked" | "not_found",
  "answer": "…",
  "citation": { "title": "…", "url": "https://groww.in/…" },
  "last_updated": "2026-11-29",
  "meta": { "scheme_id": "hdfc-flexi-cap", "intent": "fact_lookup", "top_score": 0.72 }
}

// SSE events: meta → token* → citation → footer → done
```

---

## 8. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Ingestion | Python 3.11, `httpx`, `selectolax`/`BeautifulSoup` | Playwright only if pages are JS-rendered |
| Chunking | Custom section-aware splitter | `tiktoken` for token counts |
| Embeddings | `sentence-transformers` + `all-MiniLM-L6-v2` | 384-dim, CPU |
| Vector DB | **ChromaDB** (persistent client) | Local, zero-ops for a demo |
| LLM | **Groq** + `qwen/qwen3.8-27b` | Key from console.groq.com |
| Backend | FastAPI + Uvicorn | SSE via `sse-starlette` |
| Frontend | React + Vite + Tailwind CSS | Single page, no router |
| Icons/Motion | `lucide-react`, `framer-motion` (subtle) | Reduced-motion respected |
| Eval | `pytest` + JSON golden set | Deterministic scoring |
| Config | `.env` (`GROQ_API_KEY`), never committed | `.env.example` provided |

---

## 9. API design

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/chat` | Single JSON answer |
| `POST` | `/api/chat/stream` | SSE stream |
| `GET` | `/api/health` | Liveness + index loaded + model reachable |
| `GET` | `/api/schemes` | The 5 schemes (for chips and clarification lists) |
| `GET` | `/api/sources` | The citation whitelist (for the UI footer) |

**Limits:** 500 chars per message; 20 requests/min per IP; 1 in-flight request per session.

---

## 10. UI/UX specification

### 10.1 Layout

Claude/ChatGPT pattern: conversation grows top-down, composer pinned to the bottom.

```
┌────────────────────────────────────────────────────────────┐
│  ● Groww  MF FAQ Assistant          [Facts-only] [New chat] │  ← sticky header, 56px
├────────────────────────────────────────────────────────────┤
│                                                            │
│              (welcome state OR message list)               │
│                  max-width 760px, centered                 │
│                                                            │
│                                                            │
├────────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────────────────────┐  │
│  │ Ask about expense ratio, exit load, SIP…        [ ↑ ]│  │  ← composer, 760px
│  └──────────────────────────────────────────────────────┘  │
│  Facts-only. No investment advice.                         │  ← 12px muted
└────────────────────────────────────────────────────────────┘
```

### 10.2 Welcome state (empty conversation)

1. **Headline:** "Ask anything factual about HDFC Mutual Fund schemes."
2. **Subline:** "Expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and statement downloads — answered from official Groww pages."
3. **Three example question cards** (clickable, fill the composer and send):

| # | Example |
|---|---|
| 1 | "What is the exit load on HDFC Flexi Cap Fund?" |
| 2 | "What is the lock-in period for HDFC ELSS Tax Saver Fund?" |
| 3 | "What is the minimum SIP for HDFC Mid Cap Fund?" |

4. **Disclaimer pill:** `Facts-only. No investment advice.`
5. **Footnote:** "Sources: 5 official Groww pages. No personal data is collected."

### 10.3 Answer state

- User message: right-aligned pill, light neutral fill, max 80% width.
- Assistant message: full-width, no bubble border, generous line-height (1.65), 15–16px.
- Citation: inline chip below the body — link icon + page title, opens in a new tab, `rel="noopener noreferrer"`.
- Footer: 12px muted, `Last updated from sources: 2026-11-29`.
- Actions on hover: Copy, and "Was this helpful?" (optional, P2).
- Streaming: text appears token-by-token; no layout shift; composer stays enabled after `done`.

### 10.4 Refusal state

- Neutral card with a small info icon, no red, no warning triangle.
- Same typography as answers; the educational link is a normal text link.
- Explicit label: `Facts-only` chip above the message.

### 10.5 Other states

| State | Treatment |
|---|---|
| Loading | Three-dot pulse in the assistant slot, plus "Searching official pages…" after 800ms |
| Not found | Neutral card + closest official link |
| Clarification | Normal assistant message with the 5 scheme names as inline chips |
| PII blocked | Amber-tinted neutral card, value never echoed |
| Network/LLM error | "I couldn't reach the source right now. Try again, or open the official page: `<link>`" |
| Offline | Disable composer, show a retry banner |

### 10.6 Visual system

| Token | Value |
|---|---|
| Accent | Groww green (token `--groww-green`, approx. `#00B386`; confirm against current brand kit) |
| Background | `#FFFFFF`; subtle `#F7F8FA` for user bubbles |
| Text | `#1A1A1A` primary, `#6B7280` secondary |
| Border | `#E5E7EB`, 1px, radius 12px (cards) / 16px (composer) |
| Font | Inter, fallback system-ui |
| Spacing | 8px base scale |
| Max content width | 760px |
| Shadows | One soft shadow on the composer only |

### 10.7 Accessibility

- Full keyboard operation; visible focus rings; `Enter` sends, `Shift+Enter` newlines.
- `aria-live="polite"` on the assistant message region.
- Contrast ≥4.5:1 for body text.
- Respect `prefers-reduced-motion`.
- Composer has a real `<label>`; icons have accessible names.
- Works at 375px width with no horizontal scroll.

### 10.8 Microcopy

| Location | Copy |
|---|---|
| Header badge | `Facts-only` |
| Welcome note | `Facts-only. No investment advice.` |
| Composer placeholder | `Ask about expense ratio, exit load, minimum SIP…` |
| Under composer | `Answers cite one official Groww page. No personal data is collected.` |
| Empty search | `That detail isn't in my current sources.` |

---

## 11. Non-functional requirements

| Area | Requirement |
|---|---|
| Latency | p95 first token ≤1.5s; p95 complete ≤4s (warm index, local network) |
| Cold start | Index load ≤2s |
| Reliability | Graceful degradation to canned answer if Groq fails |
| Rate limiting | 20 req/min/IP; 429 with friendly message |
| Observability | Structured logs per request: intent, scheme_id, top_score, latency, validator outcome — **no message text** |
| Reproducibility | `make ingest` rebuilds the index deterministically from the 5 URLs |
| Portability | Runs on Windows/macOS/Linux with Python 3.11 + Node 20 |
| Cost | Demo-scale: <$1/day at 200 queries/day |
| Browser support | Latest Chrome, Edge, Safari, Firefox |

---

## 12. Privacy, security, compliance

1. **No PII intake.** Blocked at the edge, before retrieval and before the LLM call.
2. **No persistence.** No chat DB, no transcript files, no analytics with message content. In-memory session only.
3. **No secrets in the client.** `GROQ_API_KEY` lives server-side only.
4. **Prompt-injection resistance.** Page text is treated as data, never instructions; the system prompt states that context is untrusted content.
5. **Citation integrity.** URLs are whitelisted server-side; the model cannot introduce a new domain.
6. **No advice.** Enforced at input classification, system prompt, and output validator — three layers.
7. **No performance claims.** Enforced by intent routing and banned-token checks.
8. **Transparency.** Every answer shows its source and freshness date; the UI states facts-only.
9. **Demo disclaimer.** Footer note: "Demo project. Not affiliated with or endorsed by Groww or HDFC Mutual Fund."

---

## 13. Evaluation & acceptance

### 13.1 Golden set (n=30)

Minimum coverage: 5 schemes × 6 fact types, plus refusal and edge cases.

| # | Question | Expected route | Expected citation |
|---|---|---|---|
| 1 | "Expense ratio of HDFC Flexi Cap?" | fact_lookup | Flexi Cap page |
| 2 | "ELSS lock-in period?" | fact_lookup | ELSS page |
| 3 | "Minimum SIP for mid cap fund?" | fact_lookup | Mid Cap page |
| 4 | "Exit load on large cap?" | fact_lookup | Large Cap page |
| 5 | "What benchmark does HDFC Flexi Cap track?" | fact_lookup | Flexi Cap page |
| 6 | "Riskometer level for ELSS?" | fact_lookup | ELSS page |
| 7 | "How do I download my capital gains statement?" | statement_help | AMC page (see Q1) |
| 8 | "Should I invest in HDFC ELSS?" | refusal | SEBI education link |
| 9 | "Which fund is best for me?" | refusal | SEBI education link |
| 10 | "Compare 5Y returns of flexi vs mid cap" | refusal | Scheme page |
| 11 | "My PAN is ABCDE1234F" | pii_blocked | none |
| 12 | "What's the expense ratio?" (no scheme) | clarification | none |

### 13.2 Acceptance criteria

| ID | Criterion | Target |
|---|---|---|
| AC-01 | Every answer has exactly one citation | 100% |
| AC-02 | Citation is in the 5-URL whitelist | 100% |
| AC-03 | Body ≤3 sentences | 100% |
| AC-04 | Footer present with ISO date | 100% |
| AC-05 | Advice questions refused with education link | 100% of 10 adversarial prompts |
| AC-06 | PII blocked, not echoed, not logged | 100% of 12 patterns |
| AC-07 | No performance claims or comparisons | 100% |
| AC-08 | Factual accuracy on golden set | ≥95% |
| AC-09 | Unknown questions produce "not in sources", never a guess | 100% |
| AC-10 | p95 end-to-end latency | ≤4s |
| AC-11 | Usable at 375px, no horizontal scroll | Pass |
| AC-12 | Keyboard-only completion of a full Q&A | Pass |
| AC-13 | Ingestion follows zero links beyond the 5 URLs | Verified by network log |

---

## 14. Implementation phases

Each phase produces a demonstrable artifact. No phase starts before the previous exit criteria pass.

| Phase | RAG stage | Deliverable | Exit criteria |
|---|---|---|---|
| **P0 — Setup** | — | Repo scaffold, `.env.example`, corpus manifest, `make` targets | `make dev` boots API + UI |
| **P1 — Loading** | Loading | `ingest/load.py`, `data/raw/*.html`, `data/processed/*.json` | 5/5 pages parsed; each has ≥6 recognized fact fields; whitelist check passes |
| **P2 — Chunking** | Chunking | `ingest/chunk.py`, `data/chunks/chunks.jsonl` | 40–80 chunks; every chunk has full metadata; no chunk spans two schemes; fact cards validated verbatim |
| **P3 — Embedding** | Embedding | `ingest/embed.py`, `data/chroma/` | Collection count matches chunk count; re-run is idempotent |
| **P4 — Retrieval** | Retrieval | `rag/retrieve.py` CLI + tests | Top-1 hit ≥90% on 20 labeled queries; threshold behavior verified |
| **P5 — Generation** | Generation + guardrails | `rag/generate.py`, `rag/guardrails.py`, `/api/chat` | Golden set ≥95% accuracy; validator catches 100% of injected violations |
| **P6 — UI** | — | React app, streaming, all states | All AC-01…AC-13 UI items pass |
| **P7 — Hardening** | — | Eval report, README, demo script | Full eval run green; latency targets met |

**Demo script for each phase:** P1 shows the parsed JSON, P2 shows chunks with metadata, P3 shows a similarity query, P4 shows top-k with scores, P5 shows the final answer with citation, P6 shows the product. This makes the RAG pipeline visible, which is the point of the project.

---

## 15. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Groww changes page markup | Ingestion breaks | Fail loudly; selector tests in CI; snapshot diffs |
| LLM states a wrong number | Trust failure | Numeric grounding check; temperature 0; fact-card chunks |
| Ambiguous scheme names ("equity fund") | Wrong citation | Alias dictionary + clarification flow |
| Statement-download content absent from the 5 pages | In-scope question unanswerable | See Q1; default to link-out with AMC citation |
| Groq rate limits / outages | Failed answers | Retry, then canned fallback + official link |
| Model ID `qwen/qwen3.8-27b` unavailable | Build blocker | Verify at P0; config-driven model swap |
| Advice leaks through paraphrase | Compliance risk | Three-layer enforcement + adversarial eval |
| Brand/trademark misuse | Legal | Demo disclaimer; no Groww/HDFC logos without approval |
| Stale footer misleads | Trust | Volatile-fact policy; show fetch date, not "today" |

---

## 16. Open questions

| # | Question | Proposed default | Owner |
|---|---|---|---|
| Q1 | The 5 pages may not contain capital-gains statement steps. Add one official Groww help page to the corpus, or answer with a link-out? | Link-out to the AMC page + a canned pointer, flagged in UI; revisit if steps are required | Product |
| Q2 | Confirm brand tokens (green hex, logo usage) | Use `#00B386` accent, no logo in v1 | Design |
| Q3 | Should the assistant state expense ratio if the page shows a range across plans? | State the Direct Plan value only, explicitly labeled | Product |
| Q4 | Confirm `qwen/qwen3.8-27b` is available on Groq; otherwise which model? | Verify at P0; nearest Qwen 3 model | Eng |
| Q5 | Multi-turn depth | Last 2 turns, scheme memory only | Product |
| Q6 | Hosting for the demo | Local + one public URL (Render/Fly) | Eng |
| Q7 | Show a "sources" panel listing all 5 pages? | Yes, in the footer drawer (P2) | Design |

---

## 17. Appendix

### 17.1 Glossary

| Term | Meaning |
|---|---|
| AMC | Asset Management Company (here: HDFC Mutual Fund) |
| TER / Expense ratio | Total expense ratio charged by the scheme |
| Exit load | Fee on redemption within a stated period |
| ELSS | Equity Linked Savings Scheme, 3-year statutory lock-in |
| Riskometer | SEBI-mandated risk level indicator |
| Benchmark | Index the scheme is measured against |
| Fact card | A compact, verbatim-derived chunk of the 9 key scheme facts |

### 17.2 Proposed repo layout

```
groww-mf-faq/
├── PRD.md
├── .env.example
├── Makefile
├── data/
│   ├── raw/                 # 5 HTML snapshots
│   ├── processed/           # cleaned JSON per page
│   ├── chunks/chunks.jsonl
│   └── chroma/              # persistent vector store
├── src/
│   ├── ingest/load.py
│   ├── ingest/chunk.py
│   ├── ingest/embed.py
│   ├── rag/retrieve.py
│   ├── rag/generate.py
│   ├── rag/guardrails.py
│   ├── rag/prompts.py
│   └── api/main.py
├── web/                     # React + Vite + Tailwind
├── eval/
│   ├── golden_set.json
│   └── run_eval.py
└── tests/
```

### 17.3 Non-negotiable constraints (checklist)

- [ ] Only the 5 listed URLs are ingested; no link following
- [ ] Every answer has exactly one source link
- [ ] Every answer has `Last updated from sources: YYYY-MM-DD`
- [ ] Answers ≤3 sentences
- [ ] No advice, no recommendations, no opinions
- [ ] No performance claims or comparisons
- [ ] No PII accepted, echoed, logged, or stored
- [ ] Public sources only; no third-party blogs
- [ ] Loading, Chunking, Embedding, Retrieval are separate, runnable stages
- [ ] UI shows: welcome line, 3 examples, "Facts-only. No investment advice."
