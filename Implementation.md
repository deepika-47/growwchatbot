# Implementation Plan — Groww MF FAQ Assistant

**Phase-by-phase build guide derived from `PRD.md` v1.0 and `architecture.md` v1.0.**

| Field | Value |
|---|---|
| Document | `Implementation.md` |
| Version | 1.0 |
| Date | 2026-11-29 |
| Depends on | `PRD.md`, `architecture.md` |
| Execution model | Sequential phases, one commit/tag per phase |
| Convention | MUST / SHOULD / MAY (RFC 2119) |

---

## 1. How to use this document

Each phase is **self-contained**: it lists its inputs, exact files to create, implementation steps, commands, tests, exit criteria, a demo, and a handoff prompt for a coding agent.

**Rules of engagement**

1. Do **not** start phase `P(n+1)` until every exit criterion of `P(n)` is green.
2. Each phase ends with a commit and an annotated tag `P0` … `P10`.
3. Components must be implemented against the interfaces in `architecture.md §10.3`, not against ad-hoc signatures.
4. Pure policy logic (guards, intents, validation) MUST live in pure functions so tests never need a live Groq key.
5. No phase may introduce a second source URL. The whitelist is fixed at 5.
6. If a phase is blocked, record it in `STATUS.md` with the blocker and do not paper over it with a stub that passes tests falsely.

**Per-phase template used below**

```
Goal · Depends on · Indicative effort · Inputs · Files · Steps
Commands · Tests · Exit criteria · Demo · Commit · Handoff prompt
```

Effort figures are indicative ranges for one engineer, excluding review time.

---

## 2. Phase map

| Impl phase | Name | RAG stage | PRD phase | Artifact produced |
|---|---|---|---|---|
| **P0** | Foundation | — | P0 | Runnable API skeleton, config, logging, health |
| **P1** | Corpus & registry | — | P0 | `corpus.yaml`, `data/schemes.json` |
| **P2** | Loading | **Loading** | P1 | `data/raw/*.html` + fetch metadata |
| **P3** | Extraction | Loading (parse) | P1 | `data/processed/*.json` with `sections[]` + `facts` |
| **P4** | Chunking | **Chunking** | P2 | `data/chunks/chunks.jsonl` + fact cards |
| **P5** | Embedding & index | **Embedding** | P3 | Chroma collection `hdfc_mf_faq_v1` |
| **P6** | Retrieval | **Retrieval** | P4 | Retrieve CLI + scored chunks |
| **P7** | Generation core | **Generation** | P5 | Chat endpoints, SSE, grounding, prompt |
| **P8** | Guardrails & resilience | Generation (validate) | P5 | 7 validators, fallbacks, session, cache |
| **P9** | UI | — | P6 | React SPA, all UI states |
| **P10** | Eval & hardening | All | P7 | Golden set, eval report, Docker, CI |

### 2.1 Dependency graph

```
P0 ──► P1 ──► P2 ──► P3 ──► P4 ──► P5 ──┬──► P6 ──► P7 ──► P8 ──┐
                                         │                        ├──► P9 ──► P10
                                         └────────────────────────┘
```

P9 MAY start in parallel with P7–P8 **only** if the API response contract (`architecture.md §10.1–10.2`) is frozen at the end of P7 and the UI uses a mock SSE server until then.

### 2.2 Stage-to-phase traceability

| RAG stage explicitly required by the brief | Implemented in | Inspectable via |
|---|---|---|
| Loading | P2 + P3 | `python -m src.cli.load --list` |
| Chunking | P4 | `python -m src.cli.chunks --scheme hdfc-flexi-cap` |
| Embedding | P5 | `python -m src.cli.index --stats` |
| Retrieval | P6 | `python -m src.cli.retrieve "exit load flexi cap"` |
| Generation | P7 + P8 | `python -m src.cli.ask "minimum SIP for ELSS?"` |

---

## 3. Cross-phase conventions

Set these up in P0 and hold them constant.

| Convention | Rule |
|---|---|
| Python | 3.11, type hints on all public functions, `from __future__ import annotations` |
| Formatting | `ruff format` + `ruff check`, line length 100 |
| Typing | `mypy --strict` on `src/rag/` and `src/ingest/` |
| Naming | `snake_case` modules, `PascalCase` dataclasses, `scheme_id` values as in `data/schemes.json` |
| Logging | Structured JSON; allowlisted keys only; message text is never a key |
| Errors | Raise typed exceptions from `src/errors.py`; map to the error model in `architecture.md §10.4` |
| Config | All tunables in `src/config.py`; **no magic numbers** in retrieval or validation code |
| Tests | One test file per module; fixtures under `tests/fixtures/`; no network in unit tests |
| Commits | `P<n>: <imperative summary>` |
| Tags | Annotated `P0` … `P10` with the exit-criteria summary in the message |

**Forbidden in all phases**

- Hard-coding any fact value (expense ratio, exit load, SIP) in source code.
- Adding a URL that is not in `corpus.yaml`.
- Following a link discovered on a page.
- Logging or persisting user message text.

---

# P0 — Foundation

**Goal:** a bootable API skeleton with validated config, safe logging, shared types, and a health endpoint that reports readiness.

| Field | Value |
|---|---|
| Depends on | Nothing |
| Indicative effort | 0.5–1 day |
| Inputs | `architecture.md §10.3, §10.4, §17, §18`, PRD §8 |

### Files to create

```
requirements.txt
requirements-dev.txt
.env.example
.gitignore
Makefile
src/__init__.py
src/config.py
src/errors.py
src/logging.py
src/rag/__init__.py
src/rag/types.py
src/api/__init__.py
src/api/main.py
src/api/routes.py
tests/test_config.py
tests/test_logging.py
```

### Steps

1. **Pin dependencies** in `requirements.txt`:
   `fastapi`, `uvicorn[standard]`, `sse-starlette`, `pydantic-settings`, `httpx`, `selectolax`, `rapidfuzz`, `tiktoken`, `chromadb`, `sentence-transformers`, `groq`, `python-dotenv`.
   Dev extras: `pytest`, `pytest-asyncio`, `respx`, `ruff`, `mypy`, `playwright`, `pip-audit`.
   Pin exact versions after the first successful install; record the ONNX fallback option in a comment near `sentence-transformers`.

2. **Create `.env.example`** with every variable in `architecture.md §17`, including `GROQ_MODEL=qwen/qwen3.8-27b`. Add implementation-time tunables:
   `MAX_MESSAGE_CHARS=500`, `MAX_BODY_BYTES=8192`, `FETCH_TIMEOUT_S=15`, `FETCH_RETRIES=2`, `ANSWER_CACHE_SIZE=256`, `ANSWER_CACHE_TTL_S=3600`, `SESSION_MAX=10000`.

3. **Implement `Settings`** with `pydantic-settings`: load `.env`, validate types and ranges, fail fast with a readable message if `GROQ_API_KEY` is missing. Expose a single module-level `settings` object.

4. **Implement `src/errors.py`** with typed exceptions: `BadRequestError`, `RateLimitedError`, `IndexNotReadyError`, `LLMUnavailableError`, `ValidationError`, `CorpusError`. Each carries `code`, `http_status`, `retryable`.

5. **Implement `src/logging.py`** with an **allowlist** formatter. Allowed keys are listed in `architecture.md §18.1`. Any key not on the list is dropped, not stringified. Add a unit test that passes `message="PAN ABCDE1234F"` into the logger and asserts the output does not contain that string.

6. **Implement `src/rag/types.py`** exactly as in `architecture.md §10.3`: `Chunk`, `ScoredChunk`, `GuardResult`, `Resolution`, `GeneratedAnswer`, and the `Retriever` / `Generator` protocols. Add `CorpusEntry` and `ParsedPage` dataclasses here too:

   ```python
   @dataclass(frozen=True)
   class CorpusEntry:
       slug: str
       scheme_id: str
       url: str
       page_type: Literal["amc", "scheme"]
       expected_facts: tuple[str, ...]
       selectors: dict[str, str]

   @dataclass(frozen=True)
   class ParsedPage:
       entry: CorpusEntry
       source_title: str
       fetched_at: str
       content_hash: str
       sections: tuple[Section, ...]
       facts: dict[str, str | None]
   ```

7. **Implement `src/api/main.py`** with a lifespan handler that creates `app.state.settings`, `app.state.ready = False`, and registers routers. Health returns `503` with `{"status":"starting","index_loaded":false}` until P5. Register exception handlers that map `errors.py` types to the documented status codes.

8. **Implement `src/api/routes.py`** with `/api/health` only for now; add placeholder routes for `/api/schemes` and `/api/sources` that return `501` until P1.

9. **Add `Makefile`** targets: `install`, `lint`, `typecheck`, `test`, `corpus`, `serve`, `eval`.

### Commands

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env
make lint && make typecheck && make test
uvicorn src.api.main:app --port 8000
curl http://localhost:8000/api/health
```

### Exit criteria

- [ ] `uvicorn` starts with no warnings; `/api/health` returns 503 (not 500) before the index exists.
- [ ] Removing `GROQ_API_KEY` from `.env` produces a clear startup error naming the variable.
- [ ] Logger allowlist test passes; no message text appears in any log line.
- [ ] `ruff` and `mypy --strict` pass on `src/rag/` and `src/config.py`.
- [ ] All config tunables are read from `Settings`; `grep` finds no hardcoded `0.35`, `20`, `500` in `src/`.

### Demo

Show `curl /api/health` returning the readiness JSON, then `curl -X POST /api/chat` returning 501 with a documented error body.

### Commit

`P0: foundation, config, logging, and health endpoint` → tag `P0`.

### Handoff prompt

> Implement P0 from `Implementation.md`. Create the exact file list, implement `Settings`, typed errors, allowlist logging, and the shared dataclasses/protocols from `architecture.md §10.3`. Do not implement retrieval or generation. End with all P0 exit criteria passing and report the commands you ran.

---

# P1 — Corpus & registry

**Goal:** lock the 5-URL whitelist and the scheme registry as the single source of truth for everything downstream.

| Field | Value |
|---|---|
| Depends on | P0 |
| Indicative effort | 0.5 day |
| Inputs | PRD §5.3, `architecture.md §7.1, §9.1` |

### Files to create / modify

```
corpus.yaml                     (new)
data/schemes.json               (new)
src/ingest/__init__.py          (new)
src/ingest/corpus.py            (new)
src/registry.py                 (new)
src/api/routes.py               (modify: implement schemes + sources)
tests/test_corpus.py            (new)
```

### Steps

1. **Write `corpus.yaml`** with exactly 5 entries. Each entry: `slug`, `scheme_id`, `page_type`, `url`, `expected_facts` (the 9 fields for scheme pages; empty for AMC), and an initially empty `selectors` map to be filled in P3.
   Copy the URLs verbatim from PRD §5.3 — including `hdfc-equity-fund-direct-growth` for the Flexi Cap page.

2. **Implement `src/ingest/corpus.py`**:
   - `load_corpus(path=DEFAULT) -> tuple[CorpusEntry, ...]`
   - Validate: exactly 5 entries; unique slugs and URLs; every host is `groww.in`; every URL is a member of the hardcoded `WHITELIST` constant; `scheme_id` values match `data/schemes.json`.
   - Provide `SOURCE_URLS = frozenset(e.url for e in load_corpus())`, used later by the citation validator.

3. **Write `data/schemes.json`** with 5 records per `architecture.md §9.1`. Include aliases:
   - `hdfc-large-cap`: `large cap`, `largecap`, `bluechip`, `hdfc large cap`
   - `hdfc-flexi-cap`: `flexi`, `flexi cap`, `equity fund`, `hdfc equity fund`, `flexicap`
   - `hdfc-elss`: `elss`, `tax saver`, `taxsaver`, `elss tax saver`
   - `hdfc-mid-cap`: `mid cap`, `midcap`, `hdfc mid cap`
   - `amc-hdfc`: `amc`, `fund house`, `hdfc mf`, `hdfc mutual fund`

4. **Implement `src/registry.py`**: `load_registry() -> Registry` with `by_id`, `lookup_alias(text)`, and `all_urls()`. Validate uniqueness of IDs and aliases, and that every record's URL is in `SOURCE_URLS`.

5. **Wire routes**: `GET /api/schemes` returns `{schemes:[…]}`, `GET /api/sources` returns `{sources:[{url,title,scheme_id}]}`.

6. **Tests**:
   - 5 entries, exact URL set equality (not subset).
   - No alias maps to two different schemes.
   - Every scheme URL ∈ `SOURCE_URLS`.
   - Mutating a URL in a temp copy of `corpus.yaml` raises `CorpusError`.

### Exit criteria

- [ ] `GET /api/schemes` lists exactly 5 schemes; `GET /api/sources` lists exactly 5 URLs.
- [ ] A deliberate 6th URL in a temp manifest fails validation with `CorpusError`.
- [ ] No source file outside `corpus.yaml` and `data/schemes.json` contains a `groww.in` URL.

### Demo

`curl -s localhost:8000/api/sources | jq` — five links, matching PRD §5.3 exactly.

### Commit

`P1: lock corpus manifest and scheme registry` → tag `P1`.

### Handoff prompt

> Implement P1 from `Implementation.md`. Read PRD §5.3 for the URLs. Create `corpus.yaml`, `data/schemes.json`, `src/ingest/corpus.py`, `src/registry.py`, and wire the two GET routes. Validate uniqueness and whitelist membership. No network calls yet. Report all exit-criteria results.

---

# P2 — Stage 1: Loading

**Goal:** fetch and snapshot exactly the 5 public pages, with a code path that **cannot** follow a link.

| Field | Value |
|---|---|
| Depends on | P1 |
| Indicative effort | 0.5–1 day |
| Inputs | `architecture.md §7.1` |

### Files to create

```
src/ingest/load.py
src/ingest/browser.py
src/cli/load.py
tests/fixtures/pages/{amc-hdfc,hdfc-large-cap,hdfc-flexi-cap,hdfc-elss,hdfc-mid-cap}.html
tests/test_load.py
```

### Steps

1. **`fetch(entry: CorpusEntry) -> FetchedPage`** using `httpx`:
   - timeout from `settings.fetch_timeout_s`, retries from `settings.fetch_retries` with exponential backoff,
   - browser-like user agent,
   - `follow_redirects=True` but a response hook that aborts if any hop leaves `groww.in`,
   - abort on non-200, non-HTML content type, or body < 500 chars.

2. **`snapshot(entry, out_dir)`**: write `<slug>.html` and `<slug>.meta.json` containing `url`, `fetched_at` (ISO date), `status`, `content_hash` (`sha256:`), and `bytes`.

3. **No crawl function.** Do not import `lxml.html.link` or parse `href` attributes anywhere in `src/ingest/load.py`. Add a comment documenting that this is intentional. The unit test asserts that fetching one entry produces exactly one HTTP request.

4. **Browser fallback** in `src/ingest/browser.py`: if extracted text < 500 chars, launch Playwright, `page.goto(url)`, wait for network idle, `page.content()`. **No `page.click`, no additional `goto`** — navigation beyond the initial URL is forbidden. Gate behind `--browser-fallback`.

5. **CLI** `python -m src.cli.load --all [--browser-fallback] [--list]`:
   - `--list` prints the 5 configured URLs and exits without network.
   - `--all` fetches all 5, prints a table of slug/status/bytes/hash, and fails if any page fails.

6. **Fixtures**: save the 5 snapshots to `tests/fixtures/pages/` for offline tests. These may contain real page content; they are public pages and contain no PII.

7. **Tests** (with `respx` or monkeypatched client):
   - 5 entries → exactly 5 HTTP requests, no others.
   - Non-200 aborts with `CorpusError`.
   - Cross-host redirect aborts.
   - HTML with no `<a>` follow still succeeds.
   - Retry count matches config on 503.

### Commands

```bash
python -m src.cli.load --list
python -m src.cli.load --all
pytest tests/test_load.py -v
```

### Exit criteria

- [ ] 5 HTML snapshots and 5 meta files exist in `data/raw/`.
- [ ] Each meta has a `sha256:` hash and an ISO `fetched_at`.
- [ ] Test proves one request per entry and zero requests to discovered links.
- [ ] A simulated 503 retries exactly `settings.fetch_retries` times then fails loudly.

### Demo

Run `--list`, then `--all`, and show the 5-row summary table.

### Commit

`P2: loading stage with locked URL manifest and no link following` → tag `P2`.

### Handoff prompt

> Implement P2 from `Implementation.md` using `architecture.md §7.1`. Use httpx, save raw HTML plus metadata, enforce same-host redirects, and provide `--list`/`--all` CLI. Do not parse or follow links. Save fixtures and write the "exactly 5 requests" test. Report results.

---

# P3 — Extraction

**Goal:** turn raw HTML into structured pages with sections and verbatim fact fields.

| Field | Value |
|---|---|
| Depends on | P2 |
| Indicative effort | 1–1.5 days (selector tuning) |
| Inputs | `architecture.md §7.2`, saved snapshots |

### Files to create

```
src/ingest/extract.py
tests/fixtures/selectors.json
tests/test_extract.py
src/cli/extract.py
```

### Steps

1. **Inspect the 5 saved snapshots** before writing selectors. Identify the actual DOM selectors for: main content container, H2/H3 headings, and each of the 9 fact labels. Do not guess from the PRD.

2. **Store selectors in `corpus.yaml`** (per slug) or `tests/fixtures/selectors.json`, not in Python. If Groww changes markup, the fix should be a config edit.

3. **`strip_noise(tree, selectors)`**: remove `nav`, `header`, `footer`, `aside`, `<script>`, `<style>`, app-download banners, "related funds", and disclaimer boilerplate. Keep tables and definition lists — MF facts are often in them.

4. **`split_sections(tree)`**: walk the cleaned content; each `h2`/`h3` starts a new `Section(heading, level, text)`. Text before the first heading goes to an `"Overview"` section.

5. **`extract_facts(sections, expected_fields)`**: for each expected field, apply label regexes (e.g. `expense ratio`, `total expense ratio`, `TER`, `exit load`, `minimum SIP`, `lock-in`, `riskometer`, `benchmark`, `category`, `plan type`). Capture the nearest value token. Then **verify the captured value is a substring of the raw page text**; otherwise set `None`. Never normalize, round, or convert the value.

6. **Write `data/processed/<slug>.json`** using the exact schema in `architecture.md §7.2`. For the AMC page, `facts` MAY be empty but `sections` MUST be non-empty.

7. **Validate**: scheme pages need ≥6 of 9 fact fields non-null; ELSS must have `lock_in`; other schemes must have `lock_in = None`; `source_title` from `<title>` trimmed; `source_url` from the manifest; `fetched_at` from P2 meta.

8. **CLI** `python -m src.cli.extract [--slug X]`: re-extract from `data/raw/`, print a table of slug → non-null facts count.

9. **Tests** against offline fixtures:
   - All 5 pages parse without exception.
   - `lock_in` populated only for `hdfc-elss`.
   - Every non-null fact value is a substring of its raw HTML.
   - Noise elements do not appear in `sections`.

### Exit criteria

- [ ] 5 processed JSON files exist with full schema.
- [ ] Each scheme page has ≥6 non-null facts; ELSS has exactly one non-null `lock_in`.
- [ ] Substring-verification test passes for every fact.
- [ ] Selector changes require no Python edit.

### Demo

Show `data/processed/hdfc-elss.json` — specifically `facts.lock_in`, `facts.benchmark`, `facts.riskometer` with values traceable to the page.

### Commit

`P3: extraction into sections and verbatim fact fields` → tag `P3`.

### Handoff prompt

> Implement P3 from `Implementation.md` and `architecture.md §7.2`. First inspect the 5 saved fixtures to find real selectors, store them in config, then build `extract.py`, CLI, and tests. Every extracted fact MUST be verbatim from the page. Report any page where fewer than 6 facts can be extracted.

---

# P4 — Stage 2: Chunking

**Goal:** produce section-aware chunks plus one verbatim fact card per scheme, with all metadata and invariants.

| Field | Value |
|---|---|
| Depends on | P3 |
| Indicative effort | 1–1.5 days |
| Inputs | P3 processed JSON, `architecture.md §7.3`, ADR-001 |

### Files to create

```
src/ingest/chunk.py
src/cli/chunks.py
data/chunks/chunks.jsonl
tests/test_chunker.py
```

### Steps

1. **Implement the splitter** with parameters from config (not literals): `chunk_min=80`, `chunk_target=(350,500)`, `chunk_max=600`, `overlap=0.15`.
   - Split on section headings first.
   - Merge sections < 80 tokens into the next sibling; if the last section is small, merge into the previous.
   - Split sections > 600 tokens at sentence boundaries; aim for 350–500.
   - Add ~60-token overlap at sentence boundaries.

2. **Preserve label/value pairs**: after splitting, if a chunk begins with a fact label but not its value, merge it backward into the preceding chunk. Implement as a post-pass with a test.

3. **Two text fields** per chunk:
   - `text`: clean body for the prompt,
   - `embed_text`: `"Scheme: {scheme_name} | Section: {section}\n{text}"` for embedding.
   Store both in `chunks.jsonl`; only `embed_text` is vectorized in P5.

4. **Fact card** per scheme: `section="Fact Card"`, `chunk_index=0`, `chunk_id="{scheme_id}__fact-card__000"`, body lines `"{Label}: {value}"` for all 9 fields, skipping `None`. Every value MUST come from `ParsedPage.facts` (which is already verbatim-verified).

5. **Metadata**: all 11 fields from `architecture.md §9.2`. `fetched_at` from the page, `content_hash` from P2.

6. **Write JSONL** in stable order: by `scheme_id` then `chunk_index`. Deterministic output so eval diffs are meaningful.

7. **Invariant checks** run at build time (raise `CorpusError` on failure):
   - no cross-scheme chunk,
   - `80 ≤ token_count ≤ 600`,
   - all metadata fields present,
   - `source_url ∈ SOURCE_URLS`,
   - fact-card values are substrings of raw page text,
   - expected chunk count between 40 and 80 (warn outside; fail below 20).

8. **CLI** `python -m src.cli.chunks --scheme hdfc-flexi-cap [--json]` prints chunk IDs, sections, token counts, and the fact card body.

9. **Tests**: all six invariants, fact card reproducibility, deterministic output across two runs.

### Exit criteria

- [ ] `chunks.jsonl` contains 40–80 chunks (or a documented reason outside the range).
- [ ] Exactly 5 fact cards, one per scheme, IDs matching the pattern.
- [ ] All six invariant tests pass.
- [ ] Re-running chunking produces byte-identical JSONL.

### Demo

`python -m src.cli.chunks --scheme hdfc-elss` — show the fact card and the "Exit Load" section chunk side by side.

### Commit

`P4: section-aware chunking with validated fact cards` → tag `P4`.

### Handoff prompt

> Implement P4 from `Implementation.md` and `architecture.md §7.3`. Build the chunker, fact card generator, invariant checks, JSONL writer, and inspect CLI. Do not embed anything yet. Report chunk counts per scheme and any invariant failures.

---

# P5 — Stage 3: Embedding & index

**Goal:** embed all chunks with `all-MiniLM-L6-v2` into a versioned Chroma collection, idempotently.

| Field | Value |
|---|---|
| Depends on | P4 |
| Indicative effort | 0.5–1 day |
| Inputs | P4 JSONL, `architecture.md §7.4, §9.3`, ADR-002, ADR-008 |

### Files to create

```
src/ingest/embed.py
src/ingest/index.py
src/ingest/build.py
src/ingest/warm_cache.py
src/cli/index.py
tests/test_index.py
eval/smoke_queries.json
```

### Steps

1. **`Embedder`** wrapper:
   - `SentenceTransformer(settings.embed_model, device="cpu")` loaded once, cached module-level,
   - `encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)`,
   - expose `embed_one(query)` and `embed_many(chunks)`,
   - call through `asyncio.to_thread` from async paths so the event loop is never blocked.

2. **`Indexer`**:
   - `chromadb.PersistentClient(path=settings.chroma_dir)`,
   - `get_or_create_collection(name=settings.chroma_collection, metadata={"hnsw:space":"cosine"})`,
   - upsert with `ids=[chunk_id]`, `embeddings=[vector]`, `documents=[embed_text]`, `metadatas=[scalar metadata]`,
   - never re-embed when `content_hash` is unchanged (skip if ID exists with same hash),
   - `stats()` returns collection name, count, and `fetched_at` range.

3. **`build.py`** orchestrates P2 → P3 → P4 → P5 with a stage report:
   ```
   LOAD       5/5 pages
   EXTRACT    5/5 pages, 41 facts
   CHUNK      62 chunks, 5 fact cards
   EMBED      62 vectors, dim=384
   INDEX      hdfc_mf_faq_v1, count=62
   ```
   All-or-nothing: any stage failure exits non-zero without a partial index.

4. **Versioned rebuild**: if schema/model changes, build into `hdfc_mf_faq_v2`, run `eval/smoke_queries.json` (10 labeled queries), then flip `CHROMA_COLLECTION`. Old collection deleted only after the flip succeeds.

5. **`warm_cache.py`**: pre-download the MiniLM weights into `HF_HOME` so Docker cold start does not need the network.

6. **`smoke_queries.json`**: 10 entries `{query, expected_scheme_id, expected_section}` used for the P5 gate and reused in P10.

7. **Tests** with a temp Chroma dir:
   - collection count == chunk count,
   - re-running build does not duplicate or change IDs,
   - `where={"scheme_id":"hdfc-elss"}` returns only ELSS chunks,
   - self-similarity ≈ 1.0, different-scheme similarity < 1.0.

### Commands

```bash
python -m src.ingest.build
python -m src.cli.index --stats
python -m src.ingest.warm_cache
pytest tests/test_index.py -v
```

### Exit criteria

- [ ] `python -m src.ingest.build` completes with all five stage rows green.
- [ ] Collection count is 40–80 and matches `chunks.jsonl`.
- [ ] Re-running build produces the same count and IDs (idempotent).
- [ ] `/api/health` now returns `200` with `index_loaded: true` and the chunk count.
- [ ] Embedding dimension is 384 and vectors are L2-normalized (assert norm ≈ 1.0).

### Demo

`python -m src.cli.index --stats` plus a raw similarity query showing the ELSS fact card at the top for "elss lock in".

### Commit

`P5: embedding stage and versioned Chroma index` → tag `P5`.

### Handoff prompt

> Implement P5 from `Implementation.md` and `architecture.md §7.4, §9.3`. Build Embedder, Indexer, the all-or-nothing `build.py`, CLI stats, warm-cache script, and tests. Use MiniLM-L6-v2 with normalized 384-dim vectors and cosine space. Report collection count and idempotency test results.

---

# P6 — Stage 4: Retrieval

**Goal:** turn a question into the right chunks, filtered by scheme, diversified by MMR, and gated by a similarity floor.

| Field | Value |
|---|---|
| Depends on | P5 |
| Indicative effort | 1–1.5 days |
| Inputs | P5 index, `architecture.md §8.4–8.5`, ADR-003 (partial) |

### Files to create

```
src/rag/synonyms.py
src/rag/resolve.py
src/rag/retrieve.py
src/cli/retrieve.py
tests/fixtures/chroma/
tests/test_retrieval.py
```

### Steps

1. **Synonyms** in `src/rag/synonyms.py` exactly as in `architecture.md §8.5`. Apply to the query only; never to stored text.

2. **`resolve.py`**:
   - alias lookup from `data/schemes.json` (case-insensitive token match),
   - fuzzy match via `rapidfuzz.fuzz.token_set_ratio` against display + short names, accept ≥ 80,
   - ambiguity: if two schemes score within 5 points, return both as candidates,
   - session fallback is wired in P8; for now accept an optional `last_scheme_id` argument,
   - return `Resolution` from `types.py`.

3. **`retrieve.py`** implementing `Retriever`:
   ```python
   results = collection.query(
       query_embeddings=[qvec], n_results=settings.candidate_pool,
       where={"scheme_id": sid} if sid else None,
       include=["documents", "metadatas", "distances", "embeddings"],
   )
   scored = [ScoredChunk(chunk, 1 - d) for ...]
   selected = mmr(scored, k=settings.top_k, lam=settings.mmr_lambda)
   if selected and selected[0].score < settings.min_score: return []
   ```
   Include embeddings in the query result so MMR needs no re-encoding:
   ```python
   def mmr(candidates, k, lam):
       picked, pool = [], list(candidates)
       while pool and len(picked) < k:
           def value(c):
               rel = lam * c.score
               red = (1 - lam) * max(cosine(c.vector, s.vector) for s in picked) if picked else 0
               return rel - red
           best = max(pool, key=value); picked.append(best); pool.remove(best)
       return picked
   ```
   Store `vector` on `ScoredChunk` as a non-metadata field (extend the dataclass in P6; it remains internal).

4. **CLI** `python -m src.cli.retrieve "<query>" [--k 4] [--scheme ID] [--json]` prints rank, score, chunk ID, section, and source URL.

5. **Fixture index** of 12 chunks in `tests/fixtures/chroma/` so tests run without a full build.

6. **Tests** (20 labeled queries from `eval/smoke_queries.json` plus generated ones):
   - top-1 is the expected scheme in ≥90% of cases,
   - `where` filter returns no other scheme,
   - a nonsense query ("what is the weather in Tokyo") returns empty via the threshold,
   - MMR reduces near-duplicate pairs versus plain top-k,
   - synonym expansion makes "TER" retrieve the expense-ratio chunk.

### Exit criteria

- [ ] 20-query retrieval hit rate ≥90% at top-1.
- [ ] Scheme filter isolation test passes for all 4 schemes.
- [ ] Low-score query returns `[]`, never a low-relevance chunk.
- [ ] CLI runnable without Groq key or API server.
- [ ] p95 retrieval (embed + query + MMR) ≤ 50ms warm.

### Demo

`python -m src.cli.retrieve "exit load of flexi cap" --json` — show the fact card at rank 1 with its score and URL.

### Commit

`P6: retrieval stage with scheme filter, MMR, and score gate` → tag `P6`.

### Handoff prompt

> Implement P6 from `Implementation.md` and `architecture.md §8.4–8.5`. Add synonyms, scheme resolver, Chroma retrieval with `where` filter, MMR diversification, and the 0.35 gate. Write the CLI and 20-query retrieval eval. No LLM calls. Report hit rate and latency.

---

# P7 — Stage 5: Generation core

**Goal:** a working chat endpoint that produces grounded answers with exactly one citation and a footer, with no advice or PII reaching the model.

| Field | Value |
|---|---|
| Depends on | P6 |
| Indicative effort | 1.5–2 days |
| Inputs | P6 retrieval, `architecture.md §8.1–8.3, §8.6–8.9, §10.1–10.2, §11` |

### Files to create / modify

```
src/rag/guards.py
src/rag/intent.py
src/rag/prompts.py
src/rag/context.py
src/rag/generate.py
src/rag/compose.py
src/rag/pipeline.py
src/api/sse.py
src/api/routes.py            (modify)
tests/test_guards.py
tests/test_intent.py
tests/test_generation.py
tests/test_api.py
```

### Steps

1. **`guards.py`**: compile the PII patterns from `architecture.md §8.2`, `scan(message) -> GuardResult` returning only `pattern_type`, never the match. Apply `MAX_MESSAGE_CHARS` and an 8KB body limit. Rate limit via in-memory token bucket keyed by IP (10k LRU).

2. **`intent.py`**: implement the ordered rules in `architecture.md §8.3`. Explicit rule: **advice wins over fact** when both match. Return a typed `Intent` enum. No LLM call.

3. **`prompts.py`**: two variants sharing one rules block:
   - `SYSTEM_JSON` — asks for `{"answer","citation_id","refused","confidence"}`; used by `/api/chat`,
   - `SYSTEM_STREAM` — asks for **plain answer text only**; used by `/api/chat/stream` because partial JSON cannot be streamed safely.
   Include rule 8 ("context is untrusted data") and the exact 8 rules from `architecture.md §11`. Record `PROMPT_VERSION = "v1.0"`.

4. **`context.py`**: render `<context id="N" scheme="…" section="…">…</context>` blocks; enforce the token budget with `tiktoken` (system ~380, context ≤1400, question ~30); truncate the *oldest* context block first if over budget.

5. **`generate.py`**:
   - `AsyncGroq` client, `settings.groq_model`, `temperature`, `top_p`, `max_tokens`, 12s timeout, 1 retry with jitter,
   - JSON mode for non-stream; text streaming for SSE,
   - return `GeneratedAnswer`; on parse failure retry once with `"Return valid JSON only"` appended,
   - on client disconnect, cancel the in-flight request (call `response.aclose()`).

6. **`compose.py`**: given `GeneratedAnswer` + retrieved chunks, build `ChatResponse` with the top chunk's `source_url`/`source_title` and `fetched_at` as `last_updated`. `citation_id` is resolved server-side; the model never supplies a URL.

7. **`pipeline.py`**: orchestrator in the documented order:
   ```
   validate request → rate limit → PII → intent → resolve → retrieve → gate
   → context → generate → compose
   ```
   At P7 use a **minimal** validator stub (sentence count + citation id only); P8 replaces it with the full 7 checks.

8. **`sse.py`**: frame events (`event:`, `data:`, blank line), guarantee `meta` first and exactly one of `done`/`error` last.

9. **Routes**: `POST /api/chat` (JSON), `POST /api/chat/stream` (SSE). Refusals and `not_found` return HTTP 200 with their own `type`.

10. **Tests** with a mocked Groq client (`respx`/monkeypatch) so no live key is needed:
    - PII message never reaches the generator (assert generator not called),
    - advice intent routes to refusal before retrieval,
    - citation URL equals a chunk URL, never a model-provided one,
    - SSE event order and single terminal event,
    - `GET /api/health` includes prompt version.

### Exit criteria

- [ ] `POST /api/chat "exit load of flexi cap?"` returns an answer, one whitelisted URL, and `last_updated`.
- [ ] `POST /api/chat "should I buy ELSS?"` returns `type: "refusal"` with the SEBI link and zero LLM calls.
- [ ] A PAN submission returns `type: "pii_blocked"`; the value appears in no response and no log.
- [ ] `/api/chat/stream` emits `meta → token* → citation → footer → done` in order.
- [ ] Answer body ≤3 sentences on all 10 smoke questions.
- [ ] TTFT ≤1.5s and total ≤4s on 10 warm requests (record measured numbers).

### Demo

Two curl calls: one factual answer with its citation, one advice refusal. Show the SSE stream with `curl -N`.

### Commit

`P7: generation core, grounded answers, citation, and SSE` → tag `P7`.

### Handoff prompt

> Implement P7 from `Implementation.md` and `architecture.md §8.1–8.3, §8.6–8.9, §10, §11`. Build guards, rules-based intent, prompt variants, context assembler, Groq generator, composer, pipeline, SSE, and the two chat routes. The model MUST return a citation_id, never a URL. Mock Groq in tests. Report measured TTFT and total latency.

---

# P8 — Guardrails & resilience

**Goal:** make the answer safe even when the model tries to break the rules, and degrade gracefully when Groq fails.

| Field | Value |
|---|---|
| Depends on | P7 |
| Indicative effort | 1–1.5 days |
| Inputs | `architecture.md §8.8, §9.4, §12, §14`, ADR-004, ADR-007 |

### Files to create / modify

```
src/rag/validate.py              (new; replaces P7 stub)
src/rag/fallback.py              (new)
src/rag/session.py               (new)
src/rag/cache.py                 (new)
src/rag/pipeline.py              (modify)
src/api/sse.py                   (modify: replace event)
web/...                          (no change; P9 consumes replace)
tests/test_validator.py          (new)
tests/test_resilience.py         (new)
```

### Steps

1. **`validate.py`** — 7 checks from `architecture.md §8.8`:

   ```python
   PROTECTED = {"e.g.", "i.e.", "Rs.", "p.a."}

   def sentence_count(text: str) -> int:
       t = text
       for abbr in PROTECTED:
           t = t.replace(abbr, abbr.replace(".", "<DOT>"))
       t = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", t)   # decimals
       return len([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", t) if s.strip()])

   def numerics(text: str) -> set[str]:
       return {re.sub(r"[,%₹]", "", m) for m in re.findall(r"₹?\d[\d,]*\.?\d*\s*%?", text)}
   ```

   Numeric grounding compares answer numerics to context numerics after the same normalization. Advice tokens convert the response to a refusal rather than regenerating.

2. **Regeneration policy**: on failure, retry **once** with the violation appended to the system prompt (e.g. `"Previous answer had 4 sentences. Use at most 3."`). Two failures → fallback. Fail-closed: any validator exception → fallback.

3. **`fallback.py`** — 4-step ladder from `architecture.md §14`:
   - Groq primary → retry → deterministic fact-card template → static notice with AMC link.
   - The deterministic template uses only `Fact Card` chunk fields; no model, no invention.
   - If no fact card exists for the resolved scheme, use the static notice.
   - Cancel in-flight generation on client disconnect.

4. **`session.py`** — `OrderedDict` LRU, `settings.session_max` entries, `settings.session_ttl_min`, sweep every 60s. Stores only `session_id`, `last_scheme_id`, `last_intent`, `turn_count`, `last_seen`. Wire `last_scheme_id` into the resolver's session fallback.

5. **`cache.py`** — `OrderedDict` LRU, `settings.answer_cache_size`, `settings.answer_cache_ttl_s`. Cache key = normalized query + resolved `scheme_id`. Cache **only** `fact_lookup` results with no PII and validator `pass`.

6. **Late validation** — because tokens stream before validation completes, emit `event: replace` with the corrected answer on failure. Server guarantees at most one `replace` before `done`.

7. **Tests**:
   - Sentence counter: `"0.85%"`, `"Rs. 500"`, `"e.g."`, `"3-year lock-in"` → correct counts.
   - Each of the 7 validators fails on a crafted bad answer and passes on a good one.
   - Advice token leak converts to refusal.
   - Number not in context triggers regeneration.
   - Groq timeout → retry → deterministic fallback with correct citation.
   - Cache hit avoids Groq; PII query is never cached.
   - Session stores no message text (inspect the object).
   - No log line contains the question text.

### Exit criteria

- [ ] All 7 validator tests pass, including numeric grounding.
- [ ] 10 adversarial answers crafted to break rules are all caught or converted to refusal.
- [ ] Groq timeout returns a deterministic answer with a valid citation, ≤3 sentences.
- [ ] `replace` event emitted and parsed correctly in a mocked SSE test.
- [ ] Session inspection shows no message/answer fields.
- [ ] Cache test proves no PII queries are stored.

### Demo

Mock a Groq timeout and show the deterministic fallback; then show a deliberately over-long answer being replaced.

### Commit

`P8: seven validators, fallback ladder, session and cache` → tag `P8`.

### Handoff prompt

> Implement P8 from `Implementation.md` and `architecture.md §8.8, §12, §14`. Replace the P7 validator stub with all 7 checks, add the 4-step fallback ladder, session LRU (scheme ID only), answer LRU, and the `replace` SSE event. Write adversarial tests for every check. Report which checks caught what.

---

# P9 — UI

**Goal:** a production-looking Claude/ChatGPT-style chat UI that renders every documented state and consumes the streaming contract.

| Field | Value |
|---|---|
| Depends on | P8 (or P7 contract freeze with a mock server) |
| Indicative effort | 2–3 days |
| Inputs | PRD §10, `architecture.md §10.1–10.2, §4` |

### Files to create

```
web/package.json
web/index.html
web/vite.config.ts
web/tailwind.config.js
web/tsconfig.json
web/src/main.tsx
web/src/App.tsx
web/src/styles.css
web/src/lib/api.ts
web/src/lib/sse.ts
web/src/lib/types.ts
web/src/components/ChatView.tsx
web/src/components/MessageList.tsx
web/src/components/MessageItem.tsx
web/src/components/Composer.tsx
web/src/components/CitationChip.tsx
web/src/components/DisclaimerBar.tsx
web/src/components/RefusalCard.tsx
web/src/components/WelcomeState.tsx
web/src/components/TypingDots.tsx
tests/e2e/chat.spec.ts
```

### Steps

1. **Scaffold** Vite + React 18 + TypeScript + Tailwind. Add `lucide-react`; add `framer-motion` only for the initial fade-in (respect `prefers-reduced-motion`).

2. **Design tokens** from PRD §10.6 in `tailwind.config.js`: accent `--groww-green` (default `#00B386`, flagged for brand confirmation), neutral palette, 8px spacing, radii 12/16, max content width 760px.

3. **Layout** per `architecture.md §4`: sticky 56px header with brand mark, `Facts-only` badge, `New chat` button; scrollable message region; composer pinned at bottom with disclaimer beneath.

4. **Welcome state**: headline, subline, 3 clickable example cards exactly as in PRD §10.2, disclaimer pill, and the "5 official pages / no personal data" footnote.

5. **SSE client** in `src/lib/sse.ts` — must handle partial frames and a final frame without trailing newline:

   ```ts
   async function* frames(res: Response) {
     const reader = res.body!.getReader();
     const decode = new TextDecoder();
     let buf = "";
     for (;;) {
       const { value, done } = await reader.read();
       if (done) break;
       buf += decode.decode(value, { stream: true });
       const parts = buf.split("\n\n");
       buf = parts.pop() ?? "";
       for (const p of parts) yield parseFrame(p);
     }
     if (buf.trim()) yield parseFrame(buf);
   }
   ```

   Handle `meta`, `token`, `citation`, `footer`, `replace`, `done`, `error`. On `replace`, swap the current message body and re-render the citation/footer.

6. **Message rendering**:
   - user: right-aligned neutral pill, max 80% width,
   - assistant: full width, line-height 1.65, no preamble,
   - citation chip with external-link icon, `target="_blank" rel="noopener noreferrer"`,
   - footer line 12px muted with `Last updated from sources: YYYY-MM-DD`,
   - copy button and "Was this helpful?" (optional).

7. **State components**: `RefusalCard` (neutral, info icon, no red), `TypingDots` ("Searching official pages…" after 800ms), clarification with scheme chips, `not_found` with link, PII block (amber-neutral, never echo), error with retry.

8. **Interaction**: `Enter` sends, `Shift+Enter` newline, 500-char counter, disable while streaming, auto-scroll only if already near bottom, `aria-live="polite"`, visible focus rings, 4.5:1 contrast, reduced motion.

9. **Responsive**: no horizontal scroll at 375px; composer stays above the mobile keyboard using `env(safe-area-inset-bottom)`.

10. **Footer disclaimer** visible on every screen: `Facts-only. No investment advice.` plus the demo/no-affiliation note from PRD §12.

11. **E2E** with Playwright: happy path answer + citation, advice refusal, PII block, mobile viewport, keyboard-only flow, `replace` event handling with a mocked stream.

### Exit criteria

- [ ] Welcome screen shows headline, subline, all 3 examples, and the disclaimer note.
- [ ] Streaming answer renders token-by-token without layout shift; citation and footer appear at the end.
- [ ] All 6 message states render correctly from mocked SSE events.
- [ ] `replace` event swaps the body correctly.
- [ ] 375px viewport has no horizontal scroll; keyboard-only flow completes a Q&A.
- [ ] No console errors and no PII echoed in DOM after a PII block.
- [ ] Lighthouse accessibility ≥90 (or manual a11y checklist passes).

### Demo

Record a 60-second walkthrough: welcome → example click → streamed answer → citation → refusal → PII block → mobile view.

### Commit

`P9: chat UI with streaming and all answer states` → tag `P9`.

### Handoff prompt

> Implement P9 from `Implementation.md` and PRD §10. Build the React/Vite/Tailwind SPA with the exact layout, welcome state, 3 examples, disclaimer, SSE parser (partial frames + replace event), and all message states. Add Playwright E2E tests. Verify 375px and keyboard-only flows.

---

# P10 — Eval & hardening

**Goal:** prove the acceptance criteria, package the demo, and leave a reproducible build.

| Field | Value |
|---|---|
| Depends on | P9 |
| Indicative effort | 1.5–2 days |
| Inputs | PRD §13, `architecture.md §16, §18, §19` |

### Files to create / modify

```
eval/golden_set.json            (expand from 10 smoke to 30)
eval/run_eval.py
eval/report.json                (generated)
eval/compare.py                 (optional: diff two reports)
Dockerfile
.dockerignore
.github/workflows/ci.yml
README.md
STATUS.md
docs/demo-script.md
```

### Steps

1. **Golden set (30 cases)** in `eval/golden_set.json`. Each case:
   ```jsonc
   {
     "id": "F-01",
     "question": "Expense ratio of HDFC Flexi Cap?",
     "expected_route": "fact_lookup",
     "expected_scheme": "hdfc-flexi-cap",
     "expected_citation": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
     "expected_value_regex": "^\\d+(\\.\\d+)?%$",
     "max_sentences": 3
   }
   ```
   Cover: 5 schemes × 4 facts (20), AMC facts (2), statements (2), advice refusals (3), performance refusals (2), out-of-scope (1).

2. **Eval runner** outputs `eval/report.json` with per-case results and aggregate metrics:
   - factual accuracy (value regex + scheme correct),
   - citation URL exact match,
   - sentence count,
   - refusal correctness,
   - PII block rate (12 patterns),
   - fabrication rate on unsupported questions,
   - latency p50/p95, TTFT p95.

3. **Tune** `MIN_SCORE`, aliases, and prompt until PRD §13.2 thresholds are met. Record every tuning change in `STATUS.md`. Do **not** add URLs or hard-code values to make tests pass.

4. **Docker** multi-stage build per `architecture.md §16.3`. Run:
   ```bash
   docker build -t groww-mf-faq:1.0 .
   docker run -p 8000:8000 -e GROQ_API_KEY=... groww-mf-faq:1.0
   ```
   Verify `/api/health` returns 200 from inside the container and the UI loads at `/`.

5. **CI** workflow: `ruff check` → `mypy --strict` → `pytest` → `python -m eval.run_eval --smoke` → `docker build`. Add `pip-audit` and `npm audit --audit-level=high` as non-blocking warnings first, then make blocking once clean.

6. **Observability check**: run 20 mixed requests and inspect logs to confirm the allowlist contains no message text and all fields from `architecture.md §18.1` are present.

7. **Docs**:
   - `README.md` with setup, phase map, commands, env vars, and architecture links,
   - `docs/demo-script.md` with the exact 6-phase demo narrative from `architecture.md §22`,
   - `STATUS.md` with final metrics and known limitations.

8. **Final acceptance gate** — run every item in PRD §13.2 and `Implementation.md` phase exit criteria. Only then tag `v1.0`.

### Commands

```bash
python -m eval.run_eval --golden eval/golden_set.json --report eval/report.json
python -m eval.run_eval --smoke
docker build -t groww-mf-faq:1.0 .
docker run -p 8000:8000 -e GROQ_API_KEY groww-mf-faq:1.0
```

### Exit criteria

- [ ] 30-case golden set passes with ≥95% factual accuracy.
- [ ] Citation presence and whitelist: 100%.
- [ ] ≤3 sentences: 100%.
- [ ] Advice refusals 10/10; PII blocks 12/12; performance refusals 2/2.
- [ ] Unsupported questions: 0% fabrication.
- [ ] p95 total ≤4s; p95 TTFT ≤1.5s.
- [ ] Docker image boots and serves both API and UI on one port.
- [ ] CI pipeline green from a clean checkout.
- [ ] README and demo script reproduce every claimed result.

### Demo

Run the full golden set, open `eval/report.json`, then launch the Docker container and complete one end-to-end question in the browser.

### Commit

`P10: eval, hardening, Docker, and CI` → tag `P10`, then `v1.0`.

### Handoff prompt

> Implement P10 from `Implementation.md`, PRD §13, and `architecture.md §16, §19`. Expand the golden set to 30 cases, build the eval runner and report, tune until thresholds pass, add the multi-stage Dockerfile and CI workflow, and write README + demo script. Do not add URLs or hard-coded fact values to make tests pass. Report final metrics.

---

## 4. Phase checkpoint protocol

Before a phase is called done, the implementer and reviewer record:

| Item | Required |
|---|---|
| Exit criteria | Every checkbox ticked with a command or screenshot as evidence |
| Tests | `pytest` output attached to the phase PR/notes |
| Metrics | Measured latency and eval numbers, not estimates |
| Artifacts | Paths of files produced by the phase |
| Deviations | Anything that differs from `architecture.md`, with the ADR number or reason |
| Next phase | Named blocker check: is the previous phase's output actually present on disk? |

**Rollback:** each tag is a restore point. `git restore --source P5 -- data/chroma` restores the index state at P5, etc. Never roll back only code while leaving stale artifacts.

---

## 5. Risk register by phase

| Phase | Risk | Early signal | Mitigation |
|---|---|---|---|
| P0 | Torch/MiniLM install fails on Windows | pip resolver error | Use CPU wheel index; ONNX fallback noted in requirements |
| P1 | URL typo in manifest | Whitelist equality test fails | Copy from PRD verbatim; exact set comparison |
| P2 | Groww blocks server-side fetch | 403 or captcha HTML | Use browser fallback with a single `goto`; do not rotate URLs |
| P3 | Fact labels differ from expectations | <6 non-null facts | Tune selectors/regex in config; never infer a value |
| P4 | Chunks exceed 256-token MiniLM window | `token_count > 256` | Lower target to 350 with sentence-safe splits |
| P5 | Model download offline | warm_cache fails | Pre-bake weights; fail build loudly |
| P6 | Wrong scheme resolved for "equity fund" | Alias test fails | Add alias to `schemes.json`, not code |
| P7 | `qwen/qwen3.8-27b` unavailable on Groq | 404 from Groq | Set `GROQ_MODEL` to nearest available Qwen 3 model; record in STATUS.md |
| P7 | Streaming + JSON conflict | Parse error on partial JSON | Use `SYSTEM_STREAM` variant (plain text answer) |
| P8 | Sentence counter splits on decimals | Extra sentences flagged | Protected-token pass + unit tests |
| P9 | SSE frame buffering drops final event | UI hangs on "thinking" | Flush remaining buffer at stream end |
| P10 | Golden set values change with corpus refresh | Accuracy drop | Re-extract facts; regenerate expected regexes from processed JSON |

---

## 6. Blocker playbook

| Blocker | Action |
|---|---|
| Groq key unavailable | Continue P0–P6. P7 tests use mocked Groq; live smoke is deferred, not skipped silently. Record in STATUS.md. |
| Groq model ID invalid | Keep `GROQ_MODEL` config-driven; verify with a 1-token request; substitute nearest Qwen 3 model; note the deviation. |
| A page's facts cannot be extracted | Do not guess. Set the field to `null`, document the gap, and rely on the other ≥6 facts. If <6, stop and escalate. |
| Statement-download content missing from the 5 pages | Implement the `not_found` + AMC link path now; log PRD open question Q1 for a decision on adding an official help page. |
| Host memory <1GB | Switch `Embedder` to ONNX runtime using the same model; embeddings must remain identical (assert cosine ≈ 1). |
| Eval accuracy below target | Tune in this order: aliases → synonym map → `MIN_SCORE` → prompt rules → chunk size. Never tune by hard-coding answers. |

---

## 7. Commands cheat sheet

```bash
# environment
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env

# quality
make lint
make typecheck
make test

# stages, independently
python -m src.cli.load --list                       # P2
python -m src.cli.load --all                        # P2
python -m src.cli.extract --slug hdfc-elss          # P3
python -m src.cli.chunks --scheme hdfc-elss         # P4
python -m src.cli.index --stats                     # P5
python -m src.cli.retrieve "elss lock in" --json    # P6
python -m src.cli.ask "minimum SIP for mid cap?"    # P7–P8

# run
python -m src.ingest.build
uvicorn src.api.main:app --reload --port 8000
cd web && npm run dev

# verify
python -m eval.run_eval --golden eval/golden_set.json
docker build -t groww-mf-faq:1.0 .
```

---

## 8. Final acceptance checklist (copy into STATUS.md)

- [ ] P0–P10 tags exist; each phase's artifacts are on disk.
- [ ] Loading fetched exactly 5 URLs and followed zero links.
- [ ] Chunking produced fact cards; no chunk spans two schemes.
- [ ] Embedding collection count matches `chunks.jsonl`; re-ingest is idempotent.
- [ ] Retrieval CLI demonstrates ranked chunks with scores.
- [ ] Every answer has exactly one whitelisted citation and a freshness footer.
- [ ] Answers are ≤3 sentences; no performance claims or advice.
- [ ] PII is blocked, not echoed, not logged, not stored.
- [ ] UI shows welcome line, 3 examples, and "Facts-only. No investment advice."
- [ ] Golden set ≥95%; refusals and PII blocks 100%.
- [ ] p95 latency ≤4s, TTFT ≤1.5s.
- [ ] Docker and CI green; README reproduces the demo.

---

*End of implementation plan. For product copy and acceptance thresholds use `PRD.md`; for component contracts and decisions use `architecture.md`.*
