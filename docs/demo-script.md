# Demo script (maps to PRD §14 and `architecture.md §22`)

Prerequisites: `pip install -r requirements.txt -r requirements-dev.txt`, `copy .env.example .env` with `GROQ_API_KEY`, `npm --prefix web ci && npm --prefix web run build`.

## Phase 1 — Loading

```bash
python -m src.cli.chunks --help
python -c "import json,glob; print(len(glob.glob('data/processed/*.json'))); print(sorted(json.load(open(p))['scheme_id'] for p in glob.glob('data/processed/*.json')))"
```

**Show:** `data/processed/*.json` — 6 entries (5 HDFC schemes + HDFC AMC), `fetched_at`, and the extracted fact fields.

**Proves:** Loading fetched exactly the 5 allowlisted URLs from `corpus.yaml` and followed zero links; no performance or advice fields were retained.

## Phase 2 — Chunking

```bash
python -m src.cli.chunks --scheme hdfc-flexi-cap
head -n 3 data/chunks/chunks.jsonl
```

**Show:** `Fact Card` chunk with `label: value` lines and per-section chunks; `scheme_id` is uniform within every chunk.

**Proves:** Chunking preserved label→value pairs and no chunk spans two schemes.

## Phase 3 — Embedding

```bash
python -c "from src.ingest.index import Indexer; from src.config import get_retrieval_settings; print(Indexer(get_retrieval_settings()).stats())"
```

**Show:** `collection.count()` (80) matching `chunks.jsonl`, and a raw MiniLM similarity query returning chunk IDs and scores.

**Proves:** Embeddings are real, searchable, precomputed in `data/chunks/chunks_vectors.json`, and re-ingest is idempotent.

## Phase 4 — Retrieval

```bash
python -m src.cli.retrieve "exit load flexi cap"
```

**Show:** Ranked chunks with scores; `hdfc-flexi-cap__fact-card__000` promoted to the lead result, whitelisted source URLs only.

**Proves:** Synonym expansion, similarity floor, Fact Card promotion and MMR work together.

## Phase 5 — Generation

```bash
python -m src.cli.ask "minimum SIP for ELSS?"
python -m src.cli.ask "Should I invest in HDFC ELSS?"
```

**Show:** A bounded answer (≤3 sentences) with exactly one whitelisted citation `[1]` and a freshness footer; then a neutral facts-only refusal for the advice question.

**Proves:** Generation is grounded in retrieved context, never emits URLs from the model, and refuses advice/performance claims without fabricating numbers.

## Phase 6 — Product UI

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000/
```

**Show:** Welcome line, 3 example prompts, "Facts-only. No investment advice.", streaming SSE answer with citation and footer, then an advice refusal and a PII block that never echoes the submitted value.

**Proves:** The single-container API+UI experience works end-to-end with the §18.1 allowlisted structured logs.

## P10 — Evaluation, packaging and deploy

```bash
python -m pytest -q
python -m eval.run_eval --mode offline --golden eval/golden_set.json --report eval/report.json
npm --prefix web run test:e2e
docker build -t groww-mf-assistant:1.0 .
```

**Show:** 173 tests passing, 30/30 golden cases and `gates=True` in `eval/report.json`, allowlisted logs in `eval/observability.log`, and a one-port container serving `/` and `/api/health`. On Vercel, `vercel.json` Services (`app` → `src.api.main:app`, `web` → Vite) + `api/requirements.txt` serve the same UI and API with precomputed vectors and no `torch`/`chromadb` in the function.
