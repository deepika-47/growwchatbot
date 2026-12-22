# Status — Groww MF FAQ Assistant (P0–P10)

## Phase summary

| Phase | Deliverable | Status |
|---|---|---|
| P0 | Repo, config, fixtures, guards skeleton | Complete |
| P1 | Loading exactly 5 frozen URLs | Complete |
| P2 | Chunking and Fact Cards | Complete |
| P3 | MiniLM embeddings + Chroma index | Complete |
| P4 | Retrieval CLI, synonym expansion, MMR | Complete |
| P5 | Answer CLI, Groq generation, validation, fallback | Complete |
| P6 | FastAPI SSE API + React UI | Complete |
| P7 | Hardening, sessions, cache, rate limit, PII, allowlist logs | Complete |
| P8 | Browser E2E suite (8 tests) | Complete |
| P9 | Retrieval tuning, context budgeting, observability | Complete |
| P10 | 30-case eval, gates, Dockerfile, CI, docs, Vercel deployment | Complete |

## Final evaluation metrics (`eval/report.json`, offline mode, 30 cases)

| Metric | Result | Gate |
|---|---|---|
| Factual accuracy | **1.0000** (30/30) | ≥ 0.95 |
| Citation presence / whitelist | **1.0000 / 1.0000** | 1.00 |
| Sentence count compliance (≤3) | **1.0000** | 1.00 |
| Footer presence | **1.0000** | 1.00 |
| Advice refusals | **3/3** + 10/10 probe variants | 10/10 |
| PII blocks | **12/12** probe variants | 12/12 |
| Performance refusals | **2/2** | 2/2 |
| Unsupported fabrication | **0** | 0 |
| p95 latency | **48.0 ms** (offline) | ≤ 4000 ms |
| p95 TTFT | **46.1 ms** (offline) | ≤ 1500 ms |
| Observability allowlist | **pass** (0 violations, 0 PII in logs) | pass |
| All gates | **true** | true |

The offline eval uses `CorpusGenerator` (deterministic, reads fact values verbatim from retrieved context) so it measures retrieval, resolution, validation, citation and composition without depending on Groq. `python -m eval.run_eval --mode live` exercises the real Groq model. The slim serverless fallback (BM25 with `sentence-transformers` unavailable) also passes all gates: accuracy 1.0, citation 1.0, p95 32.9 ms.

## Verification evidence

- `python -m pytest -q` → **173 passed**
- `python -m ruff check src tests eval/run_eval.py api` → **All checks passed**
- `python -m ruff format --check src tests eval/run_eval.py api` → **60 files already formatted**
- `python -m mypy --strict src/rag src/config.py src/api/sse.py src/api/main.py` (+ typed test files) → **Success: no issues found**
- `python -m eval.run_eval --mode offline --smoke` → `accuracy=1.0 citation=1.0 sentences=1.0`, exit 0
- `python -m eval.run_eval --mode offline --golden eval/golden_set.json --report eval/report.json` → `gates=True`
- `npm --prefix web run build` → built (`dist/index.html`, 271 kB JS)
- `npm --prefix web run test:e2e` → **8 passed**
- `python -m pip check` → `No broken requirements found`
- `npm audit --audit-level=high` (in `web`) → `found 0 vulnerabilities`
- Live local API smoke (`http://127.0.0.1:8001/api/health` → `200`, `/` → UI) and **20 mixed live requests** logged to `eval/observability.log`: **84 structured JSON lines**, all §18.1 fields present, 0 allowlist violations, 0 PII values in logs.

## Tuning and production fixes recorded

1. `src/rag/retrieve.py`: `get_retriever()` selects precomputed vectors by default for Vercel/serverless, Chroma when `USE_CHROMA=true`; added pure-Python BM25 fallback when the embedding runtime is absent; `top_k` default respected.
2. `src/rag/context.py`: preserve promoted Fact Card; drop least question-relevant chunks first under token budget (oldest-first tie-break).
3. `src/rag/validate.py`: normalize sentence-final numeric punctuation.
4. `src/rag/compose.py` / `src/rag/pipeline.py`: statement-help link-out composition and allowlisted per-turn structured logging.
5. `src/api/main.py`: lifespan checks Chroma only when `USE_CHROMA=true`, otherwise reads precomputed vector count; serves `web/dist` with SPA fallback on one port.
6. `src/ingest/export_vectors.py`: reproducible export of `data/chunks/chunks_vectors.json` (80 chunks, dim 384).
7. Vercel Services: `vercel.json` (`app` = FastAPI at `.`, `web` = Vite at `web/`, public `/api/(.*)` → `app` and `/(.*)` → `web`, no bindings), `api/requirements.txt` (slim runtime via `app.installCommand`), `api/index.py` (alternative file-based `/api` entrypoint), `web/vercel.json` (standalone frontend deploy). CI: `.github/workflows/ci.yml` (`ruff` → `mypy --strict` → `pytest` → eval smoke → `docker build`, plus non-blocking `pip-audit` and `npm audit --audit-level=high`).

## Known limitations

- **Docker build** was not executed locally (Docker CLI is not installed on this machine); `.github/workflows/ci.yml` runs `docker build -t groww-mf-assistant:ci .` on `ubuntu-latest`.
- **Live Groq latency** varies with provider load and rate limits; the first live request after idle can exceed the 1.5 s TTFT target, and bursts above ~20 requests/min may trigger provider throttling (the app degrades gracefully to a static grounded fallback). Offline eval gates measure the deterministic path.
- **Vercel Hobby plan** limits function memory/duration; `vercel.json` sets `maxDuration: 60` on the `app` service, and production traffic may require a Pro plan (or a dedicated Python host) for more memory/concurrency.
- Port 8000 was occupied by another local service during verification, so the local smoke ran on port 8001; the container exposes 8000 as specified.
