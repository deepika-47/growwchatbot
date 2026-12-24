# Groww MF FAQ Assistant

A facts-only assistant for five HDFC Mutual Fund scheme pages plus the HDFC AMC page. It answers static factual fields (expense ratio, exit load, minimum SIP, lock-in period, riskometer, benchmark, AMC facts), refuses investment advice, performance claims and out-of-scope requests, and blocks PII without echoing or logging it.

- Product requirements: [`PRD.md`](PRD.md)
- Architecture: [`architecture.md`](architecture.md)
- Phase plan and acceptance: [`Implementation.md`](Implementation.md)
- Final results and limitations: [`STATUS.md`](STATUS.md)
- 6-phase walkthrough: [`docs/demo-script.md`](docs/demo-script.md)

## Architecture at a glance

1. **Frozen corpus** (`data/processed/*.json`, `data/chunks/chunks.jsonl`): exactly five URLs from `corpus.yaml`, no link following.
2. **Retrieval** (`src/rag/retrieve.py`): precomputed 384-dim MiniLM vectors in `data/chunks/chunks_vectors.json` with cosine + MMR and Fact Card promotion. For Vercel/serverless (no `sentence-transformers`), the same file powers a pure-Python BM25 fallback. Set `USE_CHROMA=true` for local Chroma parity.
3. **Generation** (`src/rag/generate.py`): Groq streaming JSON with citation IDs (never URLs), deterministic static fallback when the provider fails.
4. **Guards & validation** (`src/rag/guards.py`, `src/rag/validate.py`): PII patterns, ≤3 sentences, whitelisted single citation, freshness footer, no advice or volatile performance claims.
5. **API + UI** (`src/api/main.py`, `web/`): FastAPI SSE endpoints (`/api/chat/stream`, `/api/health`, `/api/schemes`, `/api/sources`) serving the built React UI on one port.

## Setup

```bash
# Python 3.11+ and Node 20+
python -m venv .venv
.venv\Scripts\activate            # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

copy .env.example .env            # set GROQ_API_KEY
npm --prefix web ci
npm --prefix web run build

# Build the frozen corpus (optional: processed/, chunks/, vectors and Chroma are committed)
python -m src.ingest.build
python -m src.ingest.export_vectors
```

## Run locally

```bash
# One-port API + UI (FastAPI serves web/dist)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/ and http://127.0.0.1:8000/api/health

# Or split dev mode: API on :8000, Vite UI on :5173 (proxies /api)
cd web && npm run dev
```

If port 8000 is already in use locally, pass `--port 8001`.

## Commands

| Task | Command |
|---|---|
| Lint & format | `python -m ruff check src tests eval/run_eval.py api` and `python -m ruff format --check src tests eval/run_eval.py api` |
| Typecheck | `python -m mypy --strict src/rag src/config.py src/api/sse.py src/api/main.py` |
| Unit/integration tests | `python -m pytest -q` |
| Eval smoke (CI) | `python -m eval.run_eval --mode offline --smoke` |
| Full offline eval | `python -m eval.run_eval --mode offline --golden eval/golden_set.json --report eval/report.json` |
| Live eval (Groq) | `python -m eval.run_eval --mode live --golden eval/golden_set.json` |
| Compare reports | `python eval/compare.py eval/report.json other_report.json` |
| Retrieval CLI | `python -m src.cli.retrieve "exit load flexi cap"` |
| Ask CLI | `python -m src.cli.ask "minimum SIP for ELSS?"` |
| UI build & E2E | `npm --prefix web run build` and `npm --prefix web run test:e2e` |
| Docker image | `docker build -t groww-mf-assistant:1.0 .` |

`make lint`, `make typecheck`, `make test`, `make eval`, `make serve` are also available.

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | required | Server-side Groq API key |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq chat model |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Precomputed embedding model |
| `PRECOMPUTED_CHUNKS_PATH` | `data/chunks/chunks_vectors.json` | Serverless-safe chunk vectors |
| `USE_CHROMA` | `false` | `true` uses local Chroma index instead |
| `TOP_K` / `CANDIDATE_POOL` / `MIN_SCORE` / `MMR_LAMBDA` | `4` / `12` / `0.35` / `0.7` | Retrieval controls |
| `ALLOWED_ORIGINS` | `http://localhost:5173` | Comma-separated CORS origins (split deploy only) |
| `LOG_LEVEL` | `info` | Structured JSON log level |

Structured logs include only the §18.1 allowlisted fields (`ts`, `level`, `event`, `request_id`, `route`, `intent`, `scheme_id`, `resolution_source`, `top_score`, `chunk_ids`, `retrieved`, `validator`, `regenerated`, `latency_ms`, `ttft_ms`, `model`, `tokens_in`, `tokens_out`, `status`, `pattern_type`). User messages, answers, IPs and user agents are never logged.

## Deployment

### Vercel (single project, Services mode, same-origin)

- Root `vercel.json` uses Vercel Services: `app` (`root: "."`, `framework: "fastapi"`, `entrypoint: "src.api.main:app"`) and `web` (`root: "web"`, `framework: "vite"`), with top-level rewrites `/api/(.*)` → `app` and `/(.*)` → `web`. No service bindings are needed because the browser calls same-origin `/api/*`.
- The `app` service overrides `installCommand` with `pip install -r api/requirements.txt` (slim runtime: no torch/Chroma/sentence-transformers), sets `maxDuration: 60`, and uses `includeFiles` glob `data/{chunks/chunks_vectors.json,schemes.json,processed/**}` so the precomputed vectors and fact sources are in the function bundle.
- Set `GROQ_API_KEY` in Vercel Project Settings → Environment Variables. `VITE_API_BASE_URL` can stay empty for same-origin calls; `web/vercel.json` carries the standalone Vite config.
- For a split deploy (Vercel UI + external Python backend), set `VITE_API_BASE_URL` at build time and add the Vercel origin to backend `ALLOWED_ORIGINS`.

### Docker (one container, API + UI on :8000)

`Dockerfile` follows `architecture.md §16.3`: Node builds `web/dist`, Python installs `requirements.txt`, copies `src/`, `data/` and `web/dist`, and warms the MiniLM cache. `GROQ_API_KEY` is supplied at container run time. `GET /api/health` returns `200` once the index is ready.

### Render (Docker Web Service)

Use the repo `deepika-47/growwchatbot`, branch `main`, Language **Docker**, Root Directory blank. In **Advanced → Dockerfile Path**, set `Dockerfile.render`: it builds the same API+UI container with `api/requirements.txt` (no torch/Chroma/MiniLM), so it fits a 512 MB Free instance and uses precomputed vectors. Add env vars `GROQ_API_KEY` = your Groq key and `PORT` = `8000`. Health check path: `/api/health`. The default root `Dockerfile` also works on paid plans with more build memory.

## Evaluation & observability

`eval/golden_set.json` has 30 cases (20 scheme facts, 2 AMC facts, 2 statement requests, 3 advice refusals, 2 performance refusals, 1 out-of-scope) plus PII and unsupported probes. `eval/report.json` records the full offline run; `eval/observability.log` contains structured allowlisted logs from 20 mixed live requests. See [`STATUS.md`](STATUS.md) for the final metrics and known limitations.
