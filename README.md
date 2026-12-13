# CustomerMind AI

**Intelligent Customer Support & Business Analytics**

CustomerMind AI is a portfolio-stage support intelligence application. It
combines source-grounded document search, ticket classification, customer
analytics, and editable AI reply drafts behind a FastAPI API and a Streamlit
workspace.

> **Project status:** Local-development and demonstration project, not
> production-ready. Protected API routes require a shared bearer token, but the
> application has no user identities, roles, or tenant isolation. Keep services
> on trusted networks until deployment security and operational safeguards are
> implemented and tested.

## Product capabilities

The Streamlit workspace has nine pages:

1. **Overview Dashboard** — database-backed ticket KPIs, sentiment, category
   distribution, trends, recent tickets, and observed/emerging issues.
2. **AI Support Assistant** — ask questions against indexed documents and
   inspect cited sources and page references; the assistant reports when its
   evidence is insufficient.
3. **Ticket Management** — search and filter tickets, review customer and
   conversation details, create tickets, and update ticket status.
4. **Ticket Intelligence** — review category, sentiment, priority, and
   department predictions with per-field confidence and manual overrides.
5. **Business Analytics** — ticket volume, resolution time, category, priority,
   sentiment, workload, and issue-pattern reports from stored records.
6. **Knowledge Base** — upload PDF/DOCX files, inspect indexing status, search
   indexed content, and safely remove documents and their vectors.
7. **AI Reply Generator** — draft replies using ticket/customer context and
   retrieved sources; edit and approve drafts. It does not send messages.
8. **RAG Evaluation Lab** — run the fixed evaluation dataset and inspect
   retrieval, answer, faithfulness, citation, and context metrics separately.
9. **Settings** — select Groq or Ollama, configure models and retrieval
   parameters, and check provider connectivity without displaying API keys.

Dashboard and analytics values come from the configured database. The optional
seed script creates clearly marked synthetic demo records using reserved
`example.test` addresses; it refuses to seed production environments.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit workspace] -->|HTTP / JSON| API[FastAPI REST API]
    API --> DB[(SQLite / SQLAlchemy)]
    API --> SERVICES[Application services]
    SERVICES --> INTEL[Ticket intelligence and analytics]
    SERVICES --> RAG[RAG pipeline]
    RAG --> DOCS[PDF / DOCX processing]
    RAG --> EMBED[FastEmbed embeddings]
    RAG --> VECTOR[(Persistent local Qdrant)]
    RAG --> LLM{LLM provider}
    LLM --> GROQ[Groq Cloud]
    LLM --> OLLAMA[Reachable Ollama service]
```

The frontend calls the backend API rather than querying the database or
invoking AI services directly. FastAPI owns validation, service orchestration,
and persistence. Document ingestion retains source names, hashes, chunk
metadata, and PDF page numbers. Hybrid retrieval combines dense search and
BM25 with reciprocal-rank fusion; the answer pipeline validates cited source
identifiers before returning citations.

## Repository layout

```text
.
├── .github/workflows/ci.yml    # GitHub Actions quality and test checks
├── ai_engine/
│   ├── analytics/              # Database-backed analytics and issue discovery
│   ├── evaluation/             # Repeatable RAG evaluation
│   ├── llm/                    # Groq/Ollama provider interface and clients
│   ├── rag/                    # Extraction, ingestion, retrieval, citations
│   ├── replies/                # Contextual, human-reviewed reply drafts
│   └── ticket_intelligence/    # Local ticket classification baseline
├── backend/
│   ├── api/routes/             # REST endpoint modules
│   ├── dependencies/           # Runtime and database dependencies
│   └── schemas/                # Request and response validation
├── data/
│   └── evaluation_dataset/     # Fixed, synthetic RAG evaluation cases
├── database/
│   ├── repositories/           # Customer, ticket, conversation, document
│   └── models.py               # SQLAlchemy models and relationships
├── frontend/
│   ├── components/             # Shared Streamlit UI components
│   └── views/                  # The nine application pages
├── scripts/                    # Development data utilities
├── tests/
│   ├── integration/            # API, RAG, and frontend smoke workflows
│   └── unit/                   # Database, schemas, providers, and services
├── compose.yaml
├── Dockerfile
├── requirements.txt
└── README.md
```

Local databases, uploaded content, Qdrant files, logs, environments, and model
artifacts are runtime data and are excluded from source control and Docker build
contexts.

## Requirements

- Python **3.13** (see `.python-version`)
- Windows PowerShell, macOS, or Linux for local development
- Network access on first use to install Python packages and download the
  configured FastEmbed model
- Docker Engine with the Compose plugin for the containerized option
- Optional: a Groq API key, or an Ollama service reachable from the API process

Dependencies are declared in `requirements.txt` with bounded version ranges.
There is not currently a lockfile; installations may resolve newer compatible
versions within those ranges.

## Local setup (Windows PowerShell)

From the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` for the provider you intend to use. The sample defaults to Ollama
and does not contain credentials. Generate an API access token and add it to
`.env`:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Set `API_ACCESS_TOKEN` to the generated value. Protected API endpoints require
this shared bearer token; `/api/health` is intentionally public for service
health checks. The Streamlit server reads the local `.env` and attaches the
token to its backend requests; the token is not sent to the browser. For Groq,
set `LLM_PROVIDER=groq` and add `GROQ_API_KEY` locally. Never commit `.env` or
paste credentials into logs, screenshots, or issue reports.

Initialize the database and (optionally) add synthetic demo records:

```powershell
python -m database.init_db
python -m scripts.seed_db
```

The seed command is optional and is restricted to development/test
environments. It creates synthetic customer and ticket records only; it does
not add fake production records.

Start the API and frontend in separate terminals:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open <http://127.0.0.1:8501>. The API health check is
<http://127.0.0.1:8000/api/health>, interactive API documentation is
<http://127.0.0.1:8000/docs>, and the OpenAPI schema is
<http://127.0.0.1:8000/openapi.json>. Set `CUSTOMERMIND_API_URL` if the frontend
needs to use a different backend base URL; its default is
`http://127.0.0.1:8000/api`.

## Configuration

`.env.example` documents the supported environment variables. Important
settings include:

| Variable | Purpose |
|---|---|
| `APP_ENV` | Environment label; use `development` locally |
| `DEBUG` | Defaults to `false`; debug is rejected outside development/test |
| `LLM_PROVIDER` | `groq` or `ollama` |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq credentials and model selection |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Ollama endpoint and model |
| `DATABASE_URL` | SQLAlchemy database connection |
| `QDRANT_MODE`, `QDRANT_PATH`, `QDRANT_URL` | Local persistent or server Qdrant |
| `EMBEDDING_MODEL`, `EMBEDDING_BATCH_SIZE` | Embedding model and batch size |
| `MAX_UPLOAD_SIZE_BYTES` | Maximum accepted upload size |
| `CHUNK_SIZE_CHARS`, `CHUNK_OVERLAP_CHARS` | Document chunking parameters |
| `TOP_K`, `RERANK_TOP_K`, `MAX_CONTEXT_CHARS` | Retrieval/context limits |

The API settings response reports whether a Groq key is configured, never its
value. Local Qdrant data is persistent under `data/qdrant/` by default. The
default embedding model is `BAAI/bge-small-en-v1.5`; its weights may be
downloaded on first use.

### Ollama connectivity

Ollama must be reachable **from the process running the FastAPI backend**. A
cloud deployment cannot automatically reach Ollama on a developer's personal
laptop. With Docker Desktop on a developer machine, configure
`OLLAMA_BASE_URL=http://host.docker.internal:11434` only when the host Ollama
service is listening and reachable there. For remote deployment, configure a
secured, reachable Ollama endpoint or use a cloud provider; do not expose an
unauthenticated Ollama service to the public internet.

## Docker Compose

First create the local environment file:

```powershell
Copy-Item .env.example .env
```

Generate and set `API_ACCESS_TOKEN` in `.env` as described above, configure the
provider, then start the application:

```powershell
docker compose up --build
```

The UI is at <http://127.0.0.1:8501>, the API at
<http://127.0.0.1:8000>, and Swagger at <http://127.0.0.1:8000/docs>. Compose
publishes both ports on loopback only and persists SQLite/Qdrant runtime files
in the `app-data` volume. Embedding model cache is kept in `model-cache`.
Stop the services with `docker compose down`; named volumes are retained.

The Compose API uses `/app/data/customermind.db` and `/app/data/qdrant`, so
container data is separate from local-development data. Set
`OLLAMA_BASE_URL` in the Compose `.env` file to a host-reachable URL if using
host Ollama. The Docker configuration is intended for local demonstration, not
as a hardened public deployment.

## REST API

All application endpoints are under `/api`. The main resource groups include:

- `/health`, `/dashboard`, `/analytics`
- `/customers`, `/tickets`, `/conversations`
- `/tickets/{ticket_id}/analysis` and `/tickets/{ticket_id}/overrides`
- `/chat`
- `/documents`, `/documents/upload`, `/documents/search`
- `/replies` and `/replies/{draft_id}/approve`
- `/evaluation/dataset`, `/evaluation/run`, `/evaluation/history`
- `/settings` and `/settings/test-provider`

FastAPI generates the complete interactive endpoint schema and request/response
models at `/docs` and `/openapi.json`. The API returns structured validation
and request errors. All application endpoints except `/api/health` require the
configured `Authorization: Bearer <API_ACCESS_TOKEN>` header. The token is
shared by the local Streamlit server and is not an end-user identity or role
system. Keep loopback binding; do not expose the services through a reverse
proxy until user-level access control and deployment protections are added.

## Testing and quality checks

Run the full offline suite and code checks from the project root:

```powershell
python -m pytest -q
python -m pip check
python -m ruff check backend frontend database tests
python -m ruff format --check backend frontend database tests
```

Tests use isolated databases, deterministic local embeddings, test providers,
and local Qdrant where applicable. Integration coverage includes document
upload/indexing, cited question answering, ticket creation and analysis,
conversation context, reply editing/approval, analytics, evaluation, API
validation, and the nine-page Streamlit smoke test. Live Groq/Ollama calls are
not required for the offline suite.

GitHub Actions runs dependency consistency, lint, formatting, and pytest checks
on Python 3.13 for pushes, pull requests, and manual dispatch.

## RAG evaluation and limitations

Evaluation cases live in `data/evaluation_dataset/rag_eval.json`. The evaluation
lab measures retrieval precision/recall, lexical answer relevance, lexical
faithfulness to cited context, citation correctness, and context relevance as
separate metrics. These small synthetic-set lexical checks are repeatable
regression signals, not semantic guarantees or a combined accuracy score.
They do not establish quality on real company documents or live model output.

Known limitations:

- API access uses one shared bearer token; user identities, roles, tenant
  isolation, token rotation, and production secrets management are not
  implemented.
- No live provider/document workflow or production load/security assessment is
  claimed by the offline test results.
- Ollama availability depends on network reachability from the backend host.
- DOCX source pagination is not preserved because the format does not provide
  stable page boundaries; PDF pages are tracked.
- Ticket classifier confidence values are model scores and are not calibrated.
- Synthetic data and the compact evaluation set do not represent customer
  production data.
- Dependency installation has bounded ranges rather than a fully pinned lock;
  no dependency vulnerability scanner result is claimed here.

## Screenshots

No screenshots are currently included. Add reviewed, synthetic-data-only
screenshots here when they are captured; redact API keys, personal data, and
local filesystem details before publishing.

## License

This project is available under the MIT License. See [LICENSE](./LICENSE).
