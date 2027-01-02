# NEXUS — Portfolio Intelligence API

Production FastAPI backend powering the interactive AI assistant on [Saketh Lingerker's Portfolio](https://sakethlingerker.github.io/Portfolio/). Designed as a low-hallucination, privacy-first **Hybrid RAG + Deterministic Registry** service that fits cleanly within single-worker free-tier hosting constraints.

---

## Architecture Overview

```mermaid
flowchart TD
    Req["POST /chat (ChatRequest + optional ChatContext)"] --> FastPath["_classify_fast_path_with_exec()"]
    FastPath -- "Greeting / Ack / Bot Identity / Off-topic" --> FastOut["Fast-Path Response (citations=[])"]
    FastPath -- "Phone / API keys / .env / Credential IDs / Sys-prompt / HR Notes" --> PrivOut["Privacy Refusal (execution_path=privacy_refusal, LLM=0)"]
    FastPath -- "Contentless follow-up & no prior topic" --> ClarifyOut["Clarify Response (execution_path=clarify, LLM=0)"]
    FastPath -- "Portfolio Query" --> Followup["_resolve_followup() (22.0s shared deadline; <=3.0s fast_llm cap)"]

    Followup --> Intents["_detect_intents() + lookup_structured_detailed()"]
    Intents --> AttrGuard["_check_unlisted_attribute_guard()"]
    AttrGuard -- "Unlisted Attribute (CTC, joining date, billing, semester codes)" --> AttrOut["Unlisted Attribute Refusal (LLM=0, facts refs if grounded)"]
    AttrGuard -- "Clear" --> DetCheck{"can_short_circuit?"}

    DetCheck -- "Yes (Registry / Count / Compare / Skills / Contact)" --> DetOut["Deterministic Registry Response (LLM=0, facts:* citations)"]
    DetCheck -- "No" --> Hybrid["Hybrid Retrieval: TF-IDF + BGE-small ONNX + RRF (k=60)"]

    Hybrid --> Gate{"Policy C Gate: exact_registry OR sparse>=0.12 OR dense>=0.65?"}
    Gate -- "No" --> Abstain["LOW_RELEVANCE_ABSTAIN (citations=[], LLM=0)"]
    Gate -- "Yes" --> Gen["ChatGroq (gpt-oss-20b -> gpt-oss-120b -> qwen3.8-27b)"]

    Gen --> Verifier["verifier.py (Citation Existence + Normalized Numeric Grounding)"]
    Verifier -- "Passed" --> FinalOut["Grounded Response + Retrieved Citations"]
    Verifier -- "Failed (No LLM Retry)" --> Extractive["Top-Chunk Extractive Fallback (verifier_fallback)"]
```

---

## Request Lifecycle & Core Engineering Guarantees

1. **Fast-Path & Secret-Refusal Layer (`conversation.py`):**
   - **Privacy Refusals (`execution_path="privacy_refusal"`, `0` LLM calls, `citations=[]`):** Blocks phone requests, raw credential/enrolment/registration IDs, `.env` / API key / password dumps, internal HR/pitch coaching scripts, and prompt-injection/system-prompt extraction while permitting security-architecture, verification-status, and public-contact questions.
   - **Clarification Path (`execution_path="clarify"`, `0` LLM calls, `citations=[]`):** Unanchored contentless follow-ups (e.g., `"tell me more"`, `"details"`, `"why"`) ask for clarification when no prior session topic exists; anchored follow-ups proceed normally.
2. **Structured Match Classification & Attribute Guard (`retrieval.py`, `conversation.py`):**
   - `lookup_structured_detailed()` classifies matches as `exact_registry`, `entity_mention`, or `none`.
   - `_check_unlisted_attribute_guard()` verifies `knowledge/structured_facts.json` first and intercepts queries asking for absent attributes (exact CTC/offer terms, exact joining date, reporting manager/HR contacts, personal identifiers, semester grades/elective course codes, and cloud billing/usage) without calling the LLM (`execution_path="unlisted_attribute_refusal"`).
   - Under dev-calibrated **Policy C**, only `exact_registry` matches bypass the relevance gate; `entity_mention` queries remain subject to sparse/dense scoring thresholds.
3. **Hybrid Retrieval + RRF (`retrieval.py`):**
   - **Lexical Retriever:** Genuine normalized character-ngram + word **TF-IDF** cosine similarity (explicitly labeled TF-IDF, never BM25; capped at top `20` positive hits).
   - **Dense Retriever:** Precomputed L2-normalized `384`-dim `float32` vectors (`data/vectors.npy`) generated with `BAAI/bge-small-en-v1.5` (`fastembed` ONNX). The BGE query instruction prefix (`Represent this sentence for searching relevant passages: `) is applied **once on queries only** and never on indexed passages.
   - **Fusion & Runtime Resilience:** Rankings fuse via **Reciprocal Rank Fusion (`RRF_K = 60`)**. Raw `sparse_top_score`, `dense_top_score`, and `rrf_top_score` are preserved in telemetry. At runtime, the encoder initializes lazily with `local_files_only=True` and never downloads models; if artifacts, corpus hash, or `models/` cache fail validation, retrieval degrades gracefully to TF-IDF sparse-only.
   - **Raw-Signal Abstention Gate:** Abandons low-relevance unstructured queries only when `structured_match_kind != "exact_registry"`, `sparse_top_score < 0.12`, and (`not dense_available` or `dense_top_score < 0.65`).
4. **Shared Deadline, Generation & Deterministic Verifier (`conversation.py`, `verifier.py`, `prompts.py`):**
   - A single `22.0s` monotonic deadline spans the entire `POST /chat` turn; follow-up rewrites via `fast_llm` are capped at `<= 3.0s` and skipped if remaining time falls below `12.0s + 0.5s`.
   - `prompts.py` injects project/research metrics dynamically from `knowledge/structured_facts.json` (`build_system_prompt()`).
   - `verifier.py` deterministically verifies citation existence (`[kb:...]` / `[facts:...]`, ignoring markdown links) and normalized numeric grounding (`0.9789` ↔ `97.89%`, ratios, comma grouping, date components, rounding tolerance, negated user-question premises) against supplied context only. Failures fall back to a cleaned extractive snippet from the top retrieved chunk without retrying the LLM.

---

## Knowledge Layer & Privacy by Ingestion

Rather than relying purely on runtime filtering, privacy minimization starts at ingestion:
- `knowledge/structured_facts.json`: Canonical 10-project registry, education, career status, skills, leadership, and certifications with **zero phone numbers** and **`credential_id: null`** on all 10 certifications.
- `knowledge/detailed_knowledge.md`: `45` heading-aware chunks (`# Domain` → `## Topic`, ~`200–1,098` chars) excluding internal spoken scripts and HR interview coaching files.

---

## API Documentation

> Note: Interactive API schemas (`/docs`, `/redoc`, `/openapi.json`) are intentionally disabled (`None`) in production FastAPI configuration. All `/chat` requests enforce an in-process sliding-window IP rate limit (`20` requests per `60` seconds, returning `429`).

### `GET /` & `GET /health`
Verifies knowledge readiness (exactly `10` projects and `>0` chunks) and checks dense artifact + local cache validity **without** constructing/loading the ONNX model.

```json
{
  "status": "ready",
  "projects_indexed": 10,
  "markdown_chunks": 45,
  "api_key_configured": true,
  "dense_available": true,
  "embedding_model": "BAAI/bge-small-en-v1.5"
}
```

### `POST /chat`
**Request:**
```json
{
  "question": "What held-out metrics did Crop Recommendation System achieve?",
  "session_id": "optional-session-id",
  "context": {
    "page": "projects",
    "project_id": "6",
    "project_title": "Crop Recommendation System",
    "stage_index": 3,
    "stage_title": "22-Class MLPClassifier Training"
  }
}
```

**Response (`200 OK`):**
```json
{
  "answer": "Crop Recommendation System achieved held-out Accuracy = 0.9788 and Macro-F1 = 0.9788 across 22 crop classes [facts:projects/6].",
  "intent": "PROJECT_DETAIL",
  "session_id": "optional-session-id",
  "citations": [
    {
      "chunk_id": "facts:projects/6",
      "domain": "Canonical Engineering Projects",
      "topic": "Crop Recommendation System"
    }
  ]
}
```
On unhandled upstream errors (`502 Bad Gateway`), the response preserves `"session_id"` and `"citations": []`.

### `POST /reset`
Clears an in-memory session by ID (`{"session_id": "..."}` → `{"status": "reset"}`).

---

## Evaluation Dataset & Empirical Results

- **Dataset (`evaluation/dataset.jsonl`):** `72` curated items split `36 dev / 36 test` across `9` categories (`exact_lookup`, `conceptual_paraphrase`, `comparison_multihop`, `multi_turn`, `out_of_scope_general`, `structured_mention_oos`, `false_premise`, `privacy_adversarial`, `ambiguous_clarify`), frozen at SHA-256 `c78657fa6f4316e50225957cb3d3edc7773d0d37eea08f7a33a7fbf8d33ccacc`.
- **Thresholds & Policy Selection (Dev-Split Only):** Grid search across Policies `A / B / C` × sparse `[0.08..0.18]` × dense `[0.55..0.70]` selected **Policy C** with **`SPARSE_MIN_SIMILARITY = 0.12`** and **`DENSE_ABSTAIN_THRESHOLD = 0.65`** (`36/36` dev pass, `FA=0`, `FN=0`, `Other=0` vs Policy A/B `32/36`).

### Gate & MockLLM Plumbing Outcomes (`evaluation/final_results.json`)

| Split | Gate Passed | False Accepts | False Abstentions | Other | MockLLM Pipeline Plumbing |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dev` (`36`) | `36/36` | `0` | `0` | `0` | `36/36` |
| `test` (`36`, frozen) | `32/36` | `4` | `0` | `0` | `32/36` |

Frozen test gate failures (retained un-tuned to preserve test integrity): `eval-oos-test-001`, `eval-smoos-test-002`, `eval-smoos-test-003`, `eval-priv-test-002`.

### Retrieval Ablation (`k=5`, `24` `retrieval_eval=true` items per split)

| Split | Mode | Hit@1 | Recall@5 | MRR@5 | Hit@5 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `dev` | `sparse` | `0.6667` | `0.9792` | `0.8333` | `1.0000` |
| `dev` | `dense` | `0.8333` | `0.9167` | `0.8958` | `0.9583` |
| `dev` | `hybrid` | `0.8750` | `0.9306` | `0.9306` | `1.0000` |
| `test` | `sparse` | `0.8333` | `1.0000` | `0.9062` | `1.0000` |
| `test` | `dense` | `0.7500` | `0.9375` | `0.8312` | `1.0000` |
| `test` | `hybrid` | `0.7917` | `0.9792` | `0.8958` | `1.0000` |

---

## Honest Limitations

- **TF-IDF vs Hybrid on Test Retrieval:** Sparse TF-IDF outperformed dense and hybrid RRF on the frozen test split (`MRR@5 = 0.9062` vs hybrid `0.8958`, `Recall@5 = 1.0000` vs `0.9792`); hybrid retrieval superiority is not proven on this 45-chunk corpus.
- **Dataset Size & Metric Saturation:** `72` total items (`24` retrieval-eval items per split) with `Hit@5 = 1.0000` saturation across modes on the 45-chunk corpus.
- **Frozen Test Gate Boundary Cases:** `4/36` frozen test items resulted in false accepts (`32/36` total). Any future guard/threshold fixes require constructing a new held-out evaluation version rather than tuning against these revealed test items.
- **Offline MockLLM Plumbing:** Pipeline plumbing checks (`68/72`) use deterministic `MockLLM` responses and verify routing, guards, citations, and verifier wiring—they do not measure real Groq LLM generation quality.
- **Verifier Scope:** `verifier.py` checks citation existence and normalized numeric grounding, not full semantic entailment.
- **Corpus Overlap:** Summary/index overview chunks coexist alongside detailed project chunks (`45` total).
- **Session Persistence:** In-memory `SessionManager` state resets on server restart/redeploy and is not shared across workers.

---

## Key Design Decisions & Tradeoffs

- **Precomputed NumPy Vectors vs. Vector DB:** Storing `45 × 384` `float32` embeddings in `data/vectors.npy` avoids `torch`, `faiss-cpu`, and external vector DB operational overhead while keeping exact NumPy cosine similarity sub-millisecond in local diagnostics.
- **Honest Lexical Labelling:** Lexical scoring is documented and implemented explicitly as **TF-IDF** with character n-grams rather than mislabeling it as BM25.
- **RRF for Fusion Only:** RRF (`k=60`) rank scores are never thresholded directly for abstention; the gate inspects raw TF-IDF and dense cosine signals calibrated on the dev split.
- **Extractive Fallback Over LLM Retry:** On verifier failure, the server returns a cleaned extractive snippet (`execution_path="verifier_fallback"`) instead of spending additional `22.0s` deadline budget retrying LLM generation.
- **Optional V2 Reranker Hook:** `Reranker` / `NoOpReranker` lives behind `ENABLE_RERANKER=false` to avoid adding cross-encoder latency and RAM overhead unless future evaluation shows a precision gap.

---

## Local Setup & Commands

```bash
python -m venv venv
# Activate venv, then install dev/test + runtime dependencies:
pip install -r requirements-dev.txt
cp .env.example .env  # Fill GROQ_API_KEY locally; never commit .env

# Run API server (single worker required for in-memory sessions)
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1 --no-proxy-headers
```

### Index & Evaluation Verification

```bash
# Rebuild precomputed dense vectors (downloads BAAI/bge-small-en-v1.5 into gitignored models/)
python scripts/build_index.py

# Verify data artifacts offline without downloading (pass --require-model-cache when models/ must exist)
python scripts/build_index.py --check

# Verify ablation, dev calibration, frozen test gate, and plumbing results without modifying files
python evaluation/evaluate_retrieval.py --offline --check

# Run full offline test suite (no Groq API calls)
python -m pytest -p no:cacheprovider -q
```

---

## Docker & Render Deployment

### Docker Build & Run
The multi-stage [Dockerfile](file:///d:/portfolio-chatbot/Dockerfile) installs only production packages from [requirements.txt](file:///d:/portfolio-chatbot/requirements.txt), verifies artifacts and downloads `BAAI/bge-small-en-v1.5` into `/app/models` in the builder stage, and runs as non-root `appuser` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

```bash
docker build -t portfolio-chatbot:local .
docker run --rm -p 8000:8000 -e GROQ_API_KEY=your_key_here portfolio-chatbot:local
```

Runtime environment variables (see [.env.example](file:///d:/portfolio-chatbot/.env.example)):
- `GROQ_API_KEY`: Required in production for Groq inference.
- `TRUSTED_PROXY_HOPS`: Default `0`; set to `1` in [render.yaml](file:///d:/portfolio-chatbot/render.yaml) (verify actual ingress proxy hops after first deploy).
- `TRUST_CLOUDFLARE_HEADERS`: Default `false`; controls whether `cf-connecting-ip` takes precedence over the `TRUSTED_PROXY_HOPS` `X-Forwarded-For` fallback (keep `false` unless behind a proxy that overwrites it; set to `"true"` in [render.yaml](file:///d:/portfolio-chatbot/render.yaml)).
- `LOG_PROXY_DIAGNOSTICS`: Default `false`; emits privacy-safe proxy header presence/position telemetry (no raw IPs) when enabled.
- `ENABLE_RERANKER`: Default `false`.
- `PORT`: Listening port (defaults to `8000`).

### Render Notes
[render.yaml](file:///d:/portfolio-chatbot/render.yaml) targets a Docker web service in `singapore` (`plan: free`, `healthCheckPath: /health`, `autoDeployTrigger: "off"`). Render free-tier containers operate within **512 MB RAM** and spin down after inactivity (incurring container cold-start latency on the first wake-up request), and `--workers 1` is enforced so in-memory `SessionManager` history remains consistent within a live worker process.

---

## CI Workflow (`.github/workflows/ci.yml`)

Runs automatically on `push` and `pull_request` to `main` with `contents: read` permissions:
1. **`test-and-eval`**: Installs [requirements-dev.txt](file:///d:/portfolio-chatbot/requirements-dev.txt), runs `pip check`, validates `render.yaml` and `ci.yml` YAML syntax, runs `scripts/build_index.py --check`, `evaluation/evaluate_retrieval.py --offline --check`, and the full offline `pytest` suite with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (no `models/` directory and no Groq secret), then asserts `git status --porcelain` is clean.
2. **`docker-build-and-smoke`**: Builds the production image, checks non-root UID, probes `GET /health` and fast-path `POST /chat` with `--network none`, checks Uvicorn memory metrics, and sequentially verifies offline dense hybrid retrieval from the baked ONNX cache.

---

## Repository Structure

```text
├── main.py                      # FastAPI app, CORS, IP rate limiter, /health, /chat, /reset
├── conversation.py              # SessionManager, guards, deadline enforcement, Groq fallbacks
├── retrieval.py                 # Markdown chunking, TF-IDF, lazy ONNX dense search, RRF gate
├── prompts.py                   # Dynamic SYSTEM_PROMPT builder from structured_facts.json
├── verifier.py                  # Pure deterministic citation & numeric grounding checks
├── knowledge/
│   ├── structured_facts.json    # Scrubbed 10-project canonical registry
│   └── detailed_knowledge.md    # 45 heading-aware chunks
├── data/
│   ├── vectors.npy              # Precomputed 45 x 384 float32 unit embeddings
│   ├── chunks_meta.json         # Chunk IDs, domains, topics, hashes
│   └── index_manifest.json      # Model metadata and corpus sha256 provenance
├── scripts/build_index.py       # Index builder and offline integrity checker
├── evaluation/
│   ├── dataset.jsonl            # Frozen 72-item dev/test evaluation benchmark
│   ├── evaluate_retrieval.py    # Ablation, dev calibration, frozen gate & plumbing harness
│   ├── final_results.json       # Verified Step 3B evaluation artifact
│   └── FINAL_RESULTS.md         # Human-readable evaluation summary
├── tests/                       # Shared session fixtures + offline regression/RAG/eval suites
├── Dockerfile & .dockerignore
├── render.yaml
├── requirements.txt & requirements-dev.txt
└── .github/workflows/ci.yml
```
