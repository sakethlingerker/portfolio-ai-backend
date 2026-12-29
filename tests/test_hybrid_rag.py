"""Offline unit and integration tests for Step 2 Hybrid Retrieval, Citations, and Verifier."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import main  # noqa: E402
from conversation import PortfolioAssistantService, SessionManager  # noqa: E402
from prompts import load_structured_facts  # noqa: E402
import retrieval  # noqa: E402
from retrieval import (  # noqa: E402
    BGE_QUERY_PREFIX,
    DENSE_ABSTAIN_THRESHOLD,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    PortfolioKnowledgeEngine,
    RRF_K,
    split_markdown_chunks,
)
from scripts.build_index import check_index  # noqa: E402
from verifier import verify_response  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for isolated synthetic hybrid-retrieval tests (no network, no Groq)
# ---------------------------------------------------------------------------
def _make_synthetic_kb(
    tmp_path: Path,
    md_text: str,
    vectors: np.ndarray | None = None,
    *,
    corrupt_meta: bool = False,
    wrong_corpus_hash: bool = False,
    create_models_cache: bool = True,
    dense_encoder=None,
) -> PortfolioKnowledgeEngine:
    tmp_path.mkdir(parents=True, exist_ok=True)
    facts = load_structured_facts()
    facts_path = tmp_path / "structured_facts.json"
    facts_path.write_text(json.dumps(facts), encoding="utf-8")

    md_path = tmp_path / "detailed_knowledge.md"
    md_bytes = md_text.encode("utf-8")
    md_path.write_bytes(md_bytes)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = tmp_path / "models"
    if create_models_cache:
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "model_optimized.onnx").write_bytes(b"synthetic-onnx")

    _, records = split_markdown_chunks(md_text)
    if vectors is not None:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normed = (vectors / norms).astype(np.float32)
        np.save(data_dir / "vectors.npy", normed, allow_pickle=False)

        chunks_meta = [
            {
                "chunk_id": rec["chunk_id"],
                "source": rec["source"],
                "domain": rec["domain"],
                "topic": rec["topic"],
                "heading": rec["heading"],
                "char_count": rec["char_count"],
                "content_hash": rec["content_hash"],
            }
            for rec in records
        ]
        if corrupt_meta:
            (data_dir / "chunks_meta.json").write_text("{corrupt-json", encoding="utf-8")
        else:
            (data_dir / "chunks_meta.json").write_text(json.dumps(chunks_meta), encoding="utf-8")

        import hashlib

        corpus_hash = "0" * 64 if wrong_corpus_hash else hashlib.sha256(md_bytes).hexdigest()
        manifest = {
            "model_name": EMBEDDING_MODEL_NAME,
            "dimension": EMBEDDING_DIM,
            "chunk_count": len(records),
            "corpus_hash": corpus_hash,
        }
        (data_dir / "index_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    return PortfolioKnowledgeEngine(
        facts_path=facts_path,
        detail_md_path=md_path,
        data_dir=data_dir,
        models_dir=models_dir,
        dense_encoder=dense_encoder,
    )


class FakeEncoder:
    """Records embedded strings and returns deterministic unit vectors."""

    def __init__(self, vector_fn):
        self.calls: list[list[str]] = []
        self._vector_fn = vector_fn

    def embed(self, texts):
        batch = list(texts)
        self.calls.append(batch)
        return [self._vector_fn(t) for t in batch]


# ---------------------------------------------------------------------------
# 1. Pre-step cleanup: all credential_id values must be null
# ---------------------------------------------------------------------------
def test_every_credential_id_is_null():
    facts = load_structured_facts()
    certs = facts.get("certifications", [])
    assert len(certs) == 10
    assert all(c.get("credential_id") is None for c in certs)
    ihub = next(c for c in certs if c["id"] == 2)
    assert "qr-verified" in ihub["details"].lower()


# ---------------------------------------------------------------------------
# 2. Precomputed artifacts, chunk IDs, vector shapes/norms & build_index --check
# ---------------------------------------------------------------------------
def test_generated_index_artifacts_and_build_index_check(tmp_path):
    assert check_index() == []

    chunks_meta = json.loads((ROOT_DIR / "data" / "chunks_meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT_DIR / "data" / "index_manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(ROOT_DIR / "data" / "vectors.npy", allow_pickle=False)

    chunk_ids = [c["chunk_id"] for c in chunks_meta]
    assert len(chunk_ids) == len(set(chunk_ids)) == 45
    assert all(cid.startswith("kb:") for cid in chunk_ids)
    assert vectors.dtype == np.float32
    assert vectors.shape == (45, 384)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert manifest["model_name"] == EMBEDDING_MODEL_NAME
    assert manifest["dimension"] == 384
    assert manifest["chunk_count"] == 45

    # Tampering with a copy fails check_index
    tmp_data = tmp_path / "data"
    shutil.copytree(ROOT_DIR / "data", tmp_data)
    bad_meta = json.loads((tmp_data / "chunks_meta.json").read_text(encoding="utf-8"))
    bad_meta[0]["content_hash"] = "tampered"
    (tmp_data / "chunks_meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    errs = check_index(data_dir=tmp_data, models_dir=tmp_path / "empty_models", require_model_cache=False)
    assert errs

    # require_model_cache=True fails when models/ is absent and passes when cache is populated
    empty_models = tmp_path / "missing_models"
    errs_missing_cache = check_index(data_dir=ROOT_DIR / "data", models_dir=empty_models, require_model_cache=True)
    assert any("model cache" in e.lower() for e in errs_missing_cache)
    fake_models = tmp_path / "fake_models"
    fake_models.mkdir(parents=True, exist_ok=True)
    (fake_models / "model_optimized.onnx").write_bytes(b"synthetic-onnx")
    assert check_index(data_dir=ROOT_DIR / "data", models_dir=fake_models, require_model_cache=True) == []


# ---------------------------------------------------------------------------
# 3. Hybrid RRF ordering, dense ranking, query prefix, and sparse-only fallback
# ---------------------------------------------------------------------------
def test_rrf_ordering_known_rank_math_and_deterministic_ties(tmp_path):
    md = (
        "# Domain A\n\n"
        "## Alpha Topic\nalpha keyword unique_alpha details.\n\n"
        "## Beta Topic\nbeta shared_term details.\n\n"
        "## Gamma Topic\ngamma shared_term details.\n"
    )
    vecs = np.zeros((3, EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0  # alpha
    vecs[1, 1] = 1.0  # beta
    vecs[2, 2] = 1.0  # gamma

    def q_vec(_text: str) -> np.ndarray:
        # Rank dense: beta (1.0, rank 1), alpha (0.6, rank 2), gamma (0.2, rank 3)
        v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        v[0] = 0.6
        v[1] = 1.0
        v[2] = 0.2
        return v

    enc = FakeEncoder(q_vec)
    kb = _make_synthetic_kb(tmp_path, md, vecs, dense_encoder=enc)

    # Query matches alpha cleanly in TF-IDF (rank 1) + dense (rank 2), while beta has dense (rank 1) only
    hits, stats = kb.hybrid_search_with_meta("unique_alpha", k=3)
    by_id = {h["chunk_id"]: h for h in hits}

    alpha_hit = by_id["kb:domain-a:alpha-topic"]
    beta_hit = by_id["kb:domain-a:beta-topic"]
    gamma_hit = by_id["kb:domain-a:gamma-topic"]

    assert alpha_hit["sparse_rank"] == 1
    assert alpha_hit["dense_rank"] == 2
    assert alpha_hit["rrf_score"] == pytest.approx(1.0 / (RRF_K + 1) + 1.0 / (RRF_K + 2))

    assert beta_hit["sparse_rank"] is None
    assert beta_hit["sparse_score"] is None
    assert beta_hit["dense_rank"] == 1
    assert beta_hit["dense_score"] == pytest.approx(1.0 / (1.4 ** 0.5), abs=1e-5)
    assert beta_hit["rrf_score"] == pytest.approx(1.0 / (RRF_K + 1))

    assert gamma_hit["sparse_rank"] is None
    assert gamma_hit["dense_rank"] == 3
    assert hits[0]["chunk_id"] == "kb:domain-a:alpha-topic"
    assert stats["dense_available"] is True

    # Deterministic tie-breaking: two identical vectors and zero sparse hits -> sorted by chunk_id ascending
    tie_vecs = np.zeros((3, EMBEDDING_DIM), dtype=np.float32)
    tie_vecs[:, 0] = 1.0
    tie_kb = _make_synthetic_kb(
        tmp_path / "tie",
        md,
        tie_vecs,
        dense_encoder=FakeEncoder(lambda _t: tie_vecs[0]),
    )
    tie_hits = tie_kb.search_hybrid("zzzzunmatchedquery", k=3)
    assert [h["chunk_id"] for h in tie_hits] == sorted(h["chunk_id"] for h in tie_hits)


def test_query_prefix_applied_once_and_documents_unprefixed(tmp_path, monkeypatch):
    md = "# Domain\n\n## Topic One\nSome passage about python pipelines.\n"
    vecs = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0

    enc = FakeEncoder(lambda _t: vecs[0])
    kb = _make_synthetic_kb(tmp_path, md, vecs, dense_encoder=enc)
    kb.search_hybrid("python pipelines", k=1)

    assert len(enc.calls) == 1
    sent_query = enc.calls[0][0]
    assert sent_query.startswith(BGE_QUERY_PREFIX)
    assert sent_query.count(BGE_QUERY_PREFIX) == 1
    assert sent_query == f"{BGE_QUERY_PREFIX}python pipelines"

    # build_index must embed documents WITHOUT BGE_QUERY_PREFIX
    from scripts import build_index as bi

    embedded_docs: list[str] = []

    class RecordingTextEmbedding:
        def __init__(self, **_kwargs):
            self.model = SimpleNamespace(_model_dir=tmp_path / "models" / "snapshots" / "rev1")

        def embed(self, texts):
            docs = list(texts)
            embedded_docs.extend(docs)
            return [np.ones(EMBEDDING_DIM, dtype=np.float32) for _ in docs]

    import fastembed

    monkeypatch.setattr(fastembed, "TextEmbedding", RecordingTextEmbedding)
    md_path = tmp_path / "doc_check.md"
    md_path.write_text(md, encoding="utf-8")
    bi.build_index(knowledge_path=md_path, data_dir=tmp_path / "out_data", models_dir=tmp_path / "models")
    assert len(embedded_docs) == 1
    assert BGE_QUERY_PREFIX not in embedded_docs[0]
    assert "Domain > Topic One" in embedded_docs[0]


def test_sparse_only_degradation_and_no_encoder_init_without_cache(tmp_path, monkeypatch, caplog):
    md = "# Domain\n\n## Python Topic\nPython Flask engineering pipelines.\n"
    vecs = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0

    # 1. Missing vectors.npy
    with caplog.at_level(logging.WARNING, logger="portfolio_ai"):
        kb_no_vec = _make_synthetic_kb(tmp_path / "no_vec", md, vectors=None)
    assert kb_no_vec.is_dense_available() is False
    hits, stats = kb_no_vec.hybrid_search_with_meta("Python Flask", k=1)
    assert len(hits) == 1
    assert hits[0]["dense_score"] is None
    assert stats["dense_available"] is False

    # 2. Corrupt chunks_meta.json
    kb_corrupt = _make_synthetic_kb(tmp_path / "corrupt", md, vecs, corrupt_meta=True)
    assert kb_corrupt.is_dense_available() is False
    hits_corrupt, stats_corrupt = kb_corrupt.hybrid_search_with_meta("Python Flask", k=1)
    assert len(hits_corrupt) == 1 and stats_corrupt["dense_available"] is False

    # 3. Corpus hash mismatch
    kb_stale = _make_synthetic_kb(tmp_path / "stale", md, vecs, wrong_corpus_hash=True)
    assert kb_stale.is_dense_available() is False
    hits_stale, stats_stale = kb_stale.hybrid_search_with_meta("Python Flask", k=1)
    assert len(hits_stale) == 1 and stats_stale["dense_available"] is False

    # 4. Missing models/ cache MUST NOT construct fastembed.TextEmbedding
    import fastembed

    def fail_if_called(*_a, **_kw):
        raise AssertionError("TextEmbedding constructor must not be called when models/ is absent")

    monkeypatch.setattr(fastembed, "TextEmbedding", fail_if_called)
    kb_no_cache = _make_synthetic_kb(tmp_path / "no_cache", md, vecs, create_models_cache=False)
    assert kb_no_cache.is_dense_available() is False
    hits_nc, stats_nc = kb_no_cache.hybrid_search_with_meta("Python Flask", k=1)
    assert len(hits_nc) == 1
    assert stats_nc["dense_available"] is False

    # 5. First real encode failure degrades cleanly to sparse-only
    class FailingEncoder:
        def embed(self, _texts):
            raise RuntimeError("ONNX runtime failure")

    kb_fail_enc = _make_synthetic_kb(tmp_path / "fail_enc", md, vecs, dense_encoder=FailingEncoder())
    assert kb_fail_enc.is_dense_available() is True
    hits_fe, stats_fe = kb_fail_enc.hybrid_search_with_meta("Python Flask", k=1)
    assert len(hits_fe) == 1
    assert stats_fe["dense_available"] is False
    assert kb_fail_enc.is_dense_available() is False


def test_interim_abstention_gate_conditions(tmp_path):
    md = "# Domain\n\n## Topic\nPython Flask details.\n"
    vecs = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0
    kb = _make_synthetic_kb(tmp_path, md, vecs, dense_encoder=FakeEncoder(lambda _t: vecs[0]))

    # Both sparse and dense low -> abstain
    assert kb.should_abstain_unstructured(
        has_structured_match=False,
        sparse_top_score=0.05,
        dense_available=True,
        dense_top_score=DENSE_ABSTAIN_THRESHOLD - 0.05,
    ) is True

    # Sparse low + dense high -> do NOT abstain
    assert kb.should_abstain_unstructured(
        has_structured_match=False,
        sparse_top_score=0.01,
        dense_available=True,
        dense_top_score=DENSE_ABSTAIN_THRESHOLD + 0.05,
    ) is False

    # Dense unavailable preserves sparse threshold behavior
    assert kb.should_abstain_unstructured(
        has_structured_match=False,
        sparse_top_score=0.11,
        dense_available=False,
        dense_top_score=None,
    ) is True
    assert kb.should_abstain_unstructured(
        has_structured_match=False,
        sparse_top_score=0.13,
        dense_available=False,
        dense_top_score=None,
    ) is False


# ---------------------------------------------------------------------------
# 4. Pure Verifier unit tests
# ---------------------------------------------------------------------------
def test_verifier_numeric_and_citation_rules():
    ctx = (
        "[kb:proj:flight | Projects > Flight Fare]\n"
        "Held-out R-squared = 0.9789, MAE = 1723.76, CGPA 7.47 / 10.0, completed April 16, 2025.\n"
    )
    allowed = {"kb:proj:flight"}

    # Percent equivalence: 0.9789 -> 97.89%
    r_pct = verify_response("Model reached 97.89% R-squared [kb:proj:flight].", allowed, ctx, "flight score")
    assert r_pct.passed is True
    assert r_pct.citation_coverage == 1.0

    # Bare percent 97.89 without % MUST fail
    r_bare = verify_response("Model reached 97.89 R-squared [kb:proj:flight].", allowed, ctx, "flight score")
    assert r_bare.passed is False
    assert "97.89" in r_bare.ungrounded_numbers

    # Ratio 7.47/10, comma number 1,723.76, date components April 16 & 2025, rounding 0.98
    r_norm = verify_response(
        "MAE was 1,723.76 with 0.98 R-squared, CGPA 7.47/10, completed April 16 in 2025.",
        allowed,
        ctx,
        "details?",
    )
    assert r_norm.passed is True
    assert r_norm.citation_coverage == 0.0  # missing inline citations do not fail

    # Wrong standalone year 2024 fails
    r_year = verify_response("Completed in 2024.", allowed, ctx, "when?")
    assert r_year.passed is False
    assert "2024" in r_year.ungrounded_numbers

    # Wrong-project metric fails when absent from supplied_context
    r_other = verify_response("Crop accuracy was 97.88%.", allowed, ctx, "flight score")
    assert r_other.passed is False
    assert "97.88%" in r_other.ungrounded_numbers

    # Invalid citation fails
    r_bad_cit = verify_response("MAE was 1723.76 [kb:fake:id].", allowed, ctx, "mae?")
    assert r_bad_cit.passed is False
    assert r_bad_cit.invalid_citations == ["kb:fake:id"]

    # Markdown link is NOT a citation; URL numbers and small integers 0-10 are exempt
    r_md_link = verify_response(
        "Built 6 stages across 10 modules; see [GitHub Repo](https://github.com/sakethlingerker/2029).",
        allowed,
        ctx,
        "stages?",
    )
    assert r_md_link.passed is True

    # Negated question number allowed vs false-premise echo rejected
    r_neg = verify_response(
        "No, he did not achieve 99%; his R-squared was 0.9789.",
        allowed,
        ctx,
        "Did he get 99%?",
    )
    assert r_neg.passed is True

    r_echo = verify_response(
        "Yes, he achieved 99% on that task.",
        allowed,
        ctx,
        "Did he get 99%?",
    )
    assert r_echo.passed is False
    assert "99%" in r_echo.ungrounded_numbers


# ---------------------------------------------------------------------------
# 5. End-to-end Citations, Verifier Fallback & /health checks (mocked LLM)
# ---------------------------------------------------------------------------
@pytest.fixture
def client(monkeypatch):
    class OfflineMockLLM:
        def __init__(self):
            self.calls = []

        def invoke(self, messages, timeout=None):
            self.calls.append(messages)
            return SimpleNamespace(content="Grounded response based on verified portfolio context.")

    mock_llm = OfflineMockLLM()
    monkeypatch.setattr(main.assistant_service, "llm", mock_llm)
    monkeypatch.setattr(main.assistant_service, "fast_llm", mock_llm)
    with main._rate_limit_lock:
        main._ip_requests.clear()
    main.assistant_service.sessions = SessionManager()
    return TestClient(main.app)


def test_citations_and_verifier_fallback_across_api_paths(client, service, monkeypatch, caplog):
    # 1. Fast path (greeting & phone privacy) -> citations == []
    r_hi = client.post("/chat", json={"question": "hii"})
    assert r_hi.status_code == 200
    assert r_hi.json()["citations"] == []

    r_phone = client.post("/chat", json={"question": "what is his phone number"})
    assert r_phone.status_code == 200
    assert r_phone.json()["citations"] == []

    # 2. Deterministic registry -> structured facts: citation
    r_det = client.post("/chat", json={"question": "show project 6"})
    assert r_det.status_code == 200
    det_body = r_det.json()
    assert any(c["chunk_id"] == "facts:projects/6" for c in det_body["citations"])

    # 3. LLM grounded answer -> citations from retrieved chunks + meta verification fields
    class GroundedLLM:
        def __init__(self):
            self.calls = []

        def invoke(self, msgs, timeout=None):
            self.calls.append(msgs)
            return SimpleNamespace(content="Enterprise-Ready RAG Agent uses PyMuPDF and FAISS.")

    grounded_llm = GroundedLLM()
    monkeypatch.setattr(main.assistant_service, "llm", grounded_llm)
    r_llm = client.post("/chat", json={"question": "explain system prompt of enterprise rag"})
    assert r_llm.status_code == 200
    llm_body = r_llm.json()
    assert len(llm_body["citations"]) >= 1
    assert all(c["chunk_id"].startswith(("kb:", "facts:")) for c in llm_body["citations"])

    # 4. LLM ungrounded answer -> verifier_fallback without retrying LLM, warning logs counts only
    llm_calls = []

    class HallucinatingLLM:
        def invoke(self, _msgs, timeout=None):
            llm_calls.append(1)
            return SimpleNamespace(content="SECRET_PHRASE_NOT_IN_LOGS Saketh won 99999 awards in 2018.")

    service.llm = HallucinatingLLM()
    service.fast_llm = HallucinatingLLM()
    with caplog.at_level(logging.WARNING, logger="portfolio_ai"):
        fb_reply, fb_intent, fb_meta = service.answer_with_meta(
            "ver-fb", "how did rVAD 2.0 handle false negatives?"
        )
    assert len(llm_calls) == 1  # No LLM retry on verifier failure
    assert fb_meta["execution_path"] == "verifier_fallback"
    assert fb_meta["verification_passed"] is False
    assert "99999" in fb_meta["ungrounded_numbers"]
    assert fb_reply.startswith("From Saketh's portfolio records:")
    assert len(fb_meta["retrieved_chunk_ids"]) > 1
    assert len(fb_meta["citations"]) == 1
    assert fb_meta["citations"][0]["chunk_id"] == fb_meta["retrieved_chunk_ids"][0]
    assert "SECRET_PHRASE_NOT_IN_LOGS" not in caplog.text

    # 5. Abstention -> citations == [] and zero LLM calls (no context passed to LLM)
    llm_before_abs = len(main.assistant_service.llm.calls)
    monkeypatch.setattr(main.assistant_service.kb, "lookup_structured", lambda *a, **kw: ("", []))
    monkeypatch.setattr(main.assistant_service.kb, "search_markdown", lambda *a, **kw: ([], 0.0))
    r_abs = client.post("/chat", json={"question": "xylophone quantum flux"})
    assert r_abs.status_code == 200
    assert r_abs.json()["intent"] == "LOW_RELEVANCE_ABSTAIN"
    assert r_abs.json()["citations"] == []
    assert len(main.assistant_service.llm.calls) == llm_before_abs

    # 6. 502 error -> session_id and citations: []
    def boom(*_a, **_kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(main.assistant_service, "answer_with_meta", boom)
    r_err = client.post("/chat", json={"session_id": "err-cit-1", "question": "anything"})
    assert r_err.status_code == 502
    assert r_err.json()["session_id"] == "err-cit-1"
    assert r_err.json()["citations"] == []


def test_health_includes_dense_available_without_loading_encoder(tmp_path, monkeypatch):
    # Prove GET /health checks dense availability without constructing TextEmbedding
    import fastembed

    def fail_if_loaded(*_a, **_kw):
        raise AssertionError("GET /health must not load fastembed.TextEmbedding")

    monkeypatch.setattr(fastembed, "TextEmbedding", fail_if_loaded)
    with main._rate_limit_lock:
        main._ip_requests.clear()
    main.assistant_service.sessions = SessionManager()
    client = TestClient(main.app)

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["projects_indexed"] == 10
    assert data["markdown_chunks"] > 0
    assert isinstance(data["dense_available"], bool)
    models_dir = ROOT_DIR / "models"
    has_local_cache = models_dir.exists() and any(p.is_file() for p in models_dir.rglob("*"))
    assert data["dense_available"] is has_local_cache
    assert data["embedding_model"] == EMBEDDING_MODEL_NAME

    # When a valid cache + artifacts fixture is present (even on fresh-checkout CI without ROOT_DIR/models),
    # GET /health reports dense_available=True without loading TextEmbedding.
    md_text = (ROOT_DIR / "knowledge" / "detailed_knowledge.md").read_text(encoding="utf-8")
    vecs = np.load(ROOT_DIR / "data" / "vectors.npy", allow_pickle=False)
    kb_with_cache = _make_synthetic_kb(tmp_path / "health_cached", md_text, vecs, create_models_cache=True)
    monkeypatch.setattr(main.assistant_service, "kb", kb_with_cache)
    r_cached = client.get("/health")
    assert r_cached.status_code == 200
    assert r_cached.json()["dense_available"] is True


def test_health_dense_unavailable_on_corrupt_meta_and_hash_mismatch(tmp_path, monkeypatch):
    md = "# Domain\n\n## Topic\nPython Flask pipelines.\n"
    vecs = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0

    with main._rate_limit_lock:
        main._ip_requests.clear()
    main.assistant_service.sessions = SessionManager()
    client = TestClient(main.app)

    # 1. Corrupt metadata -> /health stays 200 with dense_available=False and existing fields intact
    kb_corrupt = _make_synthetic_kb(tmp_path / "h_corrupt", md, vecs, corrupt_meta=True)
    monkeypatch.setattr(main.assistant_service, "kb", kb_corrupt)
    r1 = client.get("/health")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["projects_indexed"] == 10
    assert b1["markdown_chunks"] == 1
    assert b1["dense_available"] is False
    assert b1["embedding_model"] == EMBEDDING_MODEL_NAME

    # 2. Corpus hash mismatch -> /health stays 200 with dense_available=False
    kb_hash = _make_synthetic_kb(tmp_path / "h_hash", md, vecs, wrong_corpus_hash=True)
    monkeypatch.setattr(main.assistant_service, "kb", kb_hash)
    r2 = client.get("/health")
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["projects_indexed"] == 10
    assert b2["markdown_chunks"] == 1
    assert b2["dense_available"] is False


def test_cold_load_deadline_guard_and_chunk_id_collisions(tmp_path, monkeypatch):
    import time

    # 1. Deterministic collision suffixes when a long topic splits across chunks
    long_body = ("Sentence about Python and Flask architecture. " * 40).strip()
    md_long = f"# Domain One\n\n## Repeated Topic\n{long_body}\n"
    _, recs = split_markdown_chunks(md_long)
    assert len(recs) >= 2
    assert recs[0]["chunk_id"] == "kb:domain-one:repeated-topic"
    assert recs[1]["chunk_id"] == "kb:domain-one:repeated-topic-2"

    # 2. Cold-load deadline guard: cold encoder + remaining < 2.5s skips encoder construction & dense search
    md = "# Domain\n\n## Alpha\nPython Flask architecture.\n"
    vecs = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0
    kb = _make_synthetic_kb(tmp_path / "cold", md, vecs, dense_encoder=None)

    init_calls = []

    class FakeTextEmbedding:
        def __init__(self, **_kwargs):
            init_calls.append(1)

        def embed(self, texts):
            return [vecs[0] for _ in texts]

    import fastembed

    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    # Isolate module-level shared encoder cache for this synthetic models_dir
    monkeypatch.setattr(retrieval, "_SHARED_ENCODERS", {})

    svc = PortfolioAssistantService.__new__(PortfolioAssistantService)
    svc.kb = kb
    svc.sessions = SessionManager()
    svc._llm_clients = []
    svc._default_llm = object()
    llm_calls = []

    class RecordingLLM:
        def invoke(self, _msgs, timeout=None):
            llm_calls.append(timeout)
            return SimpleNamespace(content="Grounded response.")

    svc.llm = RecordingLLM()
    svc.fast_llm = svc.llm

    # 2a. Remaining = 1.8s (< 2.5s) -> skips cold load, falls back to sparse-only, never constructs TextEmbedding
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    _, _, meta_skip = svc.answer_with_meta(
        "cold-skip", "How do sourdough starters ferment?", deadline=101.8
    )
    assert init_calls == []
    assert meta_skip["dense_available"] is False
    assert meta_skip["execution_path"] == "abstain"
    assert llm_calls == []

    # 2b. Remaining = 22.0s (>= 2.5s) -> constructs TextEmbedding lazily, warms encoder, runs dense retrieval
    _, _, meta_warm = svc.answer_with_meta(
        "cold-warm", "How does Flask architecture work?", deadline=122.0
    )
    assert init_calls == [1]
    assert meta_warm["dense_available"] is True
    assert meta_warm["dense_top_score"] is not None
    assert len(llm_calls) == 1
    assert kb.is_dense_available() is True

    # 2c. Encode failure degrades to sparse-only and flips is_dense_available() to False
    class BrokenEncoder:
        def embed(self, _texts):
            raise RuntimeError("broken onnx")

    kb._encoder = BrokenEncoder()
    _, stats_err = kb.hybrid_search_with_meta("Python Flask", k=1)
    assert stats_err["dense_available"] is False
    assert kb.is_dense_available() is False
