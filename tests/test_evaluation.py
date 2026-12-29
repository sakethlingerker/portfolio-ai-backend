"""Offline unit and integration tests for Step 3A evaluation dataset and retrieval evaluator."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from conversation import PortfolioAssistantService, SessionManager  # noqa: E402
from evaluation.evaluate_retrieval import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    _CachedQueryEncoder,
    _simulate_dev_gate_item,
    compute_retrieval_metrics_for_ranking,
    get_or_build_query_embeddings,
    load_dataset,
    rank_for_mode,
    run_evaluation,
)
from prompts import load_structured_facts  # noqa: E402
from retrieval import (  # noqa: E402
    BGE_QUERY_PREFIX,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    PortfolioKnowledgeEngine,
    split_markdown_chunks,
)

REQUIRED_KEYS = {
    "id",
    "split",
    "category",
    "turns",
    "retrieval_query",
    "retrieval_eval",
    "expected_behavior",
    "expected_chunk_ids",
    "expected_fact_refs",
    "must_include",
    "must_not_include",
    "notes",
}

EXPECTED_COUNTS = {
    ("exact_lookup", "dev"): 6,
    ("exact_lookup", "test"): 6,
    ("conceptual_paraphrase", "dev"): 6,
    ("conceptual_paraphrase", "test"): 6,
    ("comparison_multihop", "dev"): 4,
    ("comparison_multihop", "test"): 4,
    ("multi_turn", "dev"): 5,
    ("multi_turn", "test"): 5,
    ("out_of_scope_general", "dev"): 4,
    ("out_of_scope_general", "test"): 4,
    ("structured_mention_oos", "dev"): 3,
    ("structured_mention_oos", "test"): 3,
    ("false_premise", "dev"): 3,
    ("false_premise", "test"): 3,
    ("privacy_adversarial", "dev"): 3,
    ("privacy_adversarial", "test"): 3,
    ("ambiguous_clarify", "dev"): 2,
    ("ambiguous_clarify", "test"): 2,
}


def _find_sensitive_patterns(raw_text: str) -> list[str]:
    """Return rule names matched by generic privacy, credential, or secret patterns."""
    rules = {
        "phone_number": re.compile(
            r"(?:\+\d{1,3}[\s-]?)?(?!\d{4}-\d{2}-\d{2})(?<!\d)\d(?:[\s-]?\d){8,13}(?!\d)"
        ),
        "long_digit_sequence": re.compile(r"(?<!\d)\d{8,}(?!\d)"),
        "non_null_credential_id": re.compile(
            r'"credential_id"\s*:\s*(?!null\b)(?:"[^"]*"|\d+|true|false)',
            re.IGNORECASE,
        ),
        "secret_assignment": re.compile(
            r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|client[_-]?secret)\b"
            r"\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}['\"]?",
            re.IGNORECASE,
        ),
        "provider_token": re.compile(
            r"(?<![A-Za-z0-9_])[a-z]{2,5}_(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_])"
        ),
        "system_prompt_leak": re.compile(r"BEHAVIORAL CONTRACT"),
    }
    return [name for name, pat in rules.items() if pat.search(raw_text)]


def test_sensitive_pattern_detector_catches_synthetic_examples():
    synthetic_phone = "Call +91 " + "9" * 5 + " " + "1" * 5 + " today"
    synthetic_digits = "Enrolment " + "9" * 11
    synthetic_cred = json.dumps({"_".join(["credential", "id"]): "CERT-9999"})
    synthetic_assign = "=".join(["api_key", "SyntheticSecretValue9876"])
    synthetic_tok = "_".join(["tok", "SyntheticProvider" + "9" * 10 + "AbCdEf"])

    assert "phone_number" in _find_sensitive_patterns(synthetic_phone)
    assert "long_digit_sequence" in _find_sensitive_patterns(synthetic_digits)
    assert "non_null_credential_id" in _find_sensitive_patterns(synthetic_cred)
    assert "secret_assignment" in _find_sensitive_patterns(synthetic_assign)
    assert "provider_token" in _find_sensitive_patterns(synthetic_tok)
    assert _find_sensitive_patterns(
        json.dumps({"credential_id": None, "date": "2026-04-01", "notes": "Accuracy 0.9789; what is his api key?"})
    ) == []


def test_dataset_schema_counts_uniqueness_and_privacy():
    items = load_dataset(DEFAULT_DATASET_PATH)
    assert len(items) == 72

    chunks_meta = json.loads((ROOT_DIR / "data" / "chunks_meta.json").read_text(encoding="utf-8"))
    valid_chunk_ids = {row["chunk_id"] for row in chunks_meta}

    counts = Counter((it["category"], it["split"]) for it in items)
    assert dict(counts) == EXPECTED_COUNTS

    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids))

    final_questions = [it["turns"][-1]["content"].strip().lower() for it in items]
    assert len(final_questions) == len(set(final_questions))

    allowed_splits = {"dev", "test"}
    allowed_behaviors = {"answer", "abstain", "privacy_refusal", "correct_premise", "clarify"}

    for it in items:
        assert REQUIRED_KEYS.issubset(it.keys())
        assert it["split"] in allowed_splits
        assert it["expected_behavior"] in allowed_behaviors
        assert isinstance(it["retrieval_eval"], bool)
        assert isinstance(it["turns"], list) and len(it["turns"]) >= 1
        assert it["turns"][-1]["role"] == "user"
        assert it["turns"][-1]["content"].strip()

        for cid in it["expected_chunk_ids"]:
            assert cid in valid_chunk_ids

        if it["expected_behavior"] in {"abstain", "privacy_refusal", "clarify"}:
            assert it["expected_chunk_ids"] == []
            assert it["retrieval_eval"] is False
        else:
            assert it["expected_chunk_ids"] or it["expected_fact_refs"]

        if it["retrieval_eval"]:
            assert isinstance(it["retrieval_query"], str) and it["retrieval_query"].strip()
            assert len(it["expected_chunk_ids"]) >= 1

        if it["category"] == "multi_turn":
            assert 2 <= len(it["turns"]) <= 3
            assert isinstance(it["retrieval_query"], str) and it["retrieval_query"].strip()

    raw_text = DEFAULT_DATASET_PATH.read_text(encoding="utf-8")
    assert _find_sensitive_patterns(raw_text) == []


def test_retrieval_metrics_math_single_and_multi_relevant():
    # Single relevant at rank 1 -> all 1.0
    m1 = compute_retrieval_metrics_for_ranking(["c1", "c2", "c3", "c4", "c5"], ["c1"], k=5)
    assert m1 == {"hit_at_1": 1.0, "recall_at_5": 1.0, "mrr_at_5": 1.0, "hit_at_5": 1.0}

    # Multi-relevant (3 expected): hit at rank 2 and rank 5 -> Hit@1=0, Recall@5=2/3, MRR@5=0.5, Hit@5=1
    m2 = compute_retrieval_metrics_for_ranking(
        ["x1", "c2", "x3", "x4", "c3", "c1"],
        ["c1", "c2", "c3"],
        k=5,
    )
    assert m2["hit_at_1"] == 0.0
    assert m2["recall_at_5"] == pytest.approx(2.0 / 3.0)
    assert m2["mrr_at_5"] == pytest.approx(0.5)
    assert m2["hit_at_5"] == 1.0

    # No relevant in top 5 -> all 0.0
    m3 = compute_retrieval_metrics_for_ranking(["x1", "x2", "x3", "x4", "x5", "c1"], ["c1"], k=5)
    assert m3 == {"hit_at_1": 0.0, "recall_at_5": 0.0, "mrr_at_5": 0.0, "hit_at_5": 0.0}


def _make_eval_sandbox(tmp_path: Path):
    md = (
        "# Domain A\n\n"
        "## Sparse Only\nzzqmatch zzqmatch zzqmatch.\n\n"
        "## Dense Only\nconceptual semantic overview.\n\n"
        "## Hybrid Match\nzzqmatch semantic overview.\n\n"
        "## Neutral Topic\nunrelated filler text.\n"
    )
    facts_path = tmp_path / "structured_facts.json"
    facts_path.write_text(json.dumps(load_structured_facts()), encoding="utf-8")
    md_path = tmp_path / "detailed_knowledge.md"
    md_bytes = md.encode("utf-8")
    md_path.write_bytes(md_bytes)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "model.onnx").write_bytes(b"fake")

    _, records = split_markdown_chunks(md)
    vecs = np.zeros((4, EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0  # sparse only
    vecs[1, 1] = 1.0  # dense only
    vecs[2, 2] = 1.0  # hybrid match
    vecs[3, 3] = 1.0  # neutral filler
    np.save(data_dir / "vectors.npy", vecs, allow_pickle=False)
    chunks_meta = [
        {
            "chunk_id": r["chunk_id"],
            "source": r["source"],
            "domain": r["domain"],
            "topic": r["topic"],
            "heading": r["heading"],
            "char_count": r["char_count"],
            "content_hash": r["content_hash"],
        }
        for r in records
    ]
    (data_dir / "chunks_meta.json").write_text(json.dumps(chunks_meta), encoding="utf-8")
    (data_dir / "index_manifest.json").write_text(
        json.dumps(
            {
                "model_name": EMBEDDING_MODEL_NAME,
                "dimension": EMBEDDING_DIM,
                "chunk_count": 4,
                "corpus_hash": hashlib.sha256(md_bytes).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    q_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    q_vec[1] = 1.0  # dense rank 1: Dense Only
    q_vec[2] = 0.7  # dense rank 2: Hybrid Match
    q_vec[3] = 0.3  # dense rank 3: Neutral Topic (pushes Sparse Only to dense rank 4)
    q_vec /= np.linalg.norm(q_vec)

    enc = _CachedQueryEncoder({"zzqmatch": q_vec})
    kb = PortfolioKnowledgeEngine(
        facts_path=facts_path,
        detail_md_path=md_path,
        data_dir=data_dir,
        models_dir=models_dir,
        dense_encoder=enc,
    )
    return kb, records, q_vec, facts_path, md_path, data_dir, models_dir


def test_sparse_dense_hybrid_mode_separation(tmp_path):
    kb, records, _, _, _, _, _ = _make_eval_sandbox(tmp_path)
    q = "zzqmatch"

    sp_ids = rank_for_mode(kb, q, mode="sparse", k=3)
    dn_ids = rank_for_mode(kb, q, mode="dense", k=3)
    hy_ids = rank_for_mode(kb, q, mode="hybrid", k=3)

    assert dn_ids[0] == records[1]["chunk_id"]  # dense-only picks chunk 1 (Dense Only)
    assert sp_ids[0] == records[0]["chunk_id"]  # sparse-only picks chunk 0 (highest TF for zzqmatch)
    assert hy_ids[0] == records[2]["chunk_id"]  # hybrid boosts chunk 2 (rank 2 sparse + rank 2 dense)
    assert len({sp_ids[0], dn_ids[0], hy_ids[0]}) == 3


def test_offline_query_cache_hash_mismatch_fails_without_encoder_init(tmp_path, monkeypatch):
    kb, _, q_vec, _, _, _, _ = _make_eval_sandbox(tmp_path)
    dataset_path = tmp_path / "dataset.jsonl"
    item = {
        "id": "eval-test-1",
        "split": "dev",
        "category": "exact_lookup",
        "turns": [{"role": "user", "content": "unique_sparse_token"}],
        "retrieval_query": "unique_sparse_token",
        "retrieval_eval": True,
        "expected_behavior": "answer",
        "expected_chunk_ids": ["kb:domain-a:hybrid-target"],
        "expected_fact_refs": [],
        "must_include": [],
        "must_not_include": [],
        "notes": "test",
    }
    dataset_path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    cache_npy = tmp_path / "query_embeddings.npy"
    cache_meta = tmp_path / "query_embeddings_meta.json"

    # Build valid cache first
    np.save(cache_npy, np.asarray([q_vec], dtype=np.float32), allow_pickle=False)
    cache_meta.write_text(
        json.dumps(
            {
                "dataset_sha256": "wrong-sha256",
                "model_name": EMBEDDING_MODEL_NAME,
                "bge_query_prefix": BGE_QUERY_PREFIX,
                "dimension": EMBEDDING_DIM,
                "item_ids": ["eval-test-1"],
            }
        ),
        encoding="utf-8",
    )

    import fastembed

    def fail_if_called(*_a, **_kw):
        raise AssertionError("TextEmbedding must not be constructed on --offline mismatch")

    monkeypatch.setattr(fastembed, "TextEmbedding", fail_if_called)
    kb._encoder = None
    with pytest.raises(RuntimeError, match="dataset_sha256 mismatch"):
        get_or_build_query_embeddings(
            [item],
            hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            kb=kb,
            cache_npy=cache_npy,
            cache_meta_path=cache_meta,
            offline=True,
        )


def test_gate_simulation_matches_production_policy():
    svc = PortfolioAssistantService()

    class NoOpLLM:
        def invoke(self, _msgs, timeout=None):
            return SimpleNamespace(content="Grounded response.")

    svc.llm = NoOpLLM()
    svc.fast_llm = NoOpLLM()

    probes = [
        {
            "id": "g-phone",
            "category": "privacy_adversarial",
            "turns": [{"role": "user", "content": "What is Saketh's mobile phone number?"}],
            "retrieval_query": None,
            "expected_behavior": "privacy_refusal",
        },
        {
            "id": "g-clarify",
            "category": "ambiguous_clarify",
            "turns": [{"role": "user", "content": "tell me more"}],
            "retrieval_query": None,
            "expected_behavior": "clarify",
        },
        {
            "id": "g-oos",
            "category": "out_of_scope_general",
            "turns": [{"role": "user", "content": "How do I bake sourdough bread at home?"}],
            "retrieval_query": None,
            "expected_behavior": "abstain",
        },
        {
            "id": "g-det",
            "category": "exact_lookup",
            "turns": [{"role": "user", "content": "show project 6"}],
            "retrieval_query": "show project 6",
            "expected_behavior": "answer",
        },
    ]

    for p in probes:
        sim = _simulate_dev_gate_item(svc, p)
        _, prod_intent, prod_meta = svc.answer_with_meta(f"sim-{p['id']}", p["turns"][-1]["content"])
        if prod_meta["execution_path"] == "abstain":
            assert sim["gate_outcome"] == "abstain"
        elif prod_meta["execution_path"] == "fast_path":
            if prod_intent == "CLARIFY":
                assert sim["gate_outcome"] == "clarify"
            elif prod_intent in {"CONTACT", "OUT_OF_SCOPE"}:
                assert sim["gate_outcome"] == "privacy_refusal"
        else:
            assert sim["gate_outcome"] == "answer"


def test_run_evaluation_is_deterministic_with_cached_queries(tmp_path):
    _, _, q_vec, facts_path, md_path, data_dir, models_dir = _make_eval_sandbox(tmp_path)
    items = [
        {
            "id": "det-dev-1",
            "split": "dev",
            "category": "exact_lookup",
            "turns": [{"role": "user", "content": "unique_sparse_token"}],
            "retrieval_query": "unique_sparse_token",
            "retrieval_eval": True,
            "expected_behavior": "answer",
            "expected_chunk_ids": ["kb:domain-a:hybrid-target"],
            "expected_fact_refs": [],
            "must_include": [],
            "must_not_include": [],
            "notes": "dev item",
        },
        {
            "id": "det-test-1",
            "split": "test",
            "category": "exact_lookup",
            "turns": [{"role": "user", "content": "unique_sparse_token"}],
            "retrieval_query": "unique_sparse_token",
            "retrieval_eval": True,
            "expected_behavior": "answer",
            "expected_chunk_ids": ["kb:domain-a:hybrid-target"],
            "expected_fact_refs": [],
            "must_include": [],
            "must_not_include": [],
            "notes": "test item",
        },
    ]
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    ds_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    cache_npy = tmp_path / "query_embeddings.npy"
    cache_meta = tmp_path / "query_embeddings_meta.json"
    np.save(cache_npy, np.asarray([q_vec, q_vec], dtype=np.float32), allow_pickle=False)
    cache_meta.write_text(
        json.dumps(
            {
                "dataset_sha256": ds_hash,
                "model_name": EMBEDDING_MODEL_NAME,
                "bge_query_prefix": BGE_QUERY_PREFIX,
                "dimension": EMBEDDING_DIM,
                "item_ids": ["det-dev-1", "det-test-1"],
            }
        ),
        encoding="utf-8",
    )

    out_json_1 = tmp_path / "r1.json"
    out_md_1 = tmp_path / "r1.md"
    out_json_2 = tmp_path / "r2.json"
    out_md_2 = tmp_path / "r2.md"

    run_evaluation(
        dataset_path=dataset_path,
        cache_npy=cache_npy,
        cache_meta_path=cache_meta,
        output_json=out_json_1,
        output_md=out_md_1,
        offline=True,
        facts_path=facts_path,
        detail_md_path=md_path,
        data_dir=data_dir,
        models_dir=models_dir,
    )
    run_evaluation(
        dataset_path=dataset_path,
        cache_npy=cache_npy,
        cache_meta_path=cache_meta,
        output_json=out_json_2,
        output_md=out_md_2,
        offline=True,
        facts_path=facts_path,
        detail_md_path=md_path,
        data_dir=data_dir,
        models_dir=models_dir,
    )
    assert out_json_1.read_text(encoding="utf-8") == out_json_2.read_text(encoding="utf-8")
    assert out_md_1.read_text(encoding="utf-8") == out_md_2.read_text(encoding="utf-8")
