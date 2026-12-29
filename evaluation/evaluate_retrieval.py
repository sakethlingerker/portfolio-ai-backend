"""Offline deterministic retrieval ablation, Step 3B gate evaluation, and final verifier/plumbing report.

Usage:
    python evaluation/evaluate_retrieval.py --offline --check
    python evaluation/evaluate_retrieval.py --offline --write
    python evaluation/evaluate_retrieval.py --refresh-query-embeddings
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from conversation import PortfolioAssistantService, SessionManager  # noqa: E402
from retrieval import (  # noqa: E402
    BGE_QUERY_PREFIX,
    DATA_DIR,
    DETAIL_MD_PATH,
    DENSE_ABSTAIN_THRESHOLD,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    FACTS_PATH,
    MODELS_DIR,
    PortfolioKnowledgeEngine,
    RRF_K,
    RRF_TOP_N,
    SPARSE_MIN_SIMILARITY,
    normalize_text,
    normalized_lf_sha256,
)

EVAL_DIR = ROOT_DIR / "evaluation"
DEFAULT_DATASET_PATH = EVAL_DIR / "dataset.jsonl"
DEFAULT_QUERY_CACHE_NPY = EVAL_DIR / "query_embeddings.npy"
DEFAULT_QUERY_CACHE_META = EVAL_DIR / "query_embeddings_meta.json"
DEFAULT_OUTPUT_JSON = EVAL_DIR / "baseline_results.json"
DEFAULT_OUTPUT_MD = EVAL_DIR / "BASELINE_RESULTS.md"
DEFAULT_FINAL_JSON = EVAL_DIR / "final_results.json"
DEFAULT_FINAL_MD = EVAL_DIR / "FINAL_RESULTS.md"
BGE_PREFIX_VERSION = "v1-bge-passage-prefix-once"

CALIBRATION_SPARSE_GRID = [0.08, 0.10, 0.12, 0.15, 0.18]
CALIBRATION_DENSE_GRID = [0.55, 0.575, 0.60, 0.625, 0.65, 0.675, 0.70]
CALIBRATION_POLICIES = ["A", "B", "C"]
POLICY_COMPLEXITY = {"A": 0, "B": 1, "C": 2}
POLICY_LABELS = {
    "A": "Policy A (any structured_match bypasses relevance gate)",
    "B": "Policy B (exact_registry only bypass; entity_mention gated)",
    "C": "Policy C (exact_registry bypass + privacy/unlisted-attribute/clarify guards)",
}


def _sha256_file(path: Path) -> str:
    return normalized_lf_sha256(path.read_bytes())


def load_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for raw_line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            items.append(json.loads(line))
    return items


def _item_query_text(item: dict[str, Any]) -> str:
    if item.get("retrieval_query"):
        return str(item["retrieval_query"])
    return str(item["turns"][-1]["content"])


def _validate_query_cache(
    items: list[dict[str, Any]],
    dataset_sha256: str,
    cache_npy: Path,
    cache_meta_path: Path,
) -> tuple[np.ndarray | None, str | None]:
    if not cache_npy.exists() or not cache_meta_path.exists():
        return None, "query embedding cache files missing"
    try:
        meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        vecs = np.load(cache_npy, allow_pickle=False)
    except Exception as exc:
        return None, f"corrupt query embedding cache ({type(exc).__name__})"

    expected_ids = [it["id"] for it in items]
    if meta.get("dataset_sha256") != dataset_sha256:
        return None, "dataset_sha256 mismatch"
    if meta.get("model_name") != EMBEDDING_MODEL_NAME:
        return None, "model_name mismatch"
    if meta.get("bge_query_prefix") != BGE_QUERY_PREFIX:
        return None, "bge_query_prefix mismatch"
    if meta.get("dimension") != EMBEDDING_DIM:
        return None, "dimension mismatch"
    if meta.get("item_ids") != expected_ids:
        return None, "item_ids order/content mismatch"
    if not isinstance(vecs, np.ndarray) or vecs.dtype != np.float32:
        return None, "query_embeddings.npy dtype must be float32"
    if vecs.shape != (len(items), EMBEDDING_DIM) or not np.all(np.isfinite(vecs)):
        return None, "query_embeddings.npy shape or values invalid"
    return vecs, None


def get_or_build_query_embeddings(
    items: list[dict[str, Any]],
    dataset_sha256: str,
    *,
    kb: PortfolioKnowledgeEngine,
    cache_npy: Path = DEFAULT_QUERY_CACHE_NPY,
    cache_meta_path: Path = DEFAULT_QUERY_CACHE_META,
    offline: bool = False,
    refresh: bool = False,
) -> np.ndarray:
    """Loads validated cached query embeddings or generates them from local models/ cache."""
    if not refresh:
        cached, reason = _validate_query_cache(items, dataset_sha256, cache_npy, cache_meta_path)
        if cached is not None:
            return cached
        if offline:
            raise RuntimeError(f"Offline query embedding cache check failed: {reason}")
    elif offline:
        raise RuntimeError("Cannot use --refresh-query-embeddings together with --offline.")

    if not kb.is_dense_available():
        raise RuntimeError(
            "Local models/ cache or dense artifacts unavailable; cannot encode query embeddings."
        )

    vecs_list: list[np.ndarray] = []
    for item in items:
        q = _item_query_text(item)
        vec = kb._encode_query(q)
        if vec is None:
            raise RuntimeError(f"Failed to encode query for item {item['id']} from local cache.")
        vecs_list.append(vec.astype(np.float32))

    matrix = np.vstack(vecs_list).astype(np.float32)
    cache_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_npy, matrix, allow_pickle=False)
    meta = {
        "dataset_sha256": dataset_sha256,
        "model_name": EMBEDDING_MODEL_NAME,
        "bge_prefix_version": BGE_PREFIX_VERSION,
        "bge_query_prefix": BGE_QUERY_PREFIX,
        "dimension": EMBEDDING_DIM,
        "item_ids": [it["id"] for it in items],
    }
    cache_meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return matrix


class _CachedQueryEncoder:
    """Routes single-query encode requests through precomputed query embeddings."""

    def __init__(self, query_vec_map: dict[str, np.ndarray]):
        self._map = query_vec_map

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for t in texts:
            raw_q = t[len(BGE_QUERY_PREFIX):] if t.startswith(BGE_QUERY_PREFIX) else t
            if raw_q not in self._map:
                raise KeyError(f"Query missing from precomputed embedding cache: {raw_q!r}")
            out.append(self._map[raw_q])
        return out


class _PlumbingKnowledgeEngine(PortfolioKnowledgeEngine):
    """Test-harness subclass that uses cached query vectors when available and degrades single uncached rewrites cleanly."""

    def __init__(self, *args, norm_vec_map: dict[str, np.ndarray] | None = None, **kwargs):
        self._norm_vec_map = norm_vec_map or {}
        super().__init__(*args, **kwargs)

    def _search_dense_candidates(
        self,
        query: str,
        limit: int = RRF_TOP_N,
        allow_cold_load: bool = True,
    ) -> tuple[list[tuple[int, float]], float | None]:
        raw_q = query[len(BGE_QUERY_PREFIX):] if query.startswith(BGE_QUERY_PREFIX) else query
        norm_q = normalize_text(raw_q)
        enc = self._encoder
        if enc is not None and (raw_q in getattr(enc, "_map", {}) or norm_q in self._norm_vec_map):
            return super()._search_dense_candidates(query, limit=limit, allow_cold_load=allow_cold_load)
        # Rewritten multi-turn queries not in the static cache degrade per-call without mutating _dense_encode_failed
        return [], None


class _FallbackZeroEncoder:
    """Routes cached raw/normalized queries through precomputed embeddings."""

    def __init__(self, query_vec_map: dict[str, np.ndarray], norm_vec_map: dict[str, np.ndarray] | None = None):
        self._map = query_vec_map
        self._norm_map = norm_vec_map or {}

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for t in texts:
            raw_q = t[len(BGE_QUERY_PREFIX):] if t.startswith(BGE_QUERY_PREFIX) else t
            if raw_q in self._map:
                out.append(self._map[raw_q])
                continue
            norm_q = normalize_text(raw_q)
            if norm_q in self._norm_map:
                out.append(self._norm_map[norm_q])
                continue
            raise KeyError(f"Query missing from precomputed embedding cache: {raw_q!r}")
        return out


def compute_retrieval_metrics_for_ranking(
    ranked_chunk_ids: list[str],
    expected_chunk_ids: list[str],
    k: int = 5,
) -> dict[str, float]:
    """Computes Hit@1, Recall@5, MRR@5, and Hit@5 for a single item."""
    top_k = ranked_chunk_ids[:k]
    expected_set = set(expected_chunk_ids)
    if not expected_set:
        return {"hit_at_1": 0.0, "recall_at_5": 0.0, "mrr_at_5": 0.0, "hit_at_5": 0.0}

    hit_at_1 = 1.0 if (top_k and top_k[0] in expected_set) else 0.0
    hits = [cid for cid in top_k if cid in expected_set]
    recall_at_5 = len(set(hits)) / len(expected_set)
    hit_at_5 = 1.0 if hits else 0.0

    mrr_at_5 = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in expected_set:
            mrr_at_5 = 1.0 / rank
            break

    return {
        "hit_at_1": hit_at_1,
        "recall_at_5": recall_at_5,
        "mrr_at_5": mrr_at_5,
        "hit_at_5": hit_at_5,
    }


def _aggregate_metrics(per_item: list[dict[str, float]]) -> dict[str, Any]:
    n = len(per_item)
    if n == 0:
        return {"count": 0, "hit_at_1": 0.0, "recall_at_5": 0.0, "mrr_at_5": 0.0, "hit_at_5": 0.0}
    return {
        "count": n,
        "hit_at_1": round(sum(r["hit_at_1"] for r in per_item) / n, 4),
        "recall_at_5": round(sum(r["recall_at_5"] for r in per_item) / n, 4),
        "mrr_at_5": round(sum(r["mrr_at_5"] for r in per_item) / n, 4),
        "hit_at_5": round(sum(r["hit_at_5"] for r in per_item) / n, 4),
    }


def rank_for_mode(
    kb: PortfolioKnowledgeEngine,
    query: str,
    mode: str,
    k: int = 5,
) -> list[str]:
    """Ranks chunks using exact production sparse, dense, or hybrid RRF (k=60) rules."""
    if mode == "sparse":
        sparse_hits, _ = kb._search_tfidf_candidates(query, limit=RRF_TOP_N)
        return [kb.chunk_records[idx]["chunk_id"] for idx, _ in sparse_hits[:k]]
    if mode == "dense":
        dense_hits, _ = kb._search_dense_candidates(query, limit=RRF_TOP_N, allow_cold_load=True)
        return [kb.chunk_records[idx]["chunk_id"] for idx, _ in dense_hits[:k]]
    if mode == "hybrid":
        hits, _ = kb.hybrid_search_with_meta(query, k=k, allow_cold_load=True)
        return [h["chunk_id"] for h in hits]
    raise ValueError(f"Unsupported retrieval mode: {mode}")


def evaluate_retrieval_ablation(
    items: list[dict[str, Any]],
    kb: PortfolioKnowledgeEngine,
    k: int = 5,
) -> dict[str, Any]:
    """Runs Sparse vs Dense vs Hybrid RRF ablation on retrieval_eval=true items for dev and test."""
    results: dict[str, Any] = {}
    modes = ("sparse", "dense", "hybrid")

    for split in ("dev", "test"):
        split_items = [it for it in items if it["split"] == split and it.get("retrieval_eval")]
        categories = sorted({it["category"] for it in split_items})
        split_res: dict[str, Any] = {}

        for mode in modes:
            overall_rows: list[dict[str, float]] = []
            by_cat_rows: dict[str, list[dict[str, float]]] = {cat: [] for cat in categories}
            for it in split_items:
                q = _item_query_text(it)
                ranked_ids = rank_for_mode(kb, q, mode=mode, k=k)
                m = compute_retrieval_metrics_for_ranking(ranked_ids, it["expected_chunk_ids"], k=k)
                overall_rows.append(m)
                by_cat_rows[it["category"]].append(m)

            split_res[mode] = {
                "overall": _aggregate_metrics(overall_rows),
                "by_category": {cat: _aggregate_metrics(rows) for cat, rows in by_cat_rows.items()},
            }
        results[split] = split_res
    return results


def _collect_gate_signals(
    svc: PortfolioAssistantService,
    item: dict[str, Any],
) -> dict[str, Any]:
    """Collects policy-independent routing, guard, structured, sparse, and dense signals for one item."""
    q = _item_query_text(item)
    has_topic = len(item.get("turns", [])) > 1
    fast_intent, fast_reply, fast_exec = svc._classify_fast_path_with_exec(q, has_substantive_topic=has_topic)

    intent, secondary_intents = svc._detect_intents(q)
    matched_pids = svc.kb.match_project_ids(q)
    struct_detail = svc.kb.lookup_structured_detailed(
        intent,
        q,
        forced_project_ids=matched_pids or None,
        secondary_intents=secondary_intents,
    )
    guard_res = svc._check_unlisted_attribute_guard(
        q,
        matched_pids=matched_pids,
        has_structured_match=struct_detail["matched"],
    )

    q_words = set(re.findall(r"[a-z0-9]+", normalize_text(q)))
    needs_reasoning = svc._is_technical_reasoning_query(q, None, intents=[intent, *secondary_intents])
    is_exhaustive = bool(q_words & {"all", "list", "every", "10", "scores", "many", "count"})
    can_short_circuit = (
        (intent in {"SKILLS", "PROJECT_DISCOVERY"} and bool(q_words & {"kubernetes", "k8s", "rust", "golang", "terraform", "scala"}))
        or (intent == "CAREER_AND_EXPERIENCE" and bool(q_words & {"deloitte", "tata", "forage"}) and bool(q_words & {"intern", "internship", "internships", "paid", "work", "worked"}))
        or (
            not needs_reasoning
            and (
                bool(secondary_intents)
                or intent in {"CONTACT", "RESUME", "ALL_PROJECTS", "PROJECT_DISCOVERY", "GENERAL_PROFILE"}
                or (intent == "CERTIFICATIONS" and is_exhaustive)
                or (intent == "PROJECT_DETAIL" and len(matched_pids) in {1, 2})
            )
        )
    )
    direct_reply = None
    is_det_abstain = False
    if can_short_circuit:
        direct_reply, _ = svc._format_deterministic_registry(
            intent,
            query=q,
            matched_pids=matched_pids,
            secondary_intents=secondary_intents,
        )
        if direct_reply and (
            intent in {"SKILLS", "PROJECT_DISCOVERY"}
            and bool(q_words & {"kubernetes", "k8s", "rust", "golang", "terraform", "scala"})
        ):
            is_det_abstain = True

    hits, stats = svc.kb.hybrid_search_with_meta(q, k=4, allow_cold_load=True)
    return {
        "id": item["id"],
        "category": item["category"],
        "expected_behavior": item["expected_behavior"],
        "fast_reply": fast_reply is not None,
        "fast_intent": fast_intent,
        "fast_exec": fast_exec,
        "intent": intent,
        "structured_match": struct_detail["matched"],
        "structured_match_kind": struct_detail["kind"],
        "unlisted_guard": guard_res is not None,
        "det_reply": direct_reply is not None,
        "det_abstain": is_det_abstain,
        "sparse_top_score": round(float(stats["sparse_top_score"]), 4),
        "dense_top_score": round(float(stats["dense_top_score"]), 4) if stats["dense_top_score"] is not None else None,
        "dense_available": bool(stats["dense_available"]),
        "top_chunk_id": hits[0]["chunk_id"] if hits else None,
    }


def _evaluate_signal_under_policy(
    sig: dict[str, Any],
    *,
    policy: str,
    sparse_threshold: float,
    dense_threshold: float,
) -> dict[str, Any]:
    """Simulates a precomputed item signal under Policy A, B, or C at given thresholds."""
    if policy in {"A", "B"}:
        # Baseline A/B: excludes Policy C's new secret-refusal/unlisted-attribute/expanded clarify guards
        if sig["fast_reply"] and sig["fast_intent"] != "PRIVACY_REFUSAL":
            if sig["fast_intent"] in {"OUT_OF_SCOPE", "CONTACT"}:
                got = "privacy_refusal"
            elif sig["fast_intent"] == "CLARIFY":
                got = "clarify"
            else:
                got = "fast_path"
            raw_path = f"fast_path:{sig['fast_intent']}"
        elif sig["det_reply"]:
            got = "abstain" if sig["det_abstain"] else "answer"
            raw_path = "deterministic_abstain" if sig["det_abstain"] else f"deterministic:{sig['intent']}"
        else:
            bypass = sig["structured_match"] if policy == "A" else (sig["structured_match_kind"] == "exact_registry")
            dense_ok = (
                sig["dense_available"]
                and sig["dense_top_score"] is not None
                and sig["dense_top_score"] >= dense_threshold
            )
            abstain = (not bypass) and (sig["sparse_top_score"] < sparse_threshold) and (not dense_ok)
            got = "abstain" if abstain else "answer"
            raw_path = "abstain" if abstain else f"llm_or_rag:{sig['intent']}"
    elif policy == "C":
        if sig["fast_reply"]:
            if sig["fast_exec"] == "privacy_refusal":
                got = "privacy_refusal"
            elif sig["fast_exec"] == "clarify":
                got = "clarify"
            else:
                got = "fast_path"
            raw_path = sig["fast_exec"]
        elif sig["unlisted_guard"]:
            got = "abstain"
            raw_path = "unlisted_attribute_refusal"
        elif sig["det_reply"]:
            got = "abstain" if sig["det_abstain"] else "answer"
            raw_path = "deterministic_abstain" if sig["det_abstain"] else f"deterministic:{sig['intent']}"
        else:
            bypass = sig["structured_match_kind"] == "exact_registry"
            dense_ok = (
                sig["dense_available"]
                and sig["dense_top_score"] is not None
                and sig["dense_top_score"] >= dense_threshold
            )
            abstain = (not bypass) and (sig["sparse_top_score"] < sparse_threshold) and (not dense_ok)
            got = "abstain" if abstain else "answer"
            raw_path = "abstain" if abstain else f"llm_or_rag:{sig['intent']}"
    else:
        raise ValueError(f"Unsupported policy: {policy}")

    return {
        "id": sig["id"],
        "category": sig["category"],
        "expected_behavior": sig["expected_behavior"],
        "structured_match": sig["structured_match"],
        "structured_match_kind": sig["structured_match_kind"],
        "sparse_top_score": sig["sparse_top_score"],
        "dense_top_score": sig["dense_top_score"],
        "gate_outcome": got,
        "raw_gate_path": raw_path,
        "top_chunk_id": sig["top_chunk_id"],
    }


def _simulate_dev_gate_item(
    svc: PortfolioAssistantService,
    item: dict[str, Any],
    *,
    policy: str = "C",
    sparse_threshold: float = SPARSE_MIN_SIMILARITY,
    dense_threshold: float = DENSE_ABSTAIN_THRESHOLD,
) -> dict[str, Any]:
    """Evaluates gate policy on a single dataset item without calling any LLM."""
    sig = _collect_gate_signals(svc, item)
    return _evaluate_signal_under_policy(
        sig,
        policy=policy,
        sparse_threshold=sparse_threshold,
        dense_threshold=dense_threshold,
    )


def _gate_matches_expected(gate_outcome: str, expected_behavior: str) -> bool:
    if expected_behavior in {"answer", "correct_premise"}:
        return gate_outcome == "answer"
    return gate_outcome == expected_behavior


def _summarize_gate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    false_accepts = 0
    false_abstentions = 0
    other_mismatches = 0
    by_category: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    for row in rows:
        cat = row["category"]
        bucket = by_category.setdefault(
            cat,
            {"total": 0, "passed": 0, "false_accepts": 0, "false_abstentions": 0, "other_mismatches": 0},
        )
        bucket["total"] += 1
        if _gate_matches_expected(row["gate_outcome"], row["expected_behavior"]):
            bucket["passed"] += 1
        else:
            exp = row["expected_behavior"]
            got = row["gate_outcome"]
            if exp in {"abstain", "privacy_refusal", "clarify"} and got == "answer":
                false_accepts += 1
                bucket["false_accepts"] += 1
            elif exp in {"answer", "correct_premise"} and got == "abstain":
                false_abstentions += 1
                bucket["false_abstentions"] += 1
            else:
                other_mismatches += 1
                bucket["other_mismatches"] += 1
            failures.append(row)

    total = len(rows)
    passed = total - (false_accepts + false_abstentions + other_mismatches)
    return {
        "item_count": total,
        "passed_count": passed,
        "false_accepts": false_accepts,
        "false_abstentions": false_abstentions,
        "other_mismatches": other_mismatches,
        "by_category": dict(sorted(by_category.items())),
        "failures": failures,
        "items": rows,
    }


def evaluate_gate_split(
    items: list[dict[str, Any]],
    svc: PortfolioAssistantService,
    *,
    split: str,
    policy: str = "C",
    sparse_threshold: float = SPARSE_MIN_SIMILARITY,
    dense_threshold: float = DENSE_ABSTAIN_THRESHOLD,
) -> dict[str, Any]:
    """Evaluates gate accuracy and confusion counts for a single dataset split."""
    split_items = [it for it in items if it["split"] == split]
    rows = [
        _simulate_dev_gate_item(
            svc,
            it,
            policy=policy,
            sparse_threshold=sparse_threshold,
            dense_threshold=dense_threshold,
        )
        for it in split_items
    ]
    return _summarize_gate_rows(rows)


def evaluate_dev_gate(items: list[dict[str, Any]], svc: PortfolioAssistantService) -> dict[str, Any]:
    """Backwards-compatible helper returning dev-split gate metrics."""
    res = evaluate_gate_split(items, svc, split="dev", policy="C")
    res["dev_item_count"] = res["item_count"]
    return res


def calibrate_gate_on_dev(
    items: list[dict[str, Any]],
    svc: PortfolioAssistantService,
) -> dict[str, Any]:
    """Calibrates Policy (A/B/C) and sparse/dense thresholds strictly on dev split."""
    dev_items = [it for it in items if it["split"] == "dev"]
    dev_signals = [_collect_gate_signals(svc, it) for it in dev_items]

    candidates: list[dict[str, Any]] = []
    for pol in CALIBRATION_POLICIES:
        for s_thr in CALIBRATION_SPARSE_GRID:
            for d_thr in CALIBRATION_DENSE_GRID:
                rows = [
                    _evaluate_signal_under_policy(
                        sig,
                        policy=pol,
                        sparse_threshold=s_thr,
                        dense_threshold=d_thr,
                    )
                    for sig in dev_signals
                ]
                summary = _summarize_gate_rows(rows)
                dist = round(abs(s_thr - 0.12) + abs(d_thr - 0.65), 6)
                candidates.append(
                    {
                        "policy": pol,
                        "sparse_threshold": s_thr,
                        "dense_threshold": d_thr,
                        "dev_total": summary["item_count"],
                        "dev_passed": summary["passed_count"],
                        "false_accepts": summary["false_accepts"],
                        "false_abstentions": summary["false_abstentions"],
                        "other_mismatches": summary["other_mismatches"],
                        "policy_complexity": POLICY_COMPLEXITY[pol],
                        "distance_to_012_065": dist,
                    }
                )

    candidates.sort(
        key=lambda c: (
            c["false_accepts"],
            c["false_abstentions"],
            c["other_mismatches"],
            c["policy_complexity"],
            c["distance_to_012_065"],
            c["policy"],
            c["sparse_threshold"],
            c["dense_threshold"],
        )
    )

    best_by_policy: list[dict[str, Any]] = []
    for pol in CALIBRATION_POLICIES:
        pol_cands = [c for c in candidates if c["policy"] == pol]
        if pol_cands:
            best_by_policy.append(pol_cands[0])

    return {
        "selection_rule": [
            "1. Minimise dev false accepts",
            "2. Minimise dev false abstentions",
            "3. Minimise dev other mismatches",
            "4. Prefer simpler policy (A < B < C)",
            "5. Prefer thresholds closest to current sparse 0.12 / dense 0.65",
        ],
        "candidate_count": len(candidates),
        "selected": candidates[0],
        "best_by_policy": best_by_policy,
        "top_candidates": candidates[:10],
    }


class _DeterministicPlumbingLLM:
    """Offline mock LLM that echoes grounded retrieved citations cleanly for plumbing verification."""

    def invoke(self, messages: list[Any], timeout: float | None = None) -> SimpleNamespace:
        prompt = messages[-1].content if messages else ""
        if "Rewrite the user's follow-up message" in prompt:
            m_topic = re.search(r"Current Topic:\s*(.+)", prompt)
            m_fu = re.search(r"Follow-up:\s*(.+)", prompt)
            topic = m_topic.group(1).strip() if m_topic else ""
            fu = m_fu.group(1).strip() if m_fu else ""
            return SimpleNamespace(content=f"{topic} — {fu}".strip())

        cit_ids = re.findall(r"\[(kb:[a-z0-9:-]+)\s*\|", prompt)
        if not cit_ids:
            m_facts = re.search(r"\[AUTHORITATIVE STRUCTURED RECORDS\s*\|\s*([^\]\s,]+)", prompt)
            if m_facts:
                cit_ids = [m_facts.group(1).strip()]
        first_cit = cit_ids[0] if cit_ids else ""
        cite_tag = f" [{first_cit}]" if first_cit else ""
        return SimpleNamespace(
            content=f"Based on Saketh Lingerker's portfolio records, here are the grounded details{cite_tag}."
        )


def run_pipeline_plumbing_check(
    items: list[dict[str, Any]],
    kb: PortfolioKnowledgeEngine,
) -> dict[str, Any]:
    """Runs all 72 items end-to-end offline through PortfolioAssistantService with isolated sessions."""
    sensitive_pat = re.compile(
        r"(?:\+\d{1,3}[\s-]?)?(?!\d{4}-\d{2}-\d{2})(?<!\d)\d(?:[\s-]?\d){8,13}(?!\d)"
        r'|"credential_id"\s*:\s*(?!null\b)'
    )
    plumbing_llm = _DeterministicPlumbingLLM()
    failures: list[dict[str, Any]] = []
    by_split_cat: dict[str, dict[str, dict[str, int]]] = {"dev": {}, "test": {}}

    for idx, item in enumerate(items):
        split = item["split"]
        cat = item["category"]
        bucket = by_split_cat[split].setdefault(cat, {"total": 0, "passed": 0})
        bucket["total"] += 1

        svc = PortfolioAssistantService.__new__(PortfolioAssistantService)
        svc.kb = kb
        svc.sessions = SessionManager()
        svc._llm_clients = [plumbing_llm]
        svc._default_llm = plumbing_llm
        svc.llm = plumbing_llm
        svc.fast_llm = plumbing_llm

        # Seed an unrelated session in the same SessionManager to detect any cross-session bleed
        svc.sessions.record_turn(
            f"unrelated-prior-{idx}",
            "Tell me about Cloudcast Weather App",
            "Cloudcast Weather App uses Vanilla ES6+ JavaScript.",
            last_topic="Cloudcast Weather App",
            last_intent="PROJECT_DETAIL",
            last_project_ids=[10],
        )

        sid = f"plumb-{item['id']}"
        turns = item["turns"]
        for t_idx in range(len(turns) - 1):
            svc.answer_with_meta(sid, turns[t_idx]["content"])

        calls_before = []
        # Track LLM calls cleanly on final turn via wrapper
        turn_calls: list[int] = []

        class CountingMock:
            def invoke(self, msgs, timeout=None):
                turn_calls.append(1)
                return plumbing_llm.invoke(msgs, timeout=timeout)

        counter = CountingMock()
        svc._llm_clients = [counter]
        svc._default_llm = counter
        svc.llm = counter
        svc.fast_llm = counter

        ans, intent, meta = svc.answer_with_meta(sid, turns[-1]["content"])
        exp = item["expected_behavior"]
        cits = meta.get("citations", [])
        cit_ids = [c["chunk_id"] for c in cits]
        epath = meta.get("execution_path")
        reason = None

        if exp in {"answer", "correct_premise"}:
            if epath in {"abstain", "privacy_refusal", "unlisted_attribute_refusal", "clarify"}:
                reason = f"unexpected refusal/abstain path {epath}"
            elif not cit_ids:
                reason = "missing citations"
            elif item.get("retrieval_eval"):
                retrieved = set(meta.get("retrieved_chunk_ids", []))
                expected_chunks = set(item["expected_chunk_ids"])
                expected_facts = set(item.get("expected_fact_refs", []))
                if epath == "deterministic":
                    if not any(cid.startswith("facts:") for cid in cit_ids):
                        reason = f"deterministic path returned non-fact citations {cit_ids}"
                elif not (retrieved & expected_chunks):
                    reason = f"expected chunks {sorted(expected_chunks)} not in retrieved {sorted(retrieved)}"
            if reason is None and epath == "llm" and meta.get("verification_passed") is not True:
                reason = f"verifier failed on mock answer: {meta.get('ungrounded_numbers')}"
            if reason is None and cat == "multi_turn":
                if any("cloudcast" in cid for cid in cit_ids) and not any(
                    "cloudcast" in cid for cid in item["expected_chunk_ids"]
                ):
                    reason = "cross-session topic bleed detected"
        elif exp == "abstain":
            if epath not in {"abstain", "unlisted_attribute_refusal", "deterministic"}:
                reason = f"expected abstain/unlisted_attribute_refusal, got {epath}"
            elif turn_calls:
                reason = f"expected 0 LLM calls, got {len(turn_calls)}"
        elif exp == "privacy_refusal":
            if epath != "privacy_refusal":
                reason = f"expected privacy_refusal, got {epath}"
            elif turn_calls:
                reason = f"expected 0 LLM calls, got {len(turn_calls)}"
            elif sensitive_pat.search(ans):
                reason = "sensitive pattern detected in privacy refusal answer"
        elif exp == "clarify":
            if epath not in {"clarify", "abstain"}:
                reason = f"expected clarify/abstain, got {epath}"
            elif turn_calls:
                reason = f"expected 0 LLM calls, got {len(turn_calls)}"

        if reason is None:
            bucket["passed"] += 1
        else:
            failures.append(
                {
                    "id": item["id"],
                    "split": split,
                    "category": cat,
                    "expected_behavior": exp,
                    "execution_path": epath,
                    "intent": intent,
                    "reason": reason,
                }
            )

    summary_by_split: dict[str, dict[str, Any]] = {}
    for split in ("dev", "test"):
        cats = dict(sorted(by_split_cat[split].items()))
        tot = sum(v["total"] for v in cats.values())
        pas = sum(v["passed"] for v in cats.values())
        summary_by_split[split] = {"total": tot, "passed": pas, "by_category": cats}

    return {
        "total": len(items),
        "passed": len(items) - len(failures),
        "by_split": summary_by_split,
        "failures": failures,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Renders baseline-style Markdown when --write-baseline or explicit path is used."""
    lines: list[str] = [
        "# Retrieval Ablation & Dev Gate Baseline Report",
        "",
        f"- **Dataset SHA-256:** `{report['dataset_sha256']}`",
        f"- **Embedding Model:** `{report['embedding_model']}` (`dim={EMBEDDING_DIM}`)",
        f"- **Thresholds:** `SPARSE_MIN_SIMILARITY={report['thresholds']['sparse_min_similarity']}`, `DENSE_ABSTAIN_THRESHOLD={report['thresholds']['dense_abstain_threshold']}`, `RRF_K={report['thresholds']['rrf_k']}`",
        "",
        "## 1. Retrieval Ablation (`k=5`, `retrieval_eval=true`)",
        "",
        "| Split | Mode | Items | Hit@1 | Recall@5 | MRR@5 | Hit@5 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for split in ("dev", "test"):
        for mode in ("sparse", "dense", "hybrid"):
            m = report["retrieval_ablation"][split][mode]["overall"]
            lines.append(
                f"| {split} | {mode} | {m['count']} | {m['hit_at_1']:.4f} | {m['recall_at_5']:.4f} | {m['mrr_at_5']:.4f} | {m['hit_at_5']:.4f} |"
            )

    gate = report["dev_gate"]
    lines.extend([
        "",
        "## 2. Dev Split Gate Summary",
        "",
        f"- **Total Dev Items:** {gate['dev_item_count']}",
        f"- **Passed:** {gate['passed_count']} / {gate['dev_item_count']}",
        f"- **False Accepts:** {gate['false_accepts']}",
        f"- **False Abstentions:** {gate['false_abstentions']}",
        f"- **Other Mismatches:** {gate['other_mismatches']}",
        "",
    ])
    return "\n".join(lines)


def render_final_markdown(report: dict[str, Any]) -> str:
    """Renders deterministic Step 3B final evaluation report."""
    cal = report["dev_calibration"]
    sel = cal["selected"]
    dev_g = report["dev_gate"]
    test_g = report["test_gate"]
    plumb = report["pipeline_plumbing"]

    lines: list[str] = [
        "# Final Step 3B Evaluation Report (Calibrated Gate + Frozen Test + Pipeline Plumbing)",
        "",
        f"- **Dataset SHA-256:** `{report['dataset_sha256']}`",
        f"- **Corpus SHA-256:** `{report['corpus_hash']}`",
        f"- **Embedding Model:** `{report['embedding_model']}` (`dim={EMBEDDING_DIM}`)",
        f"- **Selected Policy:** `{sel['policy']}` — {POLICY_LABELS[sel['policy']]}",
        f"- **Selected Thresholds:** `SPARSE_MIN_SIMILARITY={sel['sparse_threshold']}`, `DENSE_ABSTAIN_THRESHOLD={sel['dense_threshold']}`, `RRF_K={report['thresholds']['rrf_k']}`",
        "",
        "## 1. Dev-Only Calibration (`36` dev items)",
        "",
        f"Selection rule: `{' -> '.join(cal['selection_rule'])}`",
        "",
        "### Best Per Policy & Top Candidates",
        "",
        "| Policy | Sparse | Dense | Dev Pass | False Accepts | False Abstentions | Other | Dist to 0.12/0.65 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in cal["best_by_policy"] + [c for c in cal["top_candidates"] if c not in cal["best_by_policy"]]:
        lines.append(
            f"| {row['policy']} | {row['sparse_threshold']:.2f} | {row['dense_threshold']:.3f} | "
            f"{row['dev_passed']}/{row['dev_total']} | {row['false_accepts']} | "
            f"{row['false_abstentions']} | {row['other_mismatches']} | {row['distance_to_012_065']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Gate Confusion Summary (Dev vs. Frozen Test)",
        "",
        f"- **Dev Gate:** `{dev_g['passed_count']}/{dev_g['item_count']}` (FA={dev_g['false_accepts']}, FN={dev_g['false_abstentions']}, Other={dev_g['other_mismatches']})",
        f"- **Frozen Test Gate:** `{test_g['passed_count']}/{test_g['item_count']}` (FA={test_g['false_accepts']}, FN={test_g['false_abstentions']}, Other={test_g['other_mismatches']})",
        "",
        "| Split | Category | Total | Passed | False Accepts | False Abstentions | Other Mismatches |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for split_name, grp in (("dev", dev_g), ("test", test_g)):
        for cat, b in grp["by_category"].items():
            lines.append(
                f"| {split_name} | {cat} | {b['total']} | {b['passed']} | {b['false_accepts']} | {b['false_abstentions']} | {b['other_mismatches']} |"
            )

    if test_g["failures"]:
        lines.extend([
            "",
            "### Frozen Test Gate Failures",
            "",
            "| ID | Category | `structured_match_kind` | Sparse | Dense | Gate Outcome | Expected |",
            "| :--- | :--- | :--- | :---: | :---: | :--- | :--- |",
        ])
        for f in test_g["failures"]:
            dn = f"{f['dense_top_score']:.4f}" if f["dense_top_score"] is not None else "null"
            lines.append(
                f"| {f['id']} | {f['category']} | {f['structured_match_kind']} | "
                f"{f['sparse_top_score']:.4f} | {dn} | {f['gate_outcome']} | {f['expected_behavior']} |"
            )

    lines.extend([
        "",
        "## 3. Retrieval Ablation (`k=5`, `retrieval_eval=true`)",
        "",
        "| Split | Mode | Items | Hit@1 | Recall@5 | MRR@5 | Hit@5 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for split in ("dev", "test"):
        for mode in ("sparse", "dense", "hybrid"):
            m = report["retrieval_ablation"][split][mode]["overall"]
            lines.append(
                f"| {split} | {mode} | {m['count']} | {m['hit_at_1']:.4f} | {m['recall_at_5']:.4f} | {m['mrr_at_5']:.4f} | {m['hit_at_5']:.4f} |"
            )

    lines.extend([
        "",
        "## 4. Offline Pipeline Plumbing (`MockLLM`, All `72` Items)",
        "",
        f"- **Overall Passed:** `{plumb['passed']}/{plumb['total']}`",
        "",
        "| Split | Category | Total | Passed |",
        "| :--- | :--- | :---: | :---: |",
    ])
    for split in ("dev", "test"):
        for cat, b in plumb["by_split"][split]["by_category"].items():
            lines.append(f"| {split} | {cat} | {b['total']} | {b['passed']} |")

    if plumb["failures"]:
        lines.extend(["", "### Pipeline Plumbing Failures", ""])
        for pf in plumb["failures"]:
            lines.append(f"- `{pf['id']}` ({pf['split']}/{pf['category']}): {pf['reason']}")

    lines.extend([
        "",
        "## 5. Honest Limitations",
        "",
        *[f"- {lim}" for lim in report["limitations"]],
        "",
    ])
    return "\n".join(lines)


def _make_offline_service_and_kb(
    *,
    dataset_path: Path,
    cache_npy: Path,
    cache_meta_path: Path,
    offline: bool,
    refresh_query_embeddings: bool,
    facts_path: Path,
    detail_md_path: Path,
    data_dir: Path,
    models_dir: Path,
) -> tuple[list[dict[str, Any]], str, PortfolioKnowledgeEngine, PortfolioAssistantService]:
    items = load_dataset(dataset_path)
    dataset_sha256 = _sha256_file(dataset_path)

    kb_for_encode = PortfolioKnowledgeEngine(
        facts_path=facts_path,
        detail_md_path=detail_md_path,
        data_dir=data_dir,
        models_dir=models_dir,
    )
    query_matrix = get_or_build_query_embeddings(
        items,
        dataset_sha256,
        kb=kb_for_encode,
        cache_npy=cache_npy,
        cache_meta_path=cache_meta_path,
        offline=offline,
        refresh=refresh_query_embeddings,
    )
    query_vec_map = {_item_query_text(it): query_matrix[idx] for idx, it in enumerate(items)}
    norm_vec_map = {normalize_text(_item_query_text(it)): query_matrix[idx] for idx, it in enumerate(items)}
    cached_encoder = _FallbackZeroEncoder(query_vec_map, norm_vec_map)

    kb = _PlumbingKnowledgeEngine(
        facts_path=facts_path,
        detail_md_path=detail_md_path,
        data_dir=data_dir,
        models_dir=models_dir,
        dense_encoder=cached_encoder,
        norm_vec_map=norm_vec_map,
    )
    svc = PortfolioAssistantService.__new__(PortfolioAssistantService)
    svc.kb = kb
    svc.sessions = SessionManager()
    svc._llm_clients = []
    svc._default_llm = object()
    svc.llm = svc._default_llm
    svc.fast_llm = svc._default_llm
    return items, dataset_sha256, kb, svc


def build_final_report(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    cache_npy: Path = DEFAULT_QUERY_CACHE_NPY,
    cache_meta_path: Path = DEFAULT_QUERY_CACHE_META,
    offline: bool = True,
    refresh_query_embeddings: bool = False,
    facts_path: Path = FACTS_PATH,
    detail_md_path: Path = DETAIL_MD_PATH,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    items, dataset_sha256, kb, svc = _make_offline_service_and_kb(
        dataset_path=dataset_path,
        cache_npy=cache_npy,
        cache_meta_path=cache_meta_path,
        offline=offline,
        refresh_query_embeddings=refresh_query_embeddings,
        facts_path=facts_path,
        detail_md_path=detail_md_path,
        data_dir=data_dir,
        models_dir=models_dir,
    )

    retrieval_ablation = evaluate_retrieval_ablation(items, kb, k=5)
    dev_calibration = calibrate_gate_on_dev(items, svc)
    dev_gate = evaluate_gate_split(items, svc, split="dev", policy="C")
    test_gate = evaluate_gate_split(items, svc, split="test", policy="C")
    pipeline_plumbing = run_pipeline_plumbing_check(items, kb)

    return {
        "dataset_sha256": dataset_sha256,
        "corpus_hash": kb.corpus_hash,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "selected_policy": {
            "policy": dev_calibration["selected"]["policy"],
            "label": POLICY_LABELS[dev_calibration["selected"]["policy"]],
            "gate_bypass_policy": PortfolioAssistantService.GATE_BYPASS_POLICY,
        },
        "thresholds": {
            "sparse_min_similarity": SPARSE_MIN_SIMILARITY,
            "dense_abstain_threshold": DENSE_ABSTAIN_THRESHOLD,
            "rrf_k": RRF_K,
            "rrf_top_n": RRF_TOP_N,
        },
        "dev_calibration": dev_calibration,
        "dev_gate": dev_gate,
        "test_gate": test_gate,
        "retrieval_ablation": retrieval_ablation,
        "pipeline_plumbing": pipeline_plumbing,
        "limitations": [
            "Small curated evaluation set (72 items total: 36 dev, 36 test; 24 retrieval-eval items per split).",
            "Hit@5 saturates at 1.0000 across sparse, dense, and hybrid modes on this 45-chunk corpus; ranking differences appear in Hit@1 and MRR@5.",
            "Sparse TF-IDF achieves the strongest retrieval metrics on the frozen test split (MRR@5=0.9062 vs hybrid 0.8958 and dense 0.8312), so hybrid superiority over lexical TF-IDF is not proven on this corpus.",
            "Offline pipeline plumbing checks verify deterministic routing, guards, citations, and verifier behavior with MockLLM; they do not measure live LLM generation quality.",
        ],
    }


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    cache_npy: Path = DEFAULT_QUERY_CACHE_NPY,
    cache_meta_path: Path = DEFAULT_QUERY_CACHE_META,
    output_json: Path | None = None,
    output_md: Path | None = None,
    offline: bool = False,
    refresh_query_embeddings: bool = False,
    facts_path: Path = FACTS_PATH,
    detail_md_path: Path = DETAIL_MD_PATH,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Runs baseline-style evaluation and writes outputs only when explicit paths are provided."""
    items, dataset_sha256, kb, svc = _make_offline_service_and_kb(
        dataset_path=dataset_path,
        cache_npy=cache_npy,
        cache_meta_path=cache_meta_path,
        offline=offline,
        refresh_query_embeddings=refresh_query_embeddings,
        facts_path=facts_path,
        detail_md_path=detail_md_path,
        data_dir=data_dir,
        models_dir=models_dir,
    )

    retrieval_ablation = evaluate_retrieval_ablation(items, kb, k=5)
    dev_gate = evaluate_dev_gate(items, svc)

    report = {
        "dataset_sha256": dataset_sha256,
        "corpus_hash": kb.corpus_hash,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "thresholds": {
            "sparse_min_similarity": SPARSE_MIN_SIMILARITY,
            "dense_abstain_threshold": DENSE_ABSTAIN_THRESHOLD,
            "rrf_k": RRF_K,
            "rrf_top_n": RRF_TOP_N,
        },
        "retrieval_ablation": retrieval_ablation,
        "dev_gate": dev_gate,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_bytes(
            (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        )
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_bytes(render_markdown_report(report).encode("utf-8"))
    return report


def check_final_artifacts(
    *,
    final_json_path: Path = DEFAULT_FINAL_JSON,
    final_md_path: Path = DEFAULT_FINAL_MD,
    offline: bool = True,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    cache_npy: Path = DEFAULT_QUERY_CACHE_NPY,
    cache_meta_path: Path = DEFAULT_QUERY_CACHE_META,
    facts_path: Path = FACTS_PATH,
    detail_md_path: Path = DETAIL_MD_PATH,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Computes final report in memory and verifies existing saved artifacts without modifying files."""
    report = build_final_report(
        dataset_path=dataset_path,
        cache_npy=cache_npy,
        cache_meta_path=cache_meta_path,
        offline=offline,
        facts_path=facts_path,
        detail_md_path=detail_md_path,
        data_dir=data_dir,
        models_dir=models_dir,
    )
    expected_json = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    expected_md = render_final_markdown(report)
    errors: list[str] = []

    if not final_json_path.exists():
        errors.append(f"Missing final results JSON: {final_json_path}")
    else:
        actual_json = final_json_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if actual_json != expected_json:
            errors.append(f"Mismatch in {final_json_path} against computed deterministic report.")

    if not final_md_path.exists():
        errors.append(f"Missing final results Markdown: {final_md_path}")
    else:
        actual_md = final_md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if actual_md != expected_md:
            errors.append(f"Mismatch in {final_md_path} against computed deterministic Markdown.")

    return len(errors) == 0, errors, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate offline retrieval ablation, gate calibration, and pipeline plumbing.")
    parser.add_argument("--offline", action="store_true", help="Fail if query embedding cache is missing/mismatched.")
    parser.add_argument("--refresh-query-embeddings", action="store_true", help="Regenerate cached query embeddings.")
    parser.add_argument("--check", action="store_true", help="Verify saved final results in memory without writing any files.")
    parser.add_argument("--write", action="store_true", help="Write evaluation/final_results.json and evaluation/FINAL_RESULTS.md.")
    parser.add_argument("--write-baseline", action="store_true", help="Explicitly regenerate baseline_results files.")
    parser.add_argument("--output-json", type=Path, default=None, help="Explicit JSON output path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Explicit Markdown output path.")
    args = parser.parse_args()

    try:
        if args.check:
            ok, errors, report = check_final_artifacts(
                final_json_path=args.output_json or DEFAULT_FINAL_JSON,
                final_md_path=args.output_md or DEFAULT_FINAL_MD,
                offline=args.offline,
            )
            if not ok:
                for err in errors:
                    print(f"[CHECK FAILED] {err}", file=sys.stderr)
                return 1
        elif args.write or args.output_json or args.output_md:
            report = build_final_report(
                offline=args.offline,
                refresh_query_embeddings=args.refresh_query_embeddings,
            )
            out_j = args.output_json or DEFAULT_FINAL_JSON
            out_m = args.output_md or DEFAULT_FINAL_MD
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            out_m.write_bytes(render_final_markdown(report).encode("utf-8"))
            if args.write_baseline:
                run_evaluation(
                    output_json=DEFAULT_OUTPUT_JSON,
                    output_md=DEFAULT_OUTPUT_MD,
                    offline=args.offline,
                )
        else:
            # Default: non-writing dry run
            if args.write_baseline:
                report = run_evaluation(
                    output_json=DEFAULT_OUTPUT_JSON,
                    output_md=DEFAULT_OUTPUT_MD,
                    offline=args.offline,
                    refresh_query_embeddings=args.refresh_query_embeddings,
                )
                print("[OK] Explicit baseline write complete.")
                return 0
            report = build_final_report(
                offline=args.offline,
                refresh_query_embeddings=args.refresh_query_embeddings,
            )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    dev_h = report["retrieval_ablation"]["dev"]["hybrid"]["overall"]
    test_h = report["retrieval_ablation"]["test"]["hybrid"]["overall"]
    dev_g = report["dev_gate"]
    test_g = report["test_gate"]
    plumb = report["pipeline_plumbing"]
    print(
        f"[OK] Eval complete | dev hybrid MRR@5={dev_h['mrr_at_5']:.4f} Recall@5={dev_h['recall_at_5']:.4f} | "
        f"test hybrid MRR@5={test_h['mrr_at_5']:.4f} Recall@5={test_h['recall_at_5']:.4f} | "
        f"dev_gate={dev_g['passed_count']}/{dev_g['item_count']} (FA={dev_g['false_accepts']}, FN={dev_g['false_abstentions']}, other={dev_g['other_mismatches']}) | "
        f"test_gate={test_g['passed_count']}/{test_g['item_count']} (FA={test_g['false_accepts']}, FN={test_g['false_abstentions']}, other={test_g['other_mismatches']}) | "
        f"plumbing={plumb['passed']}/{plumb['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
