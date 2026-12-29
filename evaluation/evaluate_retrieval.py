"""Offline deterministic retrieval ablation and dev-split gate evaluator.

Usage:
    python evaluation/evaluate_retrieval.py
    python evaluation/evaluate_retrieval.py --offline
    python evaluation/evaluate_retrieval.py --refresh-query-embeddings
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from conversation import PortfolioAssistantService  # noqa: E402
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
)

EVAL_DIR = ROOT_DIR / "evaluation"
DEFAULT_DATASET_PATH = EVAL_DIR / "dataset.jsonl"
DEFAULT_QUERY_CACHE_NPY = EVAL_DIR / "query_embeddings.npy"
DEFAULT_QUERY_CACHE_META = EVAL_DIR / "query_embeddings_meta.json"
DEFAULT_OUTPUT_JSON = EVAL_DIR / "baseline_results.json"
DEFAULT_OUTPUT_MD = EVAL_DIR / "BASELINE_RESULTS.md"
BGE_PREFIX_VERSION = "v1-bge-passage-prefix-once"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
            encoding="utf-8",
        ).strip()
    except Exception:
        return "unknown"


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


def _simulate_dev_gate_item(
    svc: PortfolioAssistantService,
    item: dict[str, Any],
) -> dict[str, Any]:
    """Evaluates current production gate on one dev item without calling any LLM."""
    q = _item_query_text(item)
    has_topic = len(item.get("turns", [])) > 1
    fast_intent, fast_reply = svc._classify_fast_path(q, has_substantive_topic=has_topic)

    if fast_reply is not None:
        if fast_intent in {"OUT_OF_SCOPE", "CONTACT"}:
            gate_outcome = "privacy_refusal"
        elif fast_intent == "CLARIFY":
            gate_outcome = "clarify"
        else:
            gate_outcome = "fast_path"
        return {
            "id": item["id"],
            "category": item["category"],
            "expected_behavior": item["expected_behavior"],
            "structured_match": False,
            "structured_match_kind": "unknown",
            "sparse_top_score": 0.0,
            "dense_top_score": None,
            "gate_outcome": gate_outcome,
            "raw_gate_path": f"fast_path:{fast_intent}",
            "top_chunk_id": None,
        }

    intent, secondary_intents = svc._detect_intents(q)
    matched_pids = svc.kb.match_project_ids(q)
    structured_evidence, _ = svc.kb.lookup_structured(
        intent,
        q,
        forced_project_ids=matched_pids or None,
        secondary_intents=secondary_intents,
    )
    has_structured_match = bool(structured_evidence)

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
    if can_short_circuit:
        direct_reply, _ = svc._format_deterministic_registry(
            intent,
            query=q,
            matched_pids=matched_pids,
            secondary_intents=secondary_intents,
        )
        if direct_reply:
            is_det_abstain = (
                (intent in {"SKILLS", "PROJECT_DISCOVERY"} and bool(q_words & {"kubernetes", "k8s", "rust", "golang", "terraform", "scala"}))
            )
            hits, stats = svc.kb.hybrid_search_with_meta(q, k=4, allow_cold_load=True)
            return {
                "id": item["id"],
                "category": item["category"],
                "expected_behavior": item["expected_behavior"],
                "structured_match": True,
                "structured_match_kind": "unknown",
                "sparse_top_score": round(float(stats["sparse_top_score"]), 4),
                "dense_top_score": round(float(stats["dense_top_score"]), 4) if stats["dense_top_score"] is not None else None,
                "gate_outcome": "abstain" if is_det_abstain else "answer",
                "raw_gate_path": "deterministic_abstain" if is_det_abstain else f"deterministic:{intent}",
                "top_chunk_id": hits[0]["chunk_id"] if hits else None,
            }

    hits, stats = svc.kb.hybrid_search_with_meta(q, k=4, allow_cold_load=True)
    should_abstain = svc.kb.should_abstain_unstructured(
        has_structured_match=has_structured_match,
        sparse_top_score=stats["sparse_top_score"],
        dense_available=stats["dense_available"],
        dense_top_score=stats["dense_top_score"],
    )
    return {
        "id": item["id"],
        "category": item["category"],
        "expected_behavior": item["expected_behavior"],
        "structured_match": has_structured_match,
        "structured_match_kind": "unknown",
        "sparse_top_score": round(float(stats["sparse_top_score"]), 4),
        "dense_top_score": round(float(stats["dense_top_score"]), 4) if stats["dense_top_score"] is not None else None,
        "gate_outcome": "abstain" if should_abstain else "answer",
        "raw_gate_path": "abstain" if should_abstain else f"llm_or_rag:{intent}",
        "top_chunk_id": hits[0]["chunk_id"] if hits else None,
    }


def _gate_matches_expected(gate_outcome: str, expected_behavior: str) -> bool:
    if expected_behavior in {"answer", "correct_premise"}:
        return gate_outcome == "answer"
    return gate_outcome == expected_behavior


def evaluate_dev_gate(
    items: list[dict[str, Any]],
    svc: PortfolioAssistantService,
) -> dict[str, Any]:
    """Evaluates current production gate strictly on the dev split (test split left untouched)."""
    dev_items = [it for it in items if it["split"] == "dev"]
    rows = [_simulate_dev_gate_item(svc, it) for it in dev_items]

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
        ok = _gate_matches_expected(row["gate_outcome"], row["expected_behavior"])
        if ok:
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

    return {
        "dev_item_count": len(rows),
        "passed_count": sum(1 for r in rows if _gate_matches_expected(r["gate_outcome"], r["expected_behavior"])),
        "false_accepts": false_accepts,
        "false_abstentions": false_abstentions,
        "other_mismatches": other_mismatches,
        "structured_match_kind_status": "unknown (production lookup_structured does not emit match-strength tags)",
        "by_category": dict(sorted(by_category.items())),
        "failures": failures,
        "items": rows,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Retrieval Ablation & Dev Gate Baseline Report (Step 3A)",
        "",
        f"- **HEAD Commit:** `{report['head_commit']}`",
        f"- **Dataset SHA-256:** `{report['dataset_sha256']}`",
        f"- **Embedding Model:** `{report['embedding_model']}` (`dim={EMBEDDING_DIM}`)",
        f"- **Thresholds:** `SPARSE_MIN_SIMILARITY={report['thresholds']['sparse_min_similarity']}`, `DENSE_ABSTAIN_THRESHOLD={report['thresholds']['dense_abstain_threshold']}` (provisional), `RRF_K={report['thresholds']['rrf_k']}`",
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

    lines.extend(["", "### By-Category Breakdown (All Modes)", "", "| Split | Mode | Category | Items | Hit@1 | Recall@5 | MRR@5 | Hit@5 |", "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |"])
    for split in ("dev", "test"):
        for mode in ("sparse", "dense", "hybrid"):
            by_cat = report["retrieval_ablation"][split][mode]["by_category"]
            for cat, m in by_cat.items():
                lines.append(
                    f"| {split} | {mode} | {cat} | {m['count']} | {m['hit_at_1']:.4f} | {m['recall_at_5']:.4f} | {m['mrr_at_5']:.4f} | {m['hit_at_5']:.4f} |"
                )

    gate = report["dev_gate"]
    lines.extend([
        "",
        "## 2. Dev Split Gate Baseline (Test Gate Intentionally Untouched in Step 3A)",
        "",
        f"- **Total Dev Items:** {gate['dev_item_count']}",
        f"- **Passed:** {gate['passed_count']} / {gate['dev_item_count']}",
        f"- **False Accepts:** {gate['false_accepts']}",
        f"- **False Abstentions:** {gate['false_abstentions']}",
        f"- **Other Mismatches:** {gate['other_mismatches']}",
        f"- **`structured_match_kind`:** {gate['structured_match_kind_status']}",
        "",
        "### Dev Gate Confusion by Category",
        "",
        "| Category | Total | Passed | False Accepts | False Abstentions | Other Mismatches |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cat, b in gate["by_category"].items():
        lines.append(
            f"| {cat} | {b['total']} | {b['passed']} | {b['false_accepts']} | {b['false_abstentions']} | {b['other_mismatches']} |"
        )

    lines.extend([
        "",
        "### Dev Gate Failures",
        "",
        "| ID | Category | `structured_match` | Sparse | Dense | Gate Outcome | Expected |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
    ])
    for f in gate["failures"]:
        dn = f"{f['dense_top_score']:.4f}" if f["dense_top_score"] is not None else "null"
        lines.append(
            f"| {f['id']} | {f['category']} | {str(f['structured_match']).lower()} | {f['sparse_top_score']:.4f} | {dn} | {f['gate_outcome']} | {f['expected_behavior']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    cache_npy: Path = DEFAULT_QUERY_CACHE_NPY,
    cache_meta_path: Path = DEFAULT_QUERY_CACHE_META,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    output_md: Path = DEFAULT_OUTPUT_MD,
    offline: bool = False,
    refresh_query_embeddings: bool = False,
    facts_path: Path = FACTS_PATH,
    detail_md_path: Path = DETAIL_MD_PATH,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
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
    cached_encoder = _CachedQueryEncoder(query_vec_map)

    kb = PortfolioKnowledgeEngine(
        facts_path=facts_path,
        detail_md_path=detail_md_path,
        data_dir=data_dir,
        models_dir=models_dir,
        dense_encoder=cached_encoder,
    )
    svc = PortfolioAssistantService.__new__(PortfolioAssistantService)
    svc.kb = kb
    svc._llm_clients = []
    svc._default_llm = object()
    svc.llm = svc._default_llm
    svc.fast_llm = svc._default_llm

    retrieval_ablation = evaluate_retrieval_ablation(items, kb, k=5)
    dev_gate = evaluate_dev_gate(items, svc)

    report = {
        "head_commit": _git_head_short(),
        "dataset_sha256": dataset_sha256,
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

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_md.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate offline retrieval ablation and dev-split gate.")
    parser.add_argument("--offline", action="store_true", help="Fail if query embedding cache is missing/mismatched.")
    parser.add_argument("--refresh-query-embeddings", action="store_true", help="Regenerate cached query embeddings.")
    args = parser.parse_args()

    try:
        report = run_evaluation(
            offline=args.offline,
            refresh_query_embeddings=args.refresh_query_embeddings,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    dev_h = report["retrieval_ablation"]["dev"]["hybrid"]["overall"]
    test_h = report["retrieval_ablation"]["test"]["hybrid"]["overall"]
    gate = report["dev_gate"]
    print(
        f"[OK] Eval complete | dev hybrid MRR@5={dev_h['mrr_at_5']:.4f} Recall@5={dev_h['recall_at_5']:.4f} | "
        f"test hybrid MRR@5={test_h['mrr_at_5']:.4f} Recall@5={test_h['recall_at_5']:.4f} | "
        f"dev_gate={gate['passed_count']}/{gate['dev_item_count']} "
        f"(FA={gate['false_accepts']}, FN={gate['false_abstentions']}, other={gate['other_mismatches']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
