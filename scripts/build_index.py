"""Build and validate precomputed dense BGE embeddings for detailed_knowledge.md.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from retrieval import (  # noqa: E402
    DATA_DIR,
    DETAIL_MD_PATH,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    MODELS_DIR,
    normalized_lf_bytes,
    normalized_lf_sha256,
    split_markdown_chunks,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _collect_model_provenance(models_dir: Path, encoder: object | None = None) -> dict:
    cache_files = []
    if models_dir.exists():
        for file_path in sorted(p for p in models_dir.rglob("*") if p.is_file()):
            rel = file_path.relative_to(models_dir).as_posix()
            cache_files.append(
                {
                    "path": rel,
                    "bytes": file_path.stat().st_size,
                    "sha256": _sha256_file(file_path),
                }
            )

    import fastembed

    provenance: dict = {
        "fastembed_version": fastembed.__version__,
        "cache_dir": "models",
        "cache_files": cache_files,
        "cache_total_bytes": sum(item["bytes"] for item in cache_files),
    }

    # Record resolved revision only if fastembed exposes one on the loaded model object.
    inner_model = getattr(encoder, "model", None) if encoder is not None else None
    model_dir = getattr(inner_model, "_model_dir", None)
    if model_dir is not None:
        model_dir_path = Path(model_dir)
        if model_dir_path.parent.name == "snapshots" and model_dir_path.name:
            provenance["resolved_revision"] = model_dir_path.name

    return provenance


def build_index(
    *,
    knowledge_path: Path = DETAIL_MD_PATH,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Builds vectors.npy, chunks_meta.json, and index_manifest.json from detailed_knowledge.md."""
    from fastembed import TextEmbedding

    md_bytes = normalized_lf_bytes(knowledge_path.read_bytes())
    corpus_hash = hashlib.sha256(md_bytes).hexdigest()
    md_text = md_bytes.decode("utf-8")

    _, records = split_markdown_chunks(
        md_text,
        source="knowledge/detailed_knowledge.md",
    )
    if not records:
        raise ValueError("No chunks parsed from detailed_knowledge.md.")

    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    encoder = TextEmbedding(
        model_name=EMBEDDING_MODEL_NAME,
        cache_dir=str(models_dir),
    )

    # Indexed documents NEVER receive the BGE query instruction prefix.
    texts_to_embed = [rec["embedded_text"] for rec in records]
    raw_vectors = list(encoder.embed(texts_to_embed))
    vectors = np.asarray(raw_vectors, dtype=np.float32)

    if vectors.shape != (len(records), EMBEDDING_DIM):
        raise ValueError(f"Expected shape {(len(records), EMBEDDING_DIM)}, got {vectors.shape}")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("Encountered zero-norm document vector.")
    vectors = (vectors / norms).astype(np.float32)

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

    manifest = {
        "model_name": EMBEDDING_MODEL_NAME,
        "dimension": EMBEDDING_DIM,
        "chunk_count": len(chunks_meta),
        "corpus_hash": corpus_hash,
        "embedding_text_rule": "Domain > Topic breadcrumb + chunk body (no query prefix on documents)",
        "model_provenance": _collect_model_provenance(models_dir, encoder=encoder),
    }

    np.save(data_dir / "vectors.npy", vectors, allow_pickle=False)
    (data_dir / "chunks_meta.json").write_bytes(
        (json.dumps(chunks_meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    (data_dir / "index_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    return manifest


def check_index(
    *,
    knowledge_path: Path = DETAIL_MD_PATH,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    require_model_cache: bool = False,
) -> list[str]:
    """Validates precomputed index artifacts offline without downloading or rebuilding."""
    errors: list[str] = []
    vectors_path = data_dir / "vectors.npy"
    meta_path = data_dir / "chunks_meta.json"
    manifest_path = data_dir / "index_manifest.json"

    for req_path in (knowledge_path, vectors_path, meta_path, manifest_path):
        if not req_path.exists():
            errors.append(f"Missing required file: {req_path}")
    if require_model_cache and (not models_dir.exists() or not any(p.is_file() for p in models_dir.rglob("*"))):
        errors.append(f"Missing or empty model cache directory: {models_dir}")
    if errors:
        return errors

    md_bytes = normalized_lf_bytes(knowledge_path.read_bytes())
    corpus_hash = hashlib.sha256(md_bytes).hexdigest()
    _, records = split_markdown_chunks(
        md_bytes.decode("utf-8"),
        source="knowledge/detailed_knowledge.md",
    )

    try:
        vectors = np.load(vectors_path, allow_pickle=False)
        chunks_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Failed to read index artifacts: {type(exc).__name__}: {exc}"]

    if manifest.get("model_name") != EMBEDDING_MODEL_NAME:
        errors.append(f"Manifest model_name mismatch: {manifest.get('model_name')}")
    if manifest.get("dimension") != EMBEDDING_DIM:
        errors.append(f"Manifest dimension mismatch: {manifest.get('dimension')}")
    if manifest.get("corpus_hash") != corpus_hash:
        errors.append("Manifest corpus_hash mismatch against detailed_knowledge.md")
    if manifest.get("chunk_count") != len(records):
        errors.append(f"Manifest chunk_count {manifest.get('chunk_count')} != {len(records)}")

    if not isinstance(chunks_meta, list) or len(chunks_meta) != len(records):
        errors.append("chunks_meta.json length mismatch")
    else:
        seen_ids: set[str] = set()
        for idx, (meta_row, rec) in enumerate(zip(chunks_meta, records)):
            cid = meta_row.get("chunk_id")
            if not cid or cid in seen_ids or cid != rec["chunk_id"]:
                errors.append(f"Chunk ID mismatch or duplicate at index {idx}: {cid}")
                break
            seen_ids.add(cid)
            if meta_row.get("content_hash") != rec["content_hash"]:
                errors.append(f"content_hash mismatch at index {idx} ({cid})")
                break

    if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32:
        errors.append(f"vectors.npy dtype must be float32, got {getattr(vectors, 'dtype', None)}")
    elif vectors.shape != (len(records), EMBEDDING_DIM):
        errors.append(f"vectors.npy shape {vectors.shape} != {(len(records), EMBEDDING_DIM)}")
    elif not np.all(np.isfinite(vectors)):
        errors.append("vectors.npy contains non-finite values")
    else:
        norms = np.linalg.norm(vectors, axis=1)
        if not np.all(np.abs(norms - 1.0) <= 1e-4):
            errors.append(f"vectors.npy row norms out of tolerance: min={norms.min():.6f}, max={norms.max():.6f}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or verify dense BGE embeddings for NEXUS RAG.")
    parser.add_argument("--check", action="store_true", help="Validate existing index artifacts without downloading.")
    parser.add_argument("--require-model-cache", action="store_true", help="Also require local models/ cache to be non-empty.")
    args = parser.parse_args()

    if args.check:
        errors = check_index(require_model_cache=args.require_model_cache)
        if errors:
            for err in errors:
                print(f"[ERROR] {err}", file=sys.stderr)
            return 1
        manifest = json.loads((DATA_DIR / "index_manifest.json").read_text(encoding="utf-8"))
        print(
            f"[OK] Index verified: {manifest['chunk_count']} chunks, "
            f"dim={manifest['dimension']}, model={manifest['model_name']}, "
            f"corpus_hash={manifest['corpus_hash'][:12]}..."
        )
        return 0

    manifest = build_index()
    print(
        f"[OK] Built dense index: {manifest['chunk_count']} chunks, "
        f"dim={manifest['dimension']}, model={manifest['model_name']}, "
        f"corpus_hash={manifest['corpus_hash'][:12]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
