from collections import Counter
import difflib
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Protocol
import numpy as np
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

logger = logging.getLogger("portfolio_ai")

BASE_DIR = Path(__file__).resolve().parent
FACTS_PATH = BASE_DIR / "knowledge" / "structured_facts.json"
DETAIL_MD_PATH = BASE_DIR / "knowledge" / "detailed_knowledge.md"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
# fastembed 0.10.0 OnnxTextEmbedding.query_embed() does not prepend BGE's query prefix;
# apply this prefix exactly once on queries and never on indexed passages.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Dev-calibrated on Step 3B frozen dataset (dev split, 36 items;
# dataset sha256: c78657fa6f4316e50225957cb3d3edc7773d0d37eea08f7a33a7fbf8d33ccacc) under Policy C
# (exact-only bypass + privacy/attribute/clarify guards) with selection rule:
# min dev FA -> min dev FN -> min other -> simpler policy -> closest to 0.12/0.65.
# SPARSE_MIN_SIMILARITY=0.12 and DENSE_ABSTAIN_THRESHOLD=0.65 achieve 36/36 (FA=0, FN=0, Other=0).
SPARSE_MIN_SIMILARITY = 0.12
DENSE_ABSTAIN_THRESHOLD = 0.65
RRF_K = 60
RRF_TOP_N = 20
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "false").strip().lower() == "true"

_SHARED_ENCODER_LOCK = threading.Lock()
_SHARED_ENCODERS: dict[tuple[str, str], Any] = {}


class Reranker(Protocol):
    """Optional post-retrieval reranking interface (V2 hook)."""

    def rerank(self, query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]: ...


class NoOpReranker:
    """Default pass-through reranker returning top-k RRF-ordered hits unchanged."""

    def rerank(self, query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        return hits[:top_k]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "general"


def normalized_lf_bytes(raw_bytes: bytes) -> bytes:
    """Normalizes CRLF and standalone CR line endings to LF for cross-platform hashing."""
    return raw_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def normalized_lf_sha256(raw_bytes: bytes) -> str:
    """Computes SHA-256 over LF-normalized bytes."""
    return hashlib.sha256(normalized_lf_bytes(raw_bytes)).hexdigest()


def split_markdown_chunks(
    md_text: str,
    source: str = "knowledge/detailed_knowledge.md",
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Single source of truth for heading-aware chunking, IDs, and embedded text."""
    md_text = md_text.replace("\r\n", "\n").replace("\r", "\n")
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "Domain"), ("##", "Topic")]
    )
    header_docs = md_splitter.split_text(md_text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=150)
    docs = splitter.split_documents(header_docs)

    seen_ids: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    for doc in docs:
        domain = str(doc.metadata.get("Domain", "General")).strip()
        topic = str(doc.metadata.get("Topic", "Overview")).strip()
        heading = f"{domain} > {topic}"
        body = doc.page_content
        # MarkdownHeaderTextSplitter strips # and ## headings into metadata; prepend breadcrumb once.
        embedded_text = body if body.startswith(heading) else f"{heading}\n{body}"
        content_hash = hashlib.sha256(embedded_text.encode("utf-8")).hexdigest()

        base_id = f"kb:{_slugify(domain)}:{_slugify(topic)}"
        count = seen_ids.get(base_id, 0) + 1
        seen_ids[base_id] = count
        chunk_id = base_id if count == 1 else f"{base_id}-{count}"

        records.append(
            {
                "chunk_id": chunk_id,
                "source": source,
                "domain": domain,
                "topic": topic,
                "heading": heading,
                "char_count": len(embedded_text),
                "content_hash": content_hash,
                "text": body,
                "embedded_text": embedded_text,
            }
        )
    return docs, records

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "can", "could", "may", "might", "must", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "about", "like",
    "through", "after", "over", "between", "out", "against", "during",
    "without", "before", "under", "around", "among", "and", "but", "if",
    "or", "because", "until", "while", "what", "which", "who", "whom",
    "this", "that", "these", "those", "am", "it", "its", "he", "him",
    "his", "me", "my", "we", "our", "you", "your", "they", "them", "their",
    "tell", "give", "show", "please", "pls", "explain", "describe", "using",
    "where", "there", "other", "could", "would", "should", "about", "these",
}

SYNONYM_MAP = {
    "clg": "college",
    "univ": "university",
    "exp": "experience",
    "projct": "project",
    "proj": "project",
    "projs": "projects",
    "hyd": "hyderabad",
    "iiith": "iiit hyderabad",
    "ssc": "secondary school 10th",
    "inter": "intermediate 12th",
    "cv": "resume",
    "cert": "certification",
    "certs": "certifications",
    "pkg": "compensation ctc",
    "package": "compensation ctc",
    "salary": "compensation ctc",
    "num": "number phone",
    "deployed": "live demo",
    "demos": "demo live",
    "prod": "production deployment",
    "kab": "when joining date",
    "relocation": "relocate location",
}

# Explicit project entity triggers only (kept strictly separate from generic tech/profile terms
# such as "resume", "gemini", "s3", "price", "minor", "api", "rag").
EXPLICIT_PROJECT_TRIGGERS: dict[int, list[str]] = {
    1: [
        "enterprise ready rag agent",
        "enterprise ready rag",
        "enterprise rag agent",
        "enterprise rag",
        "rag agent",
        "arxiv",
    ],
    2: [
        "vehicle insurance mlops pipeline",
        "vehicle insurance mlops",
        "vehicle insurance",
        "insurance mlops",
        "mlops pipeline",
        "mlops project",
        "mlops repo",
    ],
    3: [
        "smart feedback collection and analysis system",
        "smart feedback collection",
        "smart feedback",
        "feedback collection",
        "feedback system",
        "feedback analysis",
    ],
    4: [
        "ats resume expert pro",
        "ats resume expert",
        "ats resume",
        "resume tracking",
        "resume expert",
    ],
    5: [
        "ai virtual interior designer",
        "virtual interior designer",
        "virtual interior",
        "interior designer",
    ],
    6: [
        "crop recommendation system",
        "crop recommendation",
        "crop yield prediction model",
        "crop yield prediction",
        "crop yield",
    ],
    7: [
        "real time flight fare prediction",
        "flight fare prediction",
        "flight fare",
        "flight price",
    ],
    8: [
        "clearview",
        "air quality insights",
        "air quality insight",
        "air quality",
    ],
    9: [
        "polyglot ai",
        "polyglot",
        "language detection",
    ],
    10: [
        "cloudcast weather app",
        "cloudcast weather",
        "cloudcast",
        "openweather",
    ],
}

_BASE_QUERY_VOCAB = {
    "projects", "project", "school", "skills", "skill", "stack", "resume",
    "certification", "certifications", "certificate", "certificates", "certified",
    "experience", "experienced", "internship", "intern", "training", "education",
    "contact", "location", "based", "availability", "available", "target", "roles",
    "strongest", "featured", "compare", "details", "summary", "profile", "overview",
    "background", "leadership", "mentor", "mentored", "coordinator", "github",
    "linkedin", "portfolio", "download", "email", "phone", "number", "reach",
    "touch", "python", "flask", "docker", "kubernetes", "react", "streamlit",
    "tensorflow", "pytorch", "fastapi", "uvicorn", "langchain", "chromadb",
    "faiss", "gemini", "vader", "textblob", "bcrypt", "sqlalchemy", "sqlite",
    "mongodb", "pandas", "numpy", "geopandas", "plotly", "matplotlib", "xgboost",
    "wordcloud", "openweather", "clearview", "polyglot", "cloudcast", "vehicle",
    "insurance", "enterprise", "arxiv", "flight", "interior", "feedback",
    "joining", "notice", "period", "relocate", "relocation", "compensation",
    "salary", "fresher", "status", "working", "employed", "offer", "deloitte",
    "forage", "simulation", "simulations", "hyderabad", "speech", "research",
    "paper", "papers", "publication", "publications", "publish", "published",
    "whisperx", "subtitle", "intermediate", "college", "university", "btech",
    "degree", "scores", "score", "british", "council", "credential", "credentials",
    "system", "prompt", "architecture", "stage", "stages", "pipeline", "model",
    "models", "deploy", "deployment", "working", "hiring", "recruiter", "hello",
    "integrating", "integration", "integrated", "tradeoff", "tradeoffs", "provider", "consumer",
    "thanks", "thank", "please", "explain", "describe", "check", "built",
}


def _build_domain_vocab() -> set[str]:
    vocab = set(_BASE_QUERY_VOCAB) | set(STOP_WORDS)
    for val in SYNONYM_MAP.values():
        vocab.update(w for w in val.split() if w.isalpha() and len(w) >= 5)
    for phrases in EXPLICIT_PROJECT_TRIGGERS.values():
        for phrase in phrases:
            vocab.update(w for w in phrase.split() if w.isalpha() and len(w) >= 5)
    if FACTS_PATH.exists():
        try:
            raw_facts = FACTS_PATH.read_text(encoding="utf-8").lower()
            vocab.update(w for w in re.findall(r"[a-z]+", raw_facts) if len(w) >= 5)
        except OSError:
            pass
    if DETAIL_MD_PATH.exists():
        try:
            raw_md = DETAIL_MD_PATH.read_text(encoding="utf-8").lower()
            vocab.update(w for w in re.findall(r"[a-z]+", raw_md) if len(w) >= 5)
        except OSError:
            pass
    return vocab


DOMAIN_VOCAB: set[str] = _build_domain_vocab()
_DOMAIN_VOCAB_LIST: list[str] = sorted(DOMAIN_VOCAB)


def correct_token(token: str) -> str:
    """Applies conservative typo tolerance for domain tokens of length >= 5."""
    if (
        not token.isalpha()
        or len(token) < 5
        or token in SYNONYM_MAP
        or token in DOMAIN_VOCAB
    ):
        return token
    matches = difflib.get_close_matches(token, _DOMAIN_VOCAB_LIST, n=1, cutoff=0.82)
    return matches[0] if matches else token


def normalize_tokens(text: str, expand_synonyms: bool = True) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    out: list[str] = []
    for tok in tokens:
        fixed = correct_token(tok)
        if expand_synonyms and fixed in SYNONYM_MAP:
            out.extend(SYNONYM_MAP[fixed].split())
        else:
            out.append(fixed)
    return out


def normalize_text(text: str) -> str:
    return " ".join(normalize_tokens(text, expand_synonyms=True))


def extract_features(text: str) -> list[str]:
    words = [
        w for w in normalize_tokens(text, expand_synonyms=True)
        if w not in STOP_WORDS and len(w) > 1
    ]

    char_ngrams = []
    for w in words:
        if len(w) >= 4:
            for i in range(len(w) - 2):
                char_ngrams.append(f"c_{w[i:i+3]}")

    return words + words + char_ngrams


class PortfolioKnowledgeEngine:
    """Combines deterministic JSON registry lookups with TF-IDF + dense hybrid Markdown retrieval."""

    MIN_SIMILARITY = SPARSE_MIN_SIMILARITY

    def __init__(
        self,
        *,
        facts_path: Path = FACTS_PATH,
        detail_md_path: Path = DETAIL_MD_PATH,
        data_dir: Path = DATA_DIR,
        models_dir: Path = MODELS_DIR,
        dense_encoder: Any = None,
        reranker: Reranker | None = None,
    ):
        self.facts_path = Path(facts_path)
        self.detail_md_path = Path(detail_md_path)
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.reranker: Reranker = reranker if reranker is not None else NoOpReranker()

        if not self.facts_path.exists() or not self.detail_md_path.exists():
            raise FileNotFoundError("Knowledge files missing inside knowledge/ directory.")

        with open(self.facts_path, "r", encoding="utf-8") as f:
            self.facts = json.load(f)

        md_bytes = normalized_lf_bytes(self.detail_md_path.read_bytes())
        self.corpus_hash = hashlib.sha256(md_bytes).hexdigest()
        md_text = md_bytes.decode("utf-8")

        self.docs, self.chunk_records = split_markdown_chunks(
            md_text,
            source="knowledge/detailed_knowledge.md",
        )

        # Lexical retriever is TF-IDF (explicitly not BM25).
        self.doc_features = [
            extract_features(" ".join(d.metadata.values()) + " " + d.page_content)
            for d in self.docs
        ]
        n_docs = len(self.docs)
        df = Counter()
        for feats in self.doc_features:
            for feat in set(feats):
                df[feat] += 1

        self.idf = {
            feat: math.log((n_docs + 1) / (count + 1)) + 1
            for feat, count in df.items()
        }
        self.doc_vectors = [self._to_tfidf(feats) for feats in self.doc_features]
        self.project_stage_sections = self._parse_project_sections(md_text)

        self._encoder_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._encoder = dense_encoder
        self._encoder_injected = dense_encoder is not None
        self._dense_encode_failed = False
        self._dense_assets_ready = False
        self._vectors: np.ndarray | None = None
        self._chunks_meta: list[dict[str, Any]] = []
        self._index_manifest: dict[str, Any] = {}
        self._load_and_validate_dense_assets()

    def _has_model_cache(self) -> bool:
        if not self.models_dir.exists() or not self.models_dir.is_dir():
            return False
        return any(p.is_file() for p in self.models_dir.rglob("*"))

    def _degrade_dense(self, reason: str) -> None:
        self._dense_assets_ready = False
        self._vectors = None
        self._chunks_meta = []
        self._index_manifest = {}
        logger.warning("Dense retrieval unavailable (%s); degrading to TF-IDF sparse-only.", reason)

    def _load_and_validate_dense_assets(self) -> None:
        vectors_path = self.data_dir / "vectors.npy"
        meta_path = self.data_dir / "chunks_meta.json"
        manifest_path = self.data_dir / "index_manifest.json"

        if not (vectors_path.exists() and meta_path.exists() and manifest_path.exists()):
            self._degrade_dense("missing data index artifacts")
            return

        if not self._encoder_injected and not self._has_model_cache():
            self._degrade_dense("missing or empty local models/ cache")
            return

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            chunks_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vectors = np.load(vectors_path, allow_pickle=False)
        except Exception as exc:
            self._degrade_dense(f"corrupt dense artifacts ({type(exc).__name__})")
            return

        if not isinstance(manifest, dict) or not isinstance(chunks_meta, list):
            self._degrade_dense("invalid manifest or metadata structure")
            return

        if manifest.get("model_name") != EMBEDDING_MODEL_NAME or manifest.get("dimension") != EMBEDDING_DIM:
            self._degrade_dense("manifest model/dimension mismatch")
            return

        if manifest.get("corpus_hash") != self.corpus_hash:
            self._degrade_dense("corpus hash mismatch against detailed_knowledge.md")
            return

        if len(chunks_meta) != len(self.chunk_records) or manifest.get("chunk_count") != len(self.chunk_records):
            self._degrade_dense("chunk count mismatch")
            return

        seen_ids: set[str] = set()
        for meta_row, parsed_row in zip(chunks_meta, self.chunk_records):
            cid = meta_row.get("chunk_id")
            if not cid or cid in seen_ids or cid != parsed_row["chunk_id"]:
                self._degrade_dense("chunk_id alignment mismatch")
                return
            seen_ids.add(cid)
            if meta_row.get("content_hash") != parsed_row["content_hash"]:
                self._degrade_dense("chunk content_hash mismatch")
                return

        if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32:
            self._degrade_dense("vectors.npy must be float32")
            return
        if vectors.shape != (len(self.chunk_records), EMBEDDING_DIM):
            self._degrade_dense("vectors.npy shape mismatch")
            return
        if not np.all(np.isfinite(vectors)):
            self._degrade_dense("vectors.npy contains non-finite values")
            return
        norms = np.linalg.norm(vectors, axis=1)
        if not np.all(np.abs(norms - 1.0) <= 1e-3):
            self._degrade_dense("vectors.npy rows are not L2-normalized")
            return

        self._index_manifest = manifest
        self._chunks_meta = chunks_meta
        self._vectors = vectors
        self._dense_assets_ready = True

    def is_dense_available(self) -> bool:
        """Checks artifact + local cache + live corpus hash validity without loading the ONNX model."""
        if self._dense_encode_failed or not self._dense_assets_ready:
            return False
        if not (
            (self.data_dir / "vectors.npy").exists()
            and (self.data_dir / "chunks_meta.json").exists()
            and (self.data_dir / "index_manifest.json").exists()
        ):
            return False
        try:
            live_hash = normalized_lf_sha256(self.detail_md_path.read_bytes())
        except OSError:
            return False
        if live_hash != self._index_manifest.get("corpus_hash"):
            return False
        if self._encoder_injected:
            return True
        return self._has_model_cache()

    def is_encoder_warm(self) -> bool:
        """Returns True if an encoder instance is already initialized in memory."""
        if self._encoder is not None:
            return True
        cache_key = (EMBEDDING_MODEL_NAME, str(self.models_dir.resolve()))
        with _SHARED_ENCODER_LOCK:
            return cache_key in _SHARED_ENCODERS

    def _get_or_init_encoder(self) -> Any | None:
        if self._encoder is not None:
            return self._encoder
        if not self.is_dense_available():
            return None
        cache_key = (EMBEDDING_MODEL_NAME, str(self.models_dir.resolve()))
        with self._encoder_lock:
            if self._encoder is not None:
                return self._encoder
            if not self.is_dense_available():
                return None
            with _SHARED_ENCODER_LOCK:
                if cache_key in _SHARED_ENCODERS:
                    self._encoder = _SHARED_ENCODERS[cache_key]
                    return self._encoder
                try:
                    from fastembed import TextEmbedding

                    enc = TextEmbedding(
                        model_name=EMBEDDING_MODEL_NAME,
                        cache_dir=str(self.models_dir),
                        local_files_only=True,
                    )
                    _SHARED_ENCODERS[cache_key] = enc
                    self._encoder = enc
                except Exception as exc:
                    self._dense_encode_failed = True
                    logger.warning(
                        "Failed to initialize local fastembed encoder (%s); degrading to sparse-only.",
                        type(exc).__name__,
                    )
                    return None
        return self._encoder

    def _encode_query(self, query: str) -> np.ndarray | None:
        encoder = self._get_or_init_encoder()
        if encoder is None:
            return None
        prefixed_query = f"{BGE_QUERY_PREFIX}{query}"
        try:
            with self._encode_lock:
                raw_vecs = list(encoder.embed([prefixed_query]))
            if not raw_vecs:
                raise ValueError("Encoder returned empty output")
            vec = np.asarray(raw_vecs[0], dtype=np.float32)
            if vec.shape != (EMBEDDING_DIM,) or not np.all(np.isfinite(vec)):
                raise ValueError(f"Unexpected query embedding shape/values: {vec.shape}")
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0:
                raise ValueError("Zero-norm query embedding")
            return vec / norm
        except Exception as exc:
            self._dense_encode_failed = True
            logger.warning(
                "Dense query encoding failed (%s); degrading to sparse-only.",
                type(exc).__name__,
            )
            return None

    @staticmethod
    def _normalize_stage_label(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))

    _STAGE_TITLE_ALIASES: dict[int, dict[str, int]] = {
        1: {
            "document ingestion parsing": 1,
            "pdf upload pymupdf ingestion": 1,
            "recursive semantic chunking": 2,
            "parent child recursive chunking": 2,
            "table to markdown recursive semantic chunking": 2,
            "table to markdown parent child recursive chunking": 2,
            "dual vector indexing": 3,
            "faiss vector indexing": 3,
            "faiss chromadb vector indexing": 3,
            "sentence transformers faiss vector indexing": 3,
            "similarity retrieval context injection": 4,
            "similarity retrieval intent routing": 4,
            "similarity retrieval keyword boost": 4,
            "similarity retriever context injector": 4,
            "similarity retriever table figure keyword boost": 4,
            "llm inference generation": 5,
            "llm synthesis": 5,
            "groq llama 3 3 70b llm generator": 5,
            "groq api llama 3 1 3 3 70b generator": 5,
            "grounded output citation verification": 6,
            "grounded verification ui": 6,
            "source snippet rendering ui": 6,
            "streamlit ui with page level source snippets": 6,
        },
        2: {
            "cloud data ingestion": 1,
            "mongodb atlas cloud data ingestion": 1,
            "schema driven data validation": 2,
            "schema driven validation": 2,
            "config driven schema data validation": 2,
            "feature transformation": 3,
            "feature engineering data transformation": 3,
            "model training evaluation": 4,
            "model training s3 benchmark promotion": 4,
            "model training s3 benchmark evaluation": 4,
            "docker containerization": 5,
            "docker container build aws ecr push": 5,
            "automated ci cd deployment": 6,
            "github actions ci cd to aws ec2 runner": 6,
        },
        3: {
            "pyjwt security werkzeug rbac layer": 3,
            "jwt security bcrypt rbac layer": 3,
            "sequential sentiment emotion pipeline": 4,
            "multi engine sentiment emotion pipeline": 4,
        },
        4: {
            "cached pymupdf jpeg rendering": 1,
            "stage 01 cached pymupdf jpeg rendering": 1,
            "digital pdf resume extraction": 1,
            "multi format pdf resume extraction": 1,
            "pdf extraction": 1,
            "stage 01 pdf extraction": 1,
            "pdf resume ingestion pymupdf parsing": 1,
        },
        8: {
            "public interactive exploration web ui": 6,
            "streamlit public interactive exploration ui": 6,
        },
    }

    def validate_stage_title(self, project_id: int, stage_title: str | None) -> str | None:
        """Validates a client-supplied stage_title against canonical stages or known aliases."""
        if not isinstance(stage_title, str) or not stage_title.strip():
            return None
        norm = self._normalize_stage_label(stage_title)
        if not norm:
            return None
        proj = next((p for p in self.facts.get("projects", []) if p["id"] == project_id), None)
        canonical_stages = proj.get("stages", []) if proj else []
        for st_name in canonical_stages:
            if self._normalize_stage_label(st_name) == norm:
                return st_name
        stripped = re.sub(r"^stage\s*0*\d+\s*", "", norm).strip()
        if stripped:
            for st_name in canonical_stages:
                if self._normalize_stage_label(st_name) == stripped:
                    return st_name
        aliases = self._STAGE_TITLE_ALIASES.get(project_id, {})
        stage_num = aliases.get(norm) or aliases.get(stripped)
        if stage_num is not None:
            if 1 <= stage_num <= len(canonical_stages):
                return canonical_stages[stage_num - 1]
            return re.sub(r"[\r\n]+", " ", stage_title).strip()[:120]
        return None

    def _parse_project_sections(self, md_text: str) -> dict[int, dict]:
        """Indexes per-project architecture sections from detailed_knowledge.md without cross-project bleed."""
        sections: dict[int, dict] = {}
        current_h1 = ""
        current_h2 = ""
        h2_blocks: list[tuple[str, str, list[str]]] = []
        current_lines: list[str] = []

        for raw_line in md_text.splitlines():
            if raw_line.startswith("# ") and not raw_line.startswith("## "):
                if current_h2:
                    h2_blocks.append((current_h1, current_h2, current_lines))
                    current_h2 = ""
                    current_lines = []
                current_h1 = raw_line[2:].strip()
            elif raw_line.startswith("## "):
                if current_h2:
                    h2_blocks.append((current_h1, current_h2, current_lines))
                current_h2 = raw_line[3:].strip()
                current_lines = []
            elif current_h2:
                current_lines.append(raw_line)

        if current_h2:
            h2_blocks.append((current_h1, current_h2, current_lines))

        combined_prefixes = [
            (6, "crop recommendation"),
            (6, "crop yield"),
            (7, "real-time flight fare"),
            (8, "clearview"),
            (9, "polyglot ai"),
            (10, "cloudcast weather"),
        ]
        proj_names_by_id = {p["id"]: p["name"] for p in self.facts.get("projects", [])}

        for h1, h2, lines in h2_blocks:
            if "project technical architectures" not in h1.lower():
                continue
            header = f"{h1} > {h2}"
            h2_low = h2.lower()

            if "crop recommendation system, flight fare" in h2_low or "crop yield prediction, flight fare" in h2_low:
                cur_pid: int | None = None
                for line in lines:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if line.startswith("- "):
                        cur_pid = None
                        low = stripped.lower()
                        for pid, prefix in combined_prefixes:
                            if prefix in low:
                                cur_pid = pid
                                proj_label = proj_names_by_id.get(pid, h2)
                                sections[pid] = {
                                    "header": f"{h1} > {proj_label}",
                                    "summary_lines": [stripped],
                                    "stage_entries": [],
                                    "downstream_lines": [],
                                }
                                break
                    elif cur_pid is not None and stripped.startswith("- "):
                        m_stage = re.search(r"\*\*stage\s*0*(\d+)\s*[—–:\-]\s*([^*:]+)", stripped, flags=re.IGNORECASE)
                        if m_stage:
                            sections[cur_pid]["stage_entries"].append({
                                "num": int(m_stage.group(1)),
                                "label": m_stage.group(2).strip(),
                                "line": stripped,
                            })
                continue

            proj = self.validate_project_reference(project_title=re.split(r"\s+[—–-]\s+", h2)[0])
            if not proj:
                continue
            pid = proj["id"]
            entry: dict = {
                "header": header,
                "summary_lines": [],
                "stage_entries": [],
                "downstream_lines": [],
            }
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                m_num = re.match(r"^(\d+)\.\s+(.+)$", stripped)
                if m_num:
                    body = m_num.group(2).strip()
                    label = body.split(":", 1)[0].strip() if ":" in body else body
                    entry["stage_entries"].append({
                        "num": int(m_num.group(1)),
                        "label": label,
                        "line": stripped,
                    })
                    continue
                m_ats_stage = re.match(r"^-\s*\*\*Stage\s*0*(\d+)\s*[—–:\-]\s*([^*:]+)", stripped, flags=re.IGNORECASE)
                if m_ats_stage:
                    entry["stage_entries"].append({
                        "num": int(m_ats_stage.group(1)),
                        "label": m_ats_stage.group(2).strip(),
                        "line": stripped,
                    })
                    continue
                if stripped.lower().startswith("- **downstream stages"):
                    entry["downstream_lines"].append(stripped)
                    continue
                entry["summary_lines"].append(stripped)

            sections[pid] = entry

        return sections

    def _to_tfidf(self, feats: list[str]) -> dict[str, float]:
        counts = Counter(feats)
        total = len(feats) or 1
        return {
            feat: (count / total) * self.idf.get(feat, 1.0)
            for feat, count in counts.items()
        }

    def _cosine(self, v1: dict[str, float], v2: dict[str, float]) -> float:
        dot = sum(v1[k] * v2[k] for k in v1 if k in v2)
        n1 = math.sqrt(sum(val * val for val in v1.values()))
        n2 = math.sqrt(sum(val * val for val in v2.values()))
        return 0.0 if (n1 == 0 or n2 == 0) else dot / (n1 * n2)

    def match_project_ids(self, query: str) -> list[int]:
        """Word-boundary matching for explicit project names and numeric project IDs (1-10)."""
        clean_q = " ".join(normalize_tokens(query, expand_synonyms=False))
        matched: list[int] = []

        # 1. Explicit numeric requests: e.g. "show project 10", "project 6"
        for m in re.finditer(
            r"\b(?:project|proj|projct)\s*(?:no|number)?\s*(10|[1-9])\b",
            clean_q,
        ):
            pid = int(m.group(1))
            if pid not in matched:
                matched.append(pid)

        # 2. Explicit project entity triggers with word boundaries
        for pid, keywords in EXPLICIT_PROJECT_TRIGGERS.items():
            if pid in matched:
                continue
            if any(re.search(rf"\b{re.escape(kw)}\b", clean_q) for kw in keywords):
                matched.append(pid)

        return matched

    def validate_project_reference(
        self, project_id: str | None = None, project_title: str | None = None
    ) -> dict | None:
        """Validates an optional UI project reference against authoritative backend records."""
        projects = self.facts.get("projects", [])
        if project_id is not None:
            raw_id = str(project_id).strip().lower()
            numeric_match = re.fullmatch(r"(?:project[-_\s]*)?(10|[1-9])", raw_id)
            if numeric_match:
                pid = int(numeric_match.group(1))
                for p in projects:
                    if p["id"] == pid:
                        return p
            slug_id = re.sub(r"[^a-z0-9]+", " ", raw_id).strip()
            for p in projects:
                p_slug = re.sub(r"[^a-z0-9]+", " ", p["name"].lower()).strip()
                if slug_id and (slug_id == p_slug or slug_id in p_slug):
                    return p

        if project_title:
            clean_title = re.sub(r"[^a-z0-9]+", " ", project_title.lower()).strip()
            for p in projects:
                p_slug = re.sub(r"[^a-z0-9]+", " ", p["name"].lower()).strip()
                if clean_title and (clean_title == p_slug or clean_title in p_slug or p_slug in clean_title):
                    return p
            pids = self.match_project_ids(project_title)
            if len(pids) == 1:
                for p in projects:
                    if p["id"] == pids[0]:
                        return p

        return None

    def discover_projects_with_meta(self, query: str) -> tuple[list[dict], bool]:
        """Filters the canonical 10-project registry and reports whether an explicit non-fallback match occurred."""
        tokens = set(normalize_tokens(query, expand_synonyms=False))
        projects = self.facts["projects"]

        if tokens & {"live", "demo", "demos", "deployed", "open", "url", "urls", "hosted"}:
            res = [p for p in projects if p.get("live_url")]
            return res, bool(res)

        if tokens & {"strongest", "best", "top", "featured", "key", "flagship"}:
            res = [p for p in projects if p.get("featured")]
            return res, bool(res)

        if "api" in tokens or "apis" in tokens or "rest" in tokens:
            res = [
                p for p in projects
                if p.get("api_role") in {"provider", "consumer", "both"}
            ]
            return res, bool(res)

        if "ml" in tokens or "ai" in tokens or "nlp" in tokens or "dl" in tokens or "genai" in tokens:
            ml_matches = []
            for p in projects:
                blob = f"{p['category']} {p['summary']} {' '.join(p['tech_stack'])}".lower()
                if any(
                    term in blob
                    for term in (
                        "machine learning", "deep learning", "nlp", "generative ai",
                        "mlops", "scikit-learn", "tensorflow", "pytorch", "rag",
                        "vader", "extratreesregressor", "random forest", "sgdclassifier",
                    )
                ):
                    ml_matches.append(p)
            return (ml_matches, True) if ml_matches else (projects, False)

        matched = []
        ignore_terms = STOP_WORDS | {
            "project", "projects", "use", "using", "used", "uses", "build", "built",
            "make", "made", "which", "what", "show", "list", "have", "has", "any",
            "all", "some", "work", "working", "right", "now", "open",
        }
        search_terms = [t for t in tokens if t not in ignore_terms]
        for p in projects:
            blob = f"{p['name']} {p['category']} {p['summary']} {' '.join(p['tech_stack'])}".lower()
            blob_tokens = set(re.findall(r"[a-z0-9]+", blob))
            if any(term in blob_tokens or re.search(rf"\b{re.escape(term)}\b", blob) for term in search_terms):
                matched.append(p)

        if matched:
            return matched, True
        return projects, False

    def discover_projects(self, query: str) -> list[dict]:
        """Filters the canonical 10-project registry by technology, domain, or capability."""
        matched, _ = self.discover_projects_with_meta(query)
        return matched

    def _search_tfidf_candidates(self, query: str, limit: int = RRF_TOP_N) -> tuple[list[tuple[int, float]], float]:
        """Scores chunks using TF-IDF cosine similarity (not BM25) and returns top-N with score > 0."""
        q_vec = self._to_tfidf(extract_features(query))
        all_scored = [
            (idx, self._cosine(q_vec, d_vec), self.chunk_records[idx]["chunk_id"])
            for idx, d_vec in enumerate(self.doc_vectors)
        ]
        top_score = max((s for _, s, _ in all_scored), default=0.0)
        positive = [(idx, s, cid) for idx, s, cid in all_scored if s > 0.0]
        positive.sort(key=lambda item: (-item[1], item[2]))
        return [(idx, s) for idx, s, _ in positive[:limit]], top_score

    def _search_dense_candidates(
        self,
        query: str,
        limit: int = RRF_TOP_N,
        allow_cold_load: bool = True,
    ) -> tuple[list[tuple[int, float]], float | None]:
        """Scores chunks by NumPy cosine similarity against L2-normalized dense embeddings."""
        if not self.is_dense_available() or self._vectors is None:
            return [], None
        if not allow_cold_load and not self.is_encoder_warm():
            return [], None
        q_vec = self._encode_query(query)
        if q_vec is None:
            return [], None
        scores = self._vectors @ q_vec
        if scores.size == 0:
            return [], None
        top_score = float(np.max(scores))
        scored = [
            (idx, float(scores[idx]), self.chunk_records[idx]["chunk_id"])
            for idx in range(len(scores))
        ]
        scored.sort(key=lambda item: (-item[1], item[2]))
        return [(idx, s) for idx, s, _ in scored[:limit]], top_score

    def hybrid_search_with_meta(
        self,
        query: str,
        k: int = 4,
        allow_cold_load: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Runs TF-IDF + Dense retrieval, fuses via RRF (k=60), and returns structured hits + raw metrics."""
        sparse_hits, sparse_top_score = self._search_tfidf_candidates(query, limit=RRF_TOP_N)
        dense_hits, dense_top_score = self._search_dense_candidates(
            query,
            limit=RRF_TOP_N,
            allow_cold_load=allow_cold_load,
        )
        dense_available = dense_top_score is not None and self.is_dense_available()

        sparse_ranks: dict[int, tuple[int, float]] = {
            idx: (rank, score) for rank, (idx, score) in enumerate(sparse_hits, start=1)
        }
        dense_ranks: dict[int, tuple[int, float]] = {
            idx: (rank, score) for rank, (idx, score) in enumerate(dense_hits, start=1)
        }

        candidate_indices = set(sparse_ranks.keys()) | set(dense_ranks.keys())
        fused: list[dict[str, Any]] = []
        for idx in candidate_indices:
            rec = self.chunk_records[idx]
            sp_entry = sparse_ranks.get(idx)
            dn_entry = dense_ranks.get(idx)
            sp_rank, sp_score = sp_entry if sp_entry is not None else (None, None)
            dn_rank, dn_score = dn_entry if dn_entry is not None else (None, None)
            rrf_score = (1.0 / (RRF_K + sp_rank) if sp_rank is not None else 0.0) + (
                1.0 / (RRF_K + dn_rank) if dn_rank is not None else 0.0
            )
            fused.append(
                {
                    "chunk_id": rec["chunk_id"],
                    "domain": rec["domain"],
                    "topic": rec["topic"],
                    "text": rec["text"],
                    "sparse_score": sp_score,
                    "dense_score": dn_score,
                    "rrf_score": rrf_score,
                    "sparse_rank": sp_rank,
                    "dense_rank": dn_rank,
                }
            )

        fused.sort(
            key=lambda h: (
                -h["rrf_score"],
                -(h["dense_score"] if h["dense_score"] is not None else -1.0),
                -(h["sparse_score"] if h["sparse_score"] is not None else 0.0),
                h["chunk_id"],
            )
        )

        if ENABLE_RERANKER:
            top_hits = self.reranker.rerank(query, fused, top_k=k)
        else:
            top_hits = fused[:k]

        stats = {
            "sparse_top_score": round(float(sparse_top_score), 6),
            "dense_top_score": round(float(dense_top_score), 6) if dense_top_score is not None else None,
            "rrf_top_score": round(float(top_hits[0]["rrf_score"]), 6) if top_hits else 0.0,
            "dense_available": dense_available,
            "retrieved_chunk_ids": [h["chunk_id"] for h in top_hits],
        }
        return top_hits, stats

    def search_hybrid(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        """Structured hybrid search returning per-hit TF-IDF, dense, and RRF scores/ranks."""
        hits, _ = self.hybrid_search_with_meta(query, k=k)
        return hits

    def should_abstain_unstructured(
        self,
        *,
        has_structured_match: bool,
        sparse_top_score: float,
        dense_available: bool,
        dense_top_score: float | None,
    ) -> bool:
        """Interim abstention gate: abstains only when structured, TF-IDF, and dense signals are all below threshold."""
        if has_structured_match:
            return False
        if sparse_top_score >= self.MIN_SIMILARITY:
            return False
        if dense_available and dense_top_score is not None and dense_top_score >= DENSE_ABSTAIN_THRESHOLD:
            return False
        return True

    def search_markdown(
        self,
        query: str,
        k: int = 4,
        stage_filter: tuple[str, str, int | None] | None = None,
    ) -> tuple[list[str], float]:
        if stage_filter:
            proj_name, stage_title, stage_index = stage_filter
            targeted = self._search_stage_targeted(proj_name, stage_title, stage_index)
            if targeted is not None:
                return targeted, 1.0

        q_vec = self._to_tfidf(extract_features(query))
        scored = [
            (self._cosine(q_vec, d_vec), doc)
            for d_vec, doc in zip(self.doc_vectors, self.docs)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        top_score = scored[0][0] if scored else 0.0

        selected = []
        seen = set()
        for score, doc in scored:
            if score < self.MIN_SIMILARITY:
                continue
            header = " > ".join(doc.metadata.values())
            block = f"[{header}]\n{doc.page_content}"
            if block not in seen:
                seen.add(block)
                selected.append(block)
            if len(selected) >= k:
                break

        return selected, top_score

    def _resolve_stage_number(
        self,
        pid: int,
        stage_title: str,
        stage_index: int | None = None,
    ) -> int | None:
        """Resolves 1-based stage number from explicit stage label, title aliases, or 0-based stage_index."""
        clean_title = (stage_title or "").strip()
        m_explicit = re.search(r"\bstage\s*0*(\d+)\b", clean_title.lower())
        if m_explicit:
            return int(m_explicit.group(1))

        m_bracket = re.match(r"^\[\s*0*(\d+)\s*\]", clean_title)
        if m_bracket:
            return int(m_bracket.group(1))

        norm_title = self._normalize_stage_label(clean_title)
        alias_map = self._STAGE_TITLE_ALIASES.get(pid, {})
        if norm_title in alias_map:
            return alias_map[norm_title]

        if stage_index is not None and stage_index >= 0:
            # Frontend ChatContext.stage_index is 0-based (0 -> Stage 01)
            return stage_index + 1

        return None

    def _search_stage_targeted(
        self,
        project_name: str,
        stage_title: str,
        stage_index: int | None = None,
    ) -> list[str] | None:
        """Extracts stage-specific Markdown evidence for a validated project without cross-stage/project leakage."""
        proj = self.validate_project_reference(project_title=project_name)
        if not proj:
            return None

        pid = proj["id"]
        section = self.project_stage_sections.get(pid)
        if not section:
            return None

        target_num = self._resolve_stage_number(pid, stage_title, stage_index)
        clean_title = (stage_title or "").strip()
        stage_desc = (
            f"Stage {target_num:02d} ({clean_title})"
            if (target_num is not None and clean_title and f"{target_num}" not in clean_title)
            else (clean_title or (f"Stage {target_num:02d}" if target_num is not None else "this stage"))
        )

        # ATS Resume Expert Pro: keep Stage 01 strictly isolated from downstream Gemini caching
        if pid == 4:
            if target_num == 1:
                for st in section["stage_entries"]:
                    if st["num"] == 1:
                        return [f"[{section['header']}]\n{st['line']}"]
            high_level = [*section["summary_lines"], *section["downstream_lines"]]
            hl_block = "\n".join(high_level) if high_level else "No high-level downstream notes available."
            return [
                f"[{project_name} — {stage_desc}]\n"
                f"Stage Documentation Status: Dedicated stage-by-stage specification for {stage_desc} is not individually documented in technical records.\n"
                f"Supported High-Level Project Context (downstream overview only — not isolated to {stage_desc}):\n"
                f"{hl_block}"
            ]

        # Exact stage match within projects that document per-stage entries (P1, P2, P8 Stage 06)
        if section["stage_entries"]:
            matched_entry = None
            if target_num is not None:
                matched_entry = next((st for st in section["stage_entries"] if st["num"] == target_num), None)
            if matched_entry is None and clean_title:
                title_tokens = [
                    t for t in re.findall(r"[a-z0-9]+", clean_title.lower())
                    if t not in {"stage", "step", "01", "02", "03", "04", "05", "06", "1", "2", "3", "4", "5", "6"}
                    and len(t) >= 3
                ]
                best_overlap = 0
                for st in section["stage_entries"]:
                    st_low = st["label"].lower()
                    overlap = sum(1 for t in title_tokens if t in st_low)
                    if title_tokens and overlap >= max(1, (len(title_tokens) + 1) // 2) and overlap > best_overlap:
                        best_overlap = overlap
                        matched_entry = st
            if matched_entry is not None:
                return [f"[{section['header']}]\n{matched_entry['line']}"]

        # Undocumented stage: refuse blind full-section dump as stage-specific evidence;
        # provide supported high-level project context with explicit missing-details acknowledgment.
        high_level_lines = [
            line for line in section["summary_lines"]
            if not line.lower().startswith("key engineering lesson:")
            and not line.lower().startswith("key challenges solved:")
        ]
        hl_text = "\n".join(high_level_lines) if high_level_lines else ""
        if hl_text:
            return [
                f"[{project_name} — {stage_desc}]\n"
                f"Stage Documentation Status: Dedicated stage-level documentation for {stage_desc} is not available in backend technical records "
                f"(stage-specific inputs, outputs, and implementation details are undocumented).\n"
                f"Supported High-Level Project Context (project-level overview only — not stage-specific):\n"
                f"{hl_text}"
            ]
        return [
            f"[{project_name} — {stage_desc}]\n"
            f"Stage Documentation Status: Dedicated stage-level documentation for {stage_desc} is not available in backend technical records."
        ]

    def _public_contact(self, query: str) -> dict:
        """Excludes phone number from LLM context unless explicitly requested."""
        contact = dict(self.facts["contact"])
        raw_words = set(normalize_tokens(query, expand_synonyms=False))
        if not (raw_words & {"phone", "number", "num", "call", "mobile"}):
            contact.pop("phone", None)
        return contact

    def _lookup_single_intent(
        self,
        intent: str,
        query: str,
        forced_project_ids: list[int] | None = None,
        cert_ids: list[int] | None = None,
    ) -> tuple[str, list[int]]:
        if intent == "ALL_PROJECTS":
            lines = [f"Canonical Engineering Project Registry ({len(self.facts['projects'])} Projects):"]
            for p in self.facts["projects"]:
                live = f" | Live Demo: {p['live_url']}" if p["live_url"] else " | Live Demo: None"
                lines.append(
                    f"{p['id']}. {p['name']} ({p['category']}) — {p['summary']} "
                    f"Stack: {', '.join(p['tech_stack'])}. GitHub: {p['github_url']}{live}"
                )
            lines.append(
                "\nNote: Training programs (iHub-Data, TCS iON Job Achiever) and Forage virtual job simulations "
                "are NOT engineering projects."
            )
            return "\n".join(lines), [p["id"] for p in self.facts["projects"]]

        if intent == "PROJECT_DISCOVERY":
            matched = self.discover_projects(query)
            pids = [p["id"] for p in matched]
            return json.dumps({
                "matching_projects": matched,
                "canonical_project_count": len(self.facts["projects"]),
                "all_canonical_project_names": [
                    {"id": p["id"], "name": p["name"], "category": p["category"], "tech_stack": p["tech_stack"]}
                    for p in self.facts["projects"]
                ],
                "strict_note": (
                    "Only select from the 10 canonical engineering projects. Never list training programs "
                    "(iHub-Data, TCS iON Job Achiever) or Forage virtual simulations as projects."
                ),
            }, indent=2), pids

        if intent == "CERTIFICATIONS":
            certs = self.facts["certifications"]
            if cert_ids:
                certs = [c for c in certs if c["id"] in cert_ids]
            lines = [f"Documented Credentials & Scores ({len(certs)} shown):"]
            for c in certs:
                lines.append(f"{c['id']}. {c['name']} — {c['issuer']} ({c['date']}): {c['details']}")
            lines.append("\nStrict Boundaries:\n- " + "\n- ".join(self.facts["strict_boundaries"]))
            return "\n".join(lines), []

        if intent == "PROJECT_DETAIL":
            pids = forced_project_ids or self.match_project_ids(query)
            matched = [p for p in self.facts["projects"] if p["id"] in pids]
            if matched:
                return json.dumps({
                    "matched_projects": matched,
                    "strict_boundaries": self.facts["strict_boundaries"],
                }, indent=2), pids

        if intent == "RESUME":
            return json.dumps({
                "resume_url": self.facts["contact"]["resume_url"],
                "contact": self._public_contact(query),
                "profile": {
                    "full_name": self.facts["profile"]["full_name"],
                    "headline": self.facts["profile"]["headline"],
                    "location": self.facts["profile"]["location"],
                    "summary": self.facts["profile"]["summary"],
                },
                "career_status": self.facts["career_status"],
            }, indent=2), []

        if intent == "CONTACT":
            return json.dumps({
                "contact": self._public_contact(query),
                "career_status": self.facts["career_status"],
            }, indent=2), []

        if intent == "EDUCATION":
            return json.dumps({
                "education": self.facts["education"],
                "leadership": self.facts["leadership"],
            }, indent=2), []

        if intent == "CAREER_AND_EXPERIENCE":
            return json.dumps({
                "last_verified_at": self.facts["metadata"]["last_verified_at"],
                "career_status": self.facts["career_status"],
                "experience_and_training": self.facts["experience_and_training"],
                "strict_boundaries": self.facts["strict_boundaries"],
            }, indent=2), []

        if intent == "SKILLS":
            return json.dumps({
                "skills": self.facts["skills"],
                "projects_summary": [
                    {"name": p["name"], "tech_stack": p["tech_stack"]}
                    for p in self.facts["projects"]
                ],
                "strict_boundaries": self.facts["strict_boundaries"],
            }, indent=2), []

        if intent == "LEADERSHIP":
            return json.dumps({
                "leadership": self.facts["leadership"],
                "education": self.facts["education"],
            }, indent=2), []

        if intent == "GENERAL_PROFILE":
            return json.dumps({
                "profile": self.facts["profile"],
                "contact": self._public_contact(query),
                "career_status": self.facts["career_status"],
                "education": self.facts["education"],
                "leadership": self.facts["leadership"],
                "strict_boundaries": self.facts["strict_boundaries"],
            }, indent=2), []

        return "", []

    def lookup_structured(
        self,
        intent: str,
        query: str,
        forced_project_ids: list[int] | None = None,
        secondary_intents: list[str] | None = None,
        cert_ids: list[int] | None = None,
    ) -> tuple[str, list[int]]:
        """Returns exact JSON/registry records across primary and secondary intents."""
        ordered_intents = [intent]
        if secondary_intents:
            for sec in secondary_intents:
                if sec not in ordered_intents:
                    ordered_intents.append(sec)

        blocks: list[str] = []
        all_pids: list[int] = []
        for idx, cur_intent in enumerate(ordered_intents):
            block, pids = self._lookup_single_intent(
                cur_intent,
                query,
                forced_project_ids=forced_project_ids if idx == 0 else None,
                cert_ids=cert_ids if cur_intent == "CERTIFICATIONS" else None,
            )
            if block:
                blocks.append(f"[{cur_intent}]\n{block}" if len(ordered_intents) > 1 else block)
            for pid in pids:
                if pid not in all_pids:
                    all_pids.append(pid)

        return "\n\n".join(blocks), all_pids

    _INTENT_SECTIONS = {
        "ALL_PROJECTS": ("projects", "facts:projects"),
        "PROJECT_DISCOVERY": ("projects", "facts:projects"),
        "PROJECT_DETAIL": ("projects", "facts:projects"),
        "CERTIFICATIONS": ("certifications", "facts:certifications"),
        "RESUME": ("contact", "facts:contact/resume"),
        "CONTACT": ("contact", "facts:contact"),
        "EDUCATION": ("education", "facts:education"),
        "CAREER_AND_EXPERIENCE": ("career_status", "facts:career_status"),
        "SKILLS": ("skills", "facts:skills"),
        "LEADERSHIP": ("leadership", "facts:leadership"),
        "GENERAL_PROFILE": ("profile", "facts:profile"),
    }

    def _classify_structured_match_kind(
        self,
        ordered_intents: list[str],
        query: str,
        matched_pids: list[int],
        *,
        is_deterministic: bool = False,
    ) -> tuple[str, list[str]]:
        """Classifies structured matches as exact_registry vs entity_mention without mutating gate behavior."""
        if is_deterministic:
            return "exact_registry", ["deterministic_registry"]

        q_low = (query or "").lower()
        raw_words = set(normalize_tokens(query, expand_synonyms=False))
        norm_words = set(normalize_tokens(query, expand_synonyms=True))
        all_words = raw_words | norm_words

        # Unavailable/operational/admin attributes are entity mentions rather than resolved fields
        unlisted_cues = (
            bool(all_words & {
                "ctc", "package", "salary", "stipend", "compensation", "billing", "invoice",
                "semester", "semesters", "elective", "electives", "transcript", "transcripts",
                "syllabus", "backlog", "backlogs", "board", "manager", "salary",
            })
            or bool(re.search(r"\b(?:course\s*codes?|joining\s*date|join\s*date|offer\s*letter|offer\s*date|notice\s*period|aws\s*bill(?:ing)?|monthly\s*(?:cost|spend|bill))\b", q_low))
        )
        if unlisted_cues:
            return "entity_mention", []

        direct_only_intents = {"ALL_PROJECTS", "CONTACT", "RESUME", "LEADERSHIP"}
        if set(ordered_intents).issubset(direct_only_intents):
            return "exact_registry", [s.lower() for s in ordered_intents]

        matched_fields: list[str] = []
        needs_rag_or_llm = False

        for cur in ordered_intents:
            if cur in direct_only_intents:
                matched_fields.append(cur.lower())
            elif cur == "EDUCATION":
                doc_cues = {"cgpa", "gpa", "grade", "grades", "percentage", "marks", "10th", "12th", "intermediate", "secondary", "college", "university", "jntuh", "school", "degree", "btech", "batch", "duration"}
                if all_words & doc_cues:
                    matched_fields.extend(["degree", "institution", "grade"])
                else:
                    needs_rag_or_llm = True
            elif cur == "CERTIFICATIONS":
                cred_id_cues = bool(re.search(r"\b(?:credential|certificate|enrolment|enrollment|registration)\s*(?:id|no|number|code)\b", q_low))
                doc_cues = {"date", "when", "issued", "expires", "validity", "score", "scores", "overall", "numerical", "verbal", "reasoning", "percentage", "issuer", "signed", "verified", "qr", "completion", "simulation", "simulations", "aptis", "british", "council", "aws", "deloitte", "tata", "ihub", "nqt", "list", "all", "which"}
                if not cred_id_cues and (all_words & doc_cues):
                    matched_fields.extend(["name", "issuer", "date", "details"])
                else:
                    needs_rag_or_llm = True
            elif cur == "CAREER_AND_EXPERIENCE":
                deep_research_cues = {
                    "rvad", "whisperx", "frame", "frames", "max_gap", "gap", "subtitle", "subtitles",
                    "srt", "pause", "pauses", "cadence", "acoustic", "baseline", "precision",
                    "recall", "f1", "negatives", "reduction", "lead", "differ", "contrast",
                }
                if (raw_words & deep_research_cues) or bool(re.search(r"\b(?:why|how)\b", q_low)):
                    needs_rag_or_llm = True
                elif all_words & {"offer", "status", "available", "availability", "tcs", "digital", "supervisor", "duration", "months", "paper", "papers", "publication", "publications", "publish", "published", "forage", "simulation", "simulations", "internship", "intern"}:
                    matched_fields.extend(["career_status", "experience_and_training"])
                else:
                    needs_rag_or_llm = True
            elif cur in {"PROJECT_DETAIL", "PROJECT_DISCOVERY"}:
                deep_proj_cues = {
                    "why", "how", "chunk", "chunks", "chunking", "size", "sizes", "hashing", "hash",
                    "encoding", "encode", "leakage", "leak", "smoteenn", "fallback", "cost_links",
                    "materialdepot", "furniture", "prices", "endpoint", "endpoints", "predict",
                    "inputs", "input", "validate", "validation", "promote", "promotion",
                    "stage", "stages", "architecture", "tradeoff", "system", "prompt", "caching",
                    "cache", "tfidf", "vectorizer", "classifier", "regressor", "auth", "authentication",
                }
                if raw_words & deep_proj_cues:
                    needs_rag_or_llm = True
                elif cur == "PROJECT_DISCOVERY":
                    discovered, explicitly_matched = self.discover_projects_with_meta(query)
                    if explicitly_matched and discovered:
                        matched_fields.extend(["projects.name", "projects.category", "projects.tech_stack"])
                    else:
                        needs_rag_or_llm = True
                elif matched_pids and (all_words & {"metric", "metrics", "accuracy", "macro", "squared", "mae", "rmse", "stack", "tech", "github", "live", "demo", "url", "summary", "overview", "category", "compare", "vs", "versus", "role", "duration"}):
                    matched_fields.extend(["summary", "tech_stack", "reported_metrics"])
                else:
                    needs_rag_or_llm = True
            elif cur == "SKILLS":
                if all_words & {"skill", "skills", "stack", "daily", "fluency", "core", "working", "foundational", "introductory", "basic"}:
                    matched_fields.extend(["core_daily_strengths", "working_knowledge", "foundational_or_basic"])
                else:
                    needs_rag_or_llm = True
            elif cur == "GENERAL_PROFILE":
                if all_words & {"location", "based", "city", "timezone", "target", "role", "roles", "headline", "summary", "who", "about", "background", "profile", "overview"}:
                    matched_fields.extend(["location", "target_roles", "summary"])
                else:
                    needs_rag_or_llm = True
            else:
                needs_rag_or_llm = True

        dedup_fields = list(dict.fromkeys(matched_fields))
        if needs_rag_or_llm or not dedup_fields:
            return "entity_mention", dedup_fields
        return "exact_registry", dedup_fields

    def lookup_structured_detailed(
        self,
        intent: str,
        query: str,
        forced_project_ids: list[int] | None = None,
        secondary_intents: list[str] | None = None,
        cert_ids: list[int] | None = None,
        is_deterministic: bool = False,
    ) -> dict[str, Any]:
        """Detailed structured lookup returning match kind, entity/section metadata, and fact refs."""
        text, all_pids = self.lookup_structured(
            intent,
            query,
            forced_project_ids=forced_project_ids,
            secondary_intents=secondary_intents,
            cert_ids=cert_ids,
        )
        if not text:
            return {
                "text": "",
                "project_ids": [],
                "matched": False,
                "kind": "none",
                "entities": [],
                "sections": [],
                "fact_refs": [],
                "matched_fields": [],
            }

        ordered_intents = [intent]
        if secondary_intents:
            for sec in secondary_intents:
                if sec not in ordered_intents:
                    ordered_intents.append(sec)

        projects_by_id = {p["id"]: p for p in self.facts.get("projects", [])}
        entities = [projects_by_id[pid]["name"] for pid in all_pids if pid in projects_by_id]
        sections: list[str] = []
        fact_refs: list[str] = []

        for cur in ordered_intents:
            sec, fref = self._INTENT_SECTIONS.get(cur, (None, None))
            if sec and sec not in sections:
                sections.append(sec)
            if cur == "PROJECT_DETAIL" and all_pids:
                for pid in all_pids:
                    ref = f"facts:projects/{pid}"
                    if ref not in fact_refs:
                        fact_refs.append(ref)
            elif fref and fref not in fact_refs:
                fact_refs.append(fref)

        q_low = (query or "").lower()
        for ent_kw, ent_label in (
            ("iiit", "IIIT Hyderabad Speech Lab (LTRC)"),
            ("ihub", "iHub-Data, IIIT Hyderabad"),
            ("tcs digital", "Tata Consultancy Services (TCS Digital)"),
            ("tcs ion", "TCS iON"),
            ("deloitte", "Deloitte (Forage)"),
            ("tata", "Tata Group (Forage)"),
            ("aws", "Amazon Web Services (AWS)"),
            ("jntuh", "JNTUH University College of Engineering, Manthani"),
        ):
            if ent_kw in q_low and ent_label not in entities:
                entities.append(ent_label)

        kind, matched_fields = self._classify_structured_match_kind(
            ordered_intents,
            query,
            all_pids,
            is_deterministic=is_deterministic,
        )
        return {
            "text": text,
            "project_ids": all_pids,
            "matched": True,
            "kind": kind,
            "entities": entities,
            "sections": sections,
            "fact_refs": fact_refs,
            "matched_fields": matched_fields,
        }
