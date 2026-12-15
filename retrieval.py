import json
import math
import re
from collections import Counter
from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
FACTS_PATH = BASE_DIR / "knowledge" / "structured_facts.json"
DETAIL_MD_PATH = BASE_DIR / "knowledge" / "detailed_knowledge.md"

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
    "tell", "give", "show", "please", "pls", "explain", "describe"
}

SYNONYM_MAP = {
    "clg": "college",
    "univ": "university",
    "exp": "experience",
    "projct": "project",
    "proj": "project",
    "projs": "projects",
    "110": "10",
    "hyd": "hyderabad",
    "iiith": "iiit hyderabad",
    "cert": "certification",
    "certs": "certifications",
    "pkg": "compensation ctc",
    "package": "compensation ctc",
    "salary": "compensation ctc",
    "no": "number phone",
    "num": "number phone",
    "mlops": "mlops pipeline aws docker",
    "deployment": "deployment aws docker ec2 ecr",
    "deployed": "live demo",
    "demos": "demo live",
    "prod": "production deployment",
    "rag": "enterprise ready rag agent",
    "kab": "when joining date",
    "relocation": "relocate location"
}


PROJECT_ALIASES = {
    1: ["enterprise", "rag", "arxiv", "faiss", "chromadb"],
    2: ["insurance", "mlops", "ecr", "ec2", "s3"],
    3: ["feedback", "sentiment", "vader", "pyjwt"],
    4: ["ats", "resume", "gemini"],
    5: ["interior", "designer", "stable diffusion"],
    6: ["crop", "yield", "agriculture", "minor"],
    7: ["flight", "fare", "price", "airline"],
    8: ["clearview", "air quality", "aqi", "pollution"],
    9: ["polyglot", "language detection", "translation"],
    10: ["cloudcast", "weather", "openweather"]
}


def normalize_text(text: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    expanded = [SYNONYM_MAP.get(t, t) for t in tokens]
    return " ".join(expanded)


def extract_features(text: str) -> list[str]:
    norm = normalize_text(text)
    raw_words = re.findall(r"[a-z0-9]+", norm)
    words = [w for w in raw_words if w not in STOP_WORDS and len(w) > 1]

    char_ngrams = []
    for w in words:
        if len(w) >= 4:
            for i in range(len(w) - 2):
                char_ngrams.append(f"c_{w[i:i+3]}")

    return words + words + char_ngrams


class PortfolioKnowledgeEngine:
    """Combines deterministic JSON registry lookups with thresholded hybrid Markdown retrieval."""

    MIN_SIMILARITY = 0.12

    def __init__(self):
        if not FACTS_PATH.exists() or not DETAIL_MD_PATH.exists():
            raise FileNotFoundError("Knowledge files missing inside knowledge/ directory.")

        with open(FACTS_PATH, "r", encoding="utf-8") as f:
            self.facts = json.load(f)

        with open(DETAIL_MD_PATH, "r", encoding="utf-8") as f:
            md_text = f.read()

        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "Domain"), ("##", "Topic")]
        )
        header_docs = md_splitter.split_text(md_text)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=150)
        self.docs = splitter.split_documents(header_docs)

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
        norm_q = normalize_text(query)
        matched = []
        for pid, keywords in PROJECT_ALIASES.items():
            if any(kw in norm_q for kw in keywords):
                matched.append(pid)
        return matched

    def search_markdown(self, query: str, k: int = 4) -> tuple[list[str], float]:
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

    def lookup_structured(
        self, intent: str, query: str, forced_project_ids: list[int] | None = None
    ) -> tuple[str, list[int]]:
        """Returns exact JSON records plus matched project IDs for session tracking."""
        if intent == "ALL_PROJECTS":
            lines = [f"Complete Registry of All {len(self.facts['projects'])} Projects:"]
            for p in self.facts["projects"]:
                live = f" | Live Demo: {p['live_url']}" if p["live_url"] else " | Live Demo: None"
                lines.append(
                    f"{p['id']}. {p['name']} ({p['category']}) — {p['summary']} "
                    f"Stack: {', '.join(p['tech_stack'])}. GitHub: {p['github_url']}{live}"
                )
            return "\n".join(lines), []

        if intent == "CERTIFICATIONS":
            lines = [f"Complete Registry of All {len(self.facts['certifications'])} Credentials & Scores:"]
            for c in self.facts["certifications"]:
                cid = f" [ID: {c['credential_id']}]" if c["credential_id"] else ""
                lines.append(f"{c['id']}. {c['name']} — {c['issuer']} ({c['date']}): {c['details']}{cid}")
            lines.append("\nStrict Boundaries:\n- " + "\n- ".join(self.facts["strict_boundaries"]))
            return "\n".join(lines), []

        if intent == "PROJECT_DETAIL":
            pids = forced_project_ids or self.match_project_ids(query)
            matched = [p for p in self.facts["projects"] if p["id"] in pids]
            if matched:
                return json.dumps({
                    "matched_projects": matched,
                    "strict_boundaries": self.facts["strict_boundaries"]
                }, indent=2), pids

        if intent == "CONTACT":
            return json.dumps({
                "contact": self.facts["contact"],
                "career_status": self.facts["career_status"]
            }, indent=2), []

        if intent == "EDUCATION":
            return json.dumps({
                "education": self.facts["education"],
                "leadership": self.facts["leadership"]
            }, indent=2), []

        if intent == "CAREER_AND_EXPERIENCE":
            return json.dumps({
                "last_verified_at": self.facts["metadata"]["last_verified_at"],
                "career_status": self.facts["career_status"],
                "experience_and_training": self.facts["experience_and_training"],
                "strict_boundaries": self.facts["strict_boundaries"]
            }, indent=2), []

        if intent == "SKILLS":
            return json.dumps({
                "skills": self.facts["skills"],
                "projects_summary": [
                    {"name": p["name"], "tech_stack": p["tech_stack"]}
                    for p in self.facts["projects"]
                ],
                "strict_boundaries": self.facts["strict_boundaries"]
            }, indent=2), []

        if intent == "LEADERSHIP":
            return json.dumps({
                "leadership": self.facts["leadership"],
                "education": self.facts["education"]
            }, indent=2), []

        if intent == "GENERAL_PROFILE":
            return json.dumps({
                "profile": self.facts["profile"],
                "contact": self.facts["contact"],
                "career_status": self.facts["career_status"],
                "education": self.facts["education"],
                "leadership": self.facts["leadership"],
                "strict_boundaries": self.facts["strict_boundaries"]
            }, indent=2), []

        return "", []
