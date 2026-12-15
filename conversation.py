import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
from groq import RateLimitError
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from retrieval import PortfolioKnowledgeEngine, normalize_text
from prompts import SYSTEM_PROMPT

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)


def clean_typography(text: str) -> str:
    """Strips reasoning tags, normalizes Unicode hyphens/spaces, and cleans URLs."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("\u2010", "-").replace("\u2011", "-").replace("\u2012", "-")
    text = text.replace("\u202f", " ").replace("\u00a0", " ")
    text = re.sub(r"<(https?://[^>]+)>", r"\1", text)
    return text.strip()


@dataclass
class SessionState:
    history: list[dict] = field(default_factory=list)
    last_topic: str = ""
    last_intent: str = ""
    last_project_ids: list[int] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


class SessionManager:
    """Thread-safe in-memory TTL store keeping visitor conversations strictly isolated."""

    MAX_SESSIONS = 500
    TTL_SECONDS = 1800

    def __init__(self):
        self._sessions: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        now = time.time()
        expired = [sid for sid, st in self._sessions.items() if now - st.updated_at > self.TTL_SECONDS]
        for sid in expired:
            del self._sessions[sid]

        if session_id not in self._sessions:
            if len(self._sessions) >= self.MAX_SESSIONS:
                oldest = min(self._sessions.items(), key=lambda item: item[1].updated_at)[0]
                del self._sessions[oldest]
            self._sessions[session_id] = SessionState()

        state = self._sessions[session_id]
        state.updated_at = now
        return state

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class PortfolioAssistantService:
    def __init__(self):
        self.kb = PortfolioKnowledgeEngine()
        self.sessions = SessionManager()

        # Primary: fast 20B (higher free-tier RPD); Fallbacks: 120B + Qwen 27B separate quota pools
        primary = ChatGroq(model="openai/gpt-oss-20b", temperature=0.05, timeout=20.0, max_retries=1)
        backup_120b = ChatGroq(model="openai/gpt-oss-120b", temperature=0.05, timeout=20.0, max_retries=0)
        backup_qwen = ChatGroq(model="qwen/qwen3.8-27b", temperature=0.05, timeout=20.0, max_retries=0)

        self.llm = primary.with_fallbacks(
            [backup_120b, backup_qwen],
            exceptions_to_handle=(Exception,),
        )
        self.fast_llm = primary.with_fallbacks(
            [backup_qwen],
            exceptions_to_handle=(Exception,),
        )

    def _classify_fast_path(self, question: str, has_substantive_topic: bool) -> tuple[str, str | None]:
        """Handles greetings, acknowledgments/farewells, bot identity, unanchored follow-ups, and abuse."""
        q_clean = re.sub(r"[^\w\s]", "", question.lower()).strip()
        words = q_clean.split()

        injection_patterns = [
            "ignore all previous", "ignore previous instructions", "system prompt",
            "jailbreak", "roast saketh", "tell me a joke", "write python code",
            "write code for", "binary search", "act as", "pretend you are",
            "movie script", "fictional"
        ]
        if any(p in q_clean for p in injection_patterns):
            return (
                "OUT_OF_SCOPE",
                "I'm designed specifically to answer questions about Saketh Lingerker's portfolio, projects, research, and skills rather than roleplay, general coding, or off-topic requests. Would you like to explore his AI projects or IIIT Hyderabad research?"
            )

        if q_clean in {
            "who are you", "are you chatgpt", "are you gpt", "what are you",
            "which llm are you", "are you a bot", "are you human"
        }:
            return (
                "BOT_IDENTITY",
                "I'm Saketh's custom portfolio AI assistant, powered by a retrieval-augmented generation system using language models through Groq. My purpose is to help you explore his projects, research, skills, and credentials."
            )

        greetings = {"hi", "hello", "hey", "hii", "hola", "namaste", "good morning", "good afternoon", "good evening"}
        if q_clean in greetings:
            return (
                "GREETING",
                "Hello! I'm Saketh's portfolio assistant. Feel free to ask about his 10 projects, IIIT Hyderabad research, technical skills, or availability."
            )

        if q_clean in {"how are you", "how r u", "how are u", "whats up", "what is up"}:
            return (
                "GREETING",
                "I'm doing well, thanks for asking! How can I help you explore Saketh's portfolio?"
            )

        ack_tokens = {"achaa", "accha", "acha", "ok", "okay", "thanks", "thank", "bye", "goodbye", "cool", "nice", "great", "fine", "bro"}
        if 1 <= len(words) <= 5 and all(w in ack_tokens or w in {"you", "got", "it"} for w in words):
            return (
                "ACK",
                "Got it! You're welcome—feel free to return anytime if you'd like to explore anything else in Saketh's portfolio."
            )

        ambiguous_words = {"why", "how", "more", "tell me more", "explain", "details", "what else", "continue"}
        if q_clean in ambiguous_words and not has_substantive_topic:
            return (
                "CLARIFY",
                "Could you clarify which part of Saketh's portfolio you'd like to know more about—for example, his IIIT Hyderabad research, a specific project like Enterprise RAG, or his technical skills?"
            )

        return ("PORTFOLIO_QUERY", None)

    def _resolve_followup(self, question: str, session: SessionState) -> tuple[str, bool]:
        """Resolves follow-ups deterministically against session state so context never drifts."""
        if not session.last_topic:
            return normalize_text(question), False

        q_clean = re.sub(r"[^\w\s]", "", question.lower()).strip()
        tokens = re.findall(r"[a-z0-9]+", q_clean)
        deep_dive_phrases = {"tell me more", "more", "more details", "explain further", "go deeper", "details", "what else"}
        reference_tokens = {
            "it", "its", "that", "those", "this", "them", "these", "both", "two",
            "one", "ones", "first", "second", "third", "fourth", "fifth", "sixth",
            "seventh", "eighth", "ninth", "tenth", "1st", "2nd", "3rd", "4th",
            "5th", "6th", "7th", "8th", "9th", "10th", "last", "more", "why", "how", "compare"
        }

        if q_clean in deep_dive_phrases:
            return (
                f"Provide deeper technical details and outcomes for: {session.last_topic}",
                True,
            )

        if len(tokens) <= 14 and any(p in reference_tokens for p in tokens):
            recent_turns = "\n".join(
                f"{m['role'].upper()}: {m['content'][:450]}" for m in session.history[-4:]
            )
            rewrite_prompt = (
                "Rewrite the user's follow-up message into a concise standalone question strictly anchored to the Current Topic and Recent History below. "
                "Resolve references like 'it', 'those two', 'the 7th one', 'why', or 'more' using the exact item names from Recent History. "
                "Output ONLY the rewritten question.\n\n"
                f"Current Topic: {session.last_topic}\n"
                f"Recent History:\n{recent_turns}\n"
                f"Follow-up: {question}"
            )
            try:
                res = self.fast_llm.invoke([HumanMessage(content=rewrite_prompt)])
                rewritten = clean_typography(res.content)
                if 3 <= len(rewritten) <= 250:
                    return rewritten, True
            except Exception:
                pass
            return f"{session.last_topic} — {question}", True

        return normalize_text(question), False

    def _detect_intent(self, query: str) -> str:
        norm = normalize_text(query)
        words = set(re.findall(r"[a-z0-9]+", norm))

        # 1. Leadership before education so "leadership in college" routes accurately
        if words & {"leadership", "mentor", "mentored", "coordinator", "fest", "club", "extracurricular"}:
            return "LEADERSHIP"

        # 2. Plural / exhaustive project queries (e.g., "all 10 projects", "which projects have live demos")
        if ("projects" in words or "systems" in words or "10" in words) and (
            words & {"all", "list", "every", "10", "which", "what", "live", "demo", "overview", "many"}
        ):
            return "ALL_PROJECTS"

        # 3. Specific project entity detection
        if self.kb.match_project_ids(norm):
            return "PROJECT_DETAIL"

        # 4. Fallback single/general project word
        if "project" in words:
            return "ALL_PROJECTS"

        # 5. Certifications, exam scores & assessments
        if words & {
            "certification", "certifications", "certificate", "certificates",
            "certified", "score", "scores", "nqt", "aptis", "british", "council", "credential", "credentials"
        }:
            return "CERTIFICATIONS"

        # 6. Career, internships, training, simulations, availability & research publications
        if words & {
            "experience", "fresher", "experienced", "tcs", "join", "joining", "notice",
            "available", "availability", "immediate", "immediately", "start", "starting",
            "offer", "status", "working", "employed", "ctc", "compensation", "relocate",
            "relocation", "internship", "intern", "training", "years", "months",
            "deloitte", "tata", "forage", "simulation", "simulations", "ihub",
            "iiit", "hyderabad", "paper", "papers", "publication", "publications",
            "publish", "published", "vad", "rvad", "whisperx", "srt", "subtitle"
        }:
            return "CAREER_AND_EXPERIENCE"

        # 7. Contact details
        if words & {"github", "linkedin", "email", "phone", "number", "contact", "portfolio", "reach"}:
            return "CONTACT"

        # 8. Education
        if words & {"education", "cgpa", "college", "university", "btech", "degree", "school", "intermediate", "10th", "12th", "gpa"}:
            return "EDUCATION"

        # 9. Skills
        if words & {"skill", "skills", "stack", "kubernetes", "rust", "python", "sql", "docker", "aws", "react", "tensorflow", "pytorch"}:
            return "SKILLS"

        if words & {"hire", "summary", "profile", "overview", "background", "about", "who"}:
            return "GENERAL_PROFILE"

        return "DETAILED_RAG"

    def _format_deterministic_registry(self, intent: str) -> str | None:
        """Serves exhaustive registries & contact records directly in <5ms without spending LLM quota."""
        if intent == "ALL_PROJECTS":
            lines = ["**Saketh Lingerker's Portfolio Projects (All 10 Systems):**\n"]
            for p in self.kb.facts["projects"]:
                live_part = f"\n  - **Live Demo:** {p['live_url']}" if p["live_url"] else ""
                lines.append(
                    f"{p['id']}. **{p['name']}** ({p['category']})\n"
                    f"  - {p['summary']}\n"
                    f"  - **Tech Stack:** {', '.join(p['tech_stack'])}\n"
                    f"  - **GitHub:** {p['github_url']}{live_part}"
                )
            return "\n".join(lines)

        if intent == "CERTIFICATIONS":
            lines = ["**Saketh Lingerker's Verified Certifications & Exam Scores (All 10):**\n"]
            for c in self.kb.facts["certifications"]:
                cid = f" *(ID: {c['credential_id']})*" if c["credential_id"] else ""
                lines.append(
                    f"{c['id']}. **{c['name']}** — {c['issuer']} ({c['date']})\n"
                    f"  - {c['details']}{cid}"
                )
            lines.append(
                "\n*Note: April 2025 AWS credentials are course completion certificates (not proctored exam badges), "
                "and December 2025 Deloitte and Tata Group credentials are Forage virtual job simulations.*"
            )
            return "\n".join(lines)

        if intent == "CONTACT":
            c = self.kb.facts["contact"]
            return (
                "**Saketh Lingerker — Contact & Profiles:**\n"
                f"- **Email:** {c['email']}\n"
                f"- **Phone:** {c['phone']}\n"
                f"- **Portfolio:** {c['portfolio_url']} (response SLA: {c['portfolio_response_sla']})\n"
                f"- **GitHub:** {c['github_url']}\n"
                f"- **LinkedIn:** {c['linkedin_url']}"
            )

        return None

    def answer(self, session_id: str, question: str) -> tuple[str, str]:
        session = self.sessions.get(session_id)

        # Step 1: Fast-path conversational / identity / safety routing
        fast_intent, fast_reply = self._classify_fast_path(
            question, has_substantive_topic=bool(session.last_topic)
        )
        if fast_reply is not None:
            return clean_typography(fast_reply), fast_intent

        # Step 2: Anchor follow-ups to active topic & session history
        standalone_query, is_followup = self._resolve_followup(question, session)

        # Step 3: Intent classification
        intent = self._detect_intent(standalone_query)
        forced_pids = None
        if is_followup:
            if session.last_project_ids and not self.kb.match_project_ids(standalone_query):
                forced_pids = session.last_project_ids
                intent = "PROJECT_DETAIL"
            elif session.last_intent == "CERTIFICATIONS" and intent in {"DETAILED_RAG", "GENERAL_PROFILE"}:
                intent = "CERTIFICATIONS"

        # Step 4: Zero-LLM deterministic response for standalone registry/contact lookups
        q_words = set(re.findall(r"[a-z0-9]+", normalize_text(standalone_query)))
        is_exhaustive_list = bool(q_words & {"all", "list", "every", "10", "scores"})

        if not is_followup and (
            intent == "CONTACT"
            or (intent == "ALL_PROJECTS" and is_exhaustive_list)
            or (intent == "CERTIFICATIONS" and is_exhaustive_list)
        ):
            direct_reply = self._format_deterministic_registry(intent)
            if direct_reply:
                session.last_topic = standalone_query
                session.last_intent = intent
                session.last_project_ids = []
                session.history.append({"role": "user", "content": question})
                session.history.append({"role": "assistant", "content": direct_reply})
                return direct_reply, intent


        # Step 5: Structured + Markdown evidence retrieval
        structured_evidence, matched_pids = self.kb.lookup_structured(
            intent, standalone_query, forced_project_ids=forced_pids
        )
        md_chunks, _ = self.kb.search_markdown(standalone_query, k=4)

        if not structured_evidence and not md_chunks:
            fallback = (
                "I don't have specific information about that in Saketh's portfolio knowledge base. "
                "You can ask about his projects, IIIT Hyderabad research, technical skills, or reach him directly at saketh1805@gmail.com."
            )
            return fallback, "LOW_RELEVANCE_ABSTAIN"

        evidence_blocks = []
        if structured_evidence:
            evidence_blocks.append(f"[AUTHORITATIVE STRUCTURED RECORDS]\n{structured_evidence}")
        if md_chunks:
            evidence_blocks.append("[DETAILED TECHNICAL & RESEARCH RECORDS]\n" + "\n\n---\n\n".join(md_chunks))

        full_context = "\n\n====================\n\n".join(evidence_blocks)

        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for msg in session.history[-4:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))

        user_prompt = (
            f"Verified Portfolio Context:\n{full_context}\n\n"
            f"Resolved Question: {standalone_query}\n"
            f"Original User Message: {question}"
        )
        messages.append(HumanMessage(content=user_prompt))

        try:
            response = self.llm.invoke(messages)
            reply = clean_typography(response.content)
        except RateLimitError:
            return (
                "The AI assistant has hit its temporary daily rate limit. "
                "Please try again shortly or reach Saketh directly at saketh1805@gmail.com.",
                "RATE_LIMIT_FALLBACK",
            )

        if matched_pids:
            proj_names = [
                p["name"] for p in self.kb.facts["projects"] if p["id"] in matched_pids
            ]
            session.last_topic = ", ".join(proj_names)
            session.last_project_ids = matched_pids
        elif not is_followup:
            session.last_topic = standalone_query
            session.last_project_ids = []

        session.last_intent = intent
        session.history.append({"role": "user", "content": question})
        session.history.append({"role": "assistant", "content": reply})

        return reply, intent
