"""Shared pytest fixtures preserving strict isolation while avoiding repeated service construction."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

# Must be set before any test imports `main` / `conversation` on CI without .env
os.environ.setdefault("GROQ_API_KEY", "test-offline-dummy-key")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from conversation import PortfolioAssistantService, SessionManager  # noqa: E402


class SharedMockLLM:
    """Offline mock LLM recording invoked messages and returning grounded responses."""

    def __init__(self):
        self.calls: list[list] = []

    def invoke(self, messages, timeout=None):
        self.calls.append(messages)
        user_msg = messages[-1].content if messages else ""
        lower = user_msg.lower()
        resolved_q = lower.split("resolved question:")[-1] if "resolved question:" in lower else lower
        if "availability" in resolved_q and "target roles" in resolved_q:
            return SimpleNamespace(
                content=(
                    "- **Availability:** Joining pending for off-campus TCS Digital (Systems Engineer).\n"
                    "- **Location:** Hyderabad, Telangana, India (IST).\n"
                    "- **Target Roles:** Software Engineer, Systems Engineer, Applied AI Developer.\n"
                    "- **Strongest Projects:** Enterprise-Ready RAG Agent, Vehicle Insurance MLOps Pipeline, Smart Feedback Collection & Analysis System."
                )
            )
        if "certification #7" in resolved_q or "tcs ion nqt" in resolved_q:
            return SimpleNamespace(
                content="- **TCS iON NQT – Cognitive Score Card:** Overall 91.51% (1647.24 / 1800), Numerical Ability 600.00 / 600."
            )
        if "real-time flight fare prediction" in resolved_q or "project #7" in resolved_q:
            return SimpleNamespace(
                content="- **Real-Time Flight Fare Prediction:** Random Forest and XGBoost ensemble achieving 96.95% test R-squared."
            )
        if "live demo" in resolved_q and "enterprise-ready rag agent" in resolved_q:
            return SimpleNamespace(
                content="- **Enterprise-Ready RAG Agent** has a live demo at https://enterprise-ready-rag-agent.streamlit.app/."
            )
        if "flask" in resolved_q:
            return SimpleNamespace(
                content="- Projects using **Flask**: Smart Feedback Collection & Analysis System, Crop Recommendation System, Real-Time Flight Fare Prediction, Polyglot AI."
            )
        if "api" in resolved_q:
            return SimpleNamespace(
                content="- API-powered projects include Enterprise-Ready RAG Agent, Smart Feedback, ATS Resume Expert Pro, Crop Recommendation System, Flight Fare Prediction, Polyglot AI, and Cloudcast Weather App."
            )
        return SimpleNamespace(content="Grounded response based on verified portfolio context.")


@pytest.fixture(scope="session")
def _session_service():
    """Constructs one PortfolioAssistantService once per session to eliminate repeated ChatGroq/KB init cost."""
    svc = PortfolioAssistantService()
    snapshot = {
        "kb": svc.kb,
        "facts": copy.deepcopy(svc.kb.facts),
        "kb_encoder": svc.kb._encoder,
        "kb_encoder_injected": svc.kb._encoder_injected,
        "llm_clients": list(svc._llm_clients),
        "default_llm": svc._default_llm,
        "fast_llm": svc.fast_llm,
        "primary_timeout": svc.PRIMARY_TIMEOUT_S,
        "fallback_timeout": svc.FALLBACK_TIMEOUT_S,
        "total_deadline": svc.TOTAL_INFERENCE_DEADLINE_S,
        "fast_rewrite_max": svc.FAST_REWRITE_MAX_TIMEOUT_S,
        "gen_reserve": svc.GENERATION_RESERVE_S,
        "fast_rewrite_min": svc.FAST_REWRITE_MIN_TIMEOUT_S,
        "main_buffer": svc.MAIN_GEN_BUFFER_S,
        "min_attempt_budget": svc.MIN_ATTEMPT_BUDGET_S,
    }
    return svc, snapshot


@pytest.fixture
def service(_session_service):
    """Function-scoped resettable wrapper around the session service."""
    svc, snap = _session_service

    def _restore():
        svc.kb = snap["kb"]
        svc.kb.facts = copy.deepcopy(snap["facts"])
        svc.kb._encoder = snap["kb_encoder"]
        svc.kb._encoder_injected = snap["kb_encoder_injected"]
        svc.kb._dense_encode_failed = False
        svc.kb.__dict__.pop("lookup_structured", None)
        svc.kb.__dict__.pop("search_markdown", None)
        svc.sessions = SessionManager()
        svc._llm_clients = list(snap["llm_clients"])
        svc._default_llm = snap["default_llm"]
        svc.PRIMARY_TIMEOUT_S = snap["primary_timeout"]
        svc.FALLBACK_TIMEOUT_S = snap["fallback_timeout"]
        svc.TOTAL_INFERENCE_DEADLINE_S = snap["total_deadline"]
        svc.FAST_REWRITE_MAX_TIMEOUT_S = snap["fast_rewrite_max"]
        svc.GENERATION_RESERVE_S = snap["gen_reserve"]
        svc.FAST_REWRITE_MIN_TIMEOUT_S = snap["fast_rewrite_min"]
        svc.MAIN_GEN_BUFFER_S = snap["main_buffer"]
        svc.MIN_ATTEMPT_BUDGET_S = snap["min_attempt_budget"]

    _restore()
    mock_llm = SharedMockLLM()
    svc.llm = mock_llm
    svc.fast_llm = mock_llm
    yield svc
    _restore()
    svc.llm = snap["default_llm"]
    svc.fast_llm = snap["fast_llm"]
