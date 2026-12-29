from collections import defaultdict, deque
import ipaddress
import logging
import os
import threading
import time
from typing import Optional
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from conversation import PortfolioAssistantService
from retrieval import EMBEDDING_MODEL_NAME

# override=False ensures Render environment variables take precedence over local .env
load_dotenv(override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("portfolio_ai")

app = FastAPI(
    title="NEXUS — Saketh Lingerker Portfolio AI",
    version="3.1.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# Restrict browser origins strictly to portfolio and local dev/preview servers
ALLOWED_ORIGINS = [
    "https://sakethlingerker.github.io",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:5173",
    "http://localhost:4173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Thread-safe sliding-window IP rate limiter (20 requests per 60 seconds)
RATE_LIMIT_MAX = 20
RATE_LIMIT_WINDOW = 60
_ip_requests: dict[str, deque[float]] = defaultdict(deque)
_rate_limit_lock = threading.Lock()
_rate_limit_checks = 0


def get_trusted_proxy_hops() -> int:
    """Default 0 ignores X-Forwarded-For unless an established ingress topology sets TRUSTED_PROXY_HOPS."""
    raw = os.getenv("TRUSTED_PROXY_HOPS", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _prune_stale_ips_locked(now: float) -> None:
    stale = [
        ip for ip, dq in _ip_requests.items()
        if not dq or (now - dq[-1] > RATE_LIMIT_WINDOW)
    ]
    for ip in stale:
        del _ip_requests[ip]


def _extract_client_ip(request: Request) -> str:
    """Extracts client IP from rightmost trusted proxy hop when TRUSTED_PROXY_HOPS > 0."""
    hops = get_trusted_proxy_hops()
    if hops > 0:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if len(parts) >= hops:
                candidate = parts[-hops]
                try:
                    return str(ipaddress.ip_address(candidate))
                except ValueError:
                    pass
    if request.client and request.client.host:
        try:
            return str(ipaddress.ip_address(request.client.host))
        except ValueError:
            return request.client.host
    return "unknown"


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    global _rate_limit_checks
    if request.url.path == "/chat":
        client_ip = _extract_client_ip(request)
        now = time.time()
        with _rate_limit_lock:
            _rate_limit_checks += 1
            if _rate_limit_checks % 50 == 0 or len(_ip_requests) > 256:
                _prune_stale_ips_locked(now)
            timestamps = _ip_requests[client_ip]
            while timestamps and now - timestamps[0] > RATE_LIMIT_WINDOW:
                timestamps.popleft()
            if len(timestamps) >= RATE_LIMIT_MAX:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please wait a minute before asking another question."},
                )
            timestamps.append(now)
    return await call_next(request)


assistant_service = PortfolioAssistantService()


class ChatContext(BaseModel):
    page: Optional[str] = Field(default=None, max_length=120)
    project_id: Optional[str] = Field(default=None, max_length=80)
    project_title: Optional[str] = Field(default=None, max_length=160)
    stage_index: Optional[int] = Field(default=None, ge=0, le=50)
    stage_title: Optional[str] = Field(default=None, max_length=160)
    stage_summary: Optional[str] = Field(default=None, max_length=500)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    session_id: Optional[str] = Field(default=None, min_length=4, max_length=80)
    context: Optional[ChatContext] = None


class ResetRequest(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=80)


class Citation(BaseModel):
    chunk_id: str
    domain: str
    topic: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    session_id: str
    citations: list[Citation] = Field(default_factory=list)


@app.get("/")
@app.get("/health")
def readiness_check():
    api_key_present = bool(os.getenv("GROQ_API_KEY"))
    docs_loaded = len(assistant_service.kb.docs) > 0
    projects_count = len(assistant_service.kb.facts.get("projects", []))
    projects_loaded = projects_count == 10

    if not (docs_loaded and projects_loaded):
        raise HTTPException(status_code=503, detail="Knowledge base dependencies not ready.")

    return {
        "status": "ready" if api_key_present else "degraded",
        "projects_indexed": projects_count,
        "markdown_chunks": len(assistant_service.kb.docs),
        "api_key_configured": api_key_present,
        "dense_available": assistant_service.kb.is_dense_available(),
        "embedding_model": EMBEDDING_MODEL_NAME,
    }


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    deadline = time.monotonic() + assistant_service.TOTAL_INFERENCE_DEADLINE_S
    req_id = uuid.uuid4().hex[:8]
    clean_q = payload.question.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if payload.session_id is None:
        session_id = uuid.uuid4().hex
    else:
        session_id = payload.session_id.strip()
        if len(session_id) < 4:
            raise HTTPException(status_code=400, detail="session_id must be at least 4 non-whitespace characters.")

    ctx_dict = payload.context.model_dump() if payload.context is not None else None

    try:
        answer, intent, meta = assistant_service.answer_with_meta(
            session_id,
            clean_q,
            context=ctx_dict,
            deadline=deadline,
        )
        logger.info(
            "req=%s | intent=%s | path=%s | retrieval_ms=%s | inference_ms=%s | attempts=%s | fallbacks=%s | total_ms=%s",
            req_id,
            intent,
            meta["execution_path"],
            meta["retrieval_ms"],
            meta["inference_ms"],
            meta["attempted_models"],
            meta["fallback_count"],
            meta["total_ms"],
        )
        return ChatResponse(
            answer=answer,
            intent=intent,
            session_id=session_id,
            citations=meta.get("citations", []),
        )
    except Exception as exc:
        logger.error("req=%s | error=%s", req_id, type(exc).__name__)
        return JSONResponse(
            status_code=502,
            content={
                "detail": "The AI assistant encountered a temporary issue. Please try again or email saketh1805@gmail.com.",
                "session_id": session_id,
                "citations": [],
            },
        )


@app.post("/reset")
def reset_session(payload: ResetRequest):
    session_id = payload.session_id.strip()
    if len(session_id) < 4:
        raise HTTPException(status_code=400, detail="session_id must be at least 4 non-whitespace characters.")
    assistant_service.sessions.reset(session_id)
    return {"status": "reset"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    # proxy_headers=False avoids double interpretation of X-Forwarded-For outside _extract_client_ip
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False, proxy_headers=False)
