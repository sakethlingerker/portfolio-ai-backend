import logging
import os
import time
import uuid
from collections import defaultdict, deque
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from conversation import PortfolioAssistantService

# override=False ensures Render environment variables take precedence over local .env
load_dotenv(override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("portfolio_ai")

app = FastAPI(
    title="Saketh Lingerker Portfolio AI",
    version="3.0.0",
    docs_url="/docs",
    redoc_url=None,
)

# Restrict browser origins strictly to your portfolio and local dev servers
ALLOWED_ORIGINS = [
    "https://sakethlingerker.github.io",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Sliding-window IP rate limiter (20 requests per 60 seconds)
RATE_LIMIT_MAX = 20
RATE_LIMIT_WINDOW = 60
_ip_requests: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.url.path == "/chat":
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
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


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    session_id: str = Field(default="default-session", min_length=4, max_length=80)


class ResetRequest(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=80)


class ChatResponse(BaseModel):
    answer: str
    intent: str


@app.get("/")
@app.get("/health")
def readiness_check():
    api_key_present = bool(os.getenv("GROQ_API_KEY"))
    docs_loaded = len(assistant_service.kb.docs) > 0
    projects_loaded = len(assistant_service.kb.facts.get("projects", [])) == 10
    healthy = api_key_present and docs_loaded and projects_loaded

    if not healthy:
        raise HTTPException(status_code=503, detail="Service dependencies not ready.")

    return {
        "status": "ready",
        "projects_indexed": 10,
        "markdown_chunks": len(assistant_service.kb.docs),
    }


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    req_id = uuid.uuid4().hex[:8]
    clean_q = payload.question.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    start = time.time()
    try:
        answer, intent = assistant_service.answer(payload.session_id.strip(), clean_q)
        latency_ms = round((time.time() - start) * 1000, 1)
        logger.info(f"req={req_id} | intent={intent} | latency_ms={latency_ms}")
        return ChatResponse(answer=answer, intent=intent)
    except Exception as exc:
        latency_ms = round((time.time() - start) * 1000, 1)
        logger.error(f"req={req_id} | error={type(exc).__name__} | latency_ms={latency_ms}")
        raise HTTPException(
            status_code=502,
            detail="The AI assistant encountered a temporary issue. Please try again or email saketh1805@gmail.com.",
        )


@app.post("/reset")
def reset_session(payload: ResetRequest):
    assistant_service.sessions.reset(payload.session_id.strip())
    return {"status": "reset"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
