import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rag_engine import ask_bot

app = FastAPI(
    title="Saketh Lingerker Portfolio RAG API",
    description="Grounded Q&A backend for Saketh Lingerker's portfolio chatbot.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://sakethlingerker.github.io",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
        "*",  # Optional: remove "*" after testing to restrict calls strictly to your portfolio
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, description="Visitor question")


class ChatResponse(BaseModel):
    answer: str


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Saketh Portfolio RAG Chatbot"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    try:
        reply = ask_bot(payload.question.strip())
        return ChatResponse(answer=reply)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM inference failed: {str(exc)}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
