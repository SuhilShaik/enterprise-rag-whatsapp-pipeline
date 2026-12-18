"""
FastAPI Enterprise RAG Service:
Receives customer or internal queries (from WhatsApp via n8n or REST clients),
retrieves top-k context from Pinecone, and generates grounded Gemini responses.
"""

import os
import time
from typing import List
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from pinecone import Pinecone
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "enterprise-rag-support")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")

app = FastAPI(
    title="Enterprise RAG WhatsApp Support API",
    description="Low-latency RAG pipeline powered by Pinecone, Gemini API, and n8n",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="User question from WhatsApp or API")
    sender_id: str = Field(default="anonymous", description="WhatsApp phone or user ID")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of chunks to retrieve")


class SourceCitation(BaseModel):
    source: str
    page: int
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: List[SourceCitation]
    latency_ms: float


def get_clients():
    if not GEMINI_API_KEY or not PINECONE_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GEMINI_API_KEY or PINECONE_API_KEY environment variables.",
        )
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return genai_client, pc.Index(PINECONE_INDEX_NAME)


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "enterprise-rag-whatsapp-pipeline"}


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    start_time = time.perf_counter()
    genai_client, index = get_clients()

    # 1. Embed incoming question
    emb_resp = genai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=req.question,
    )
    query_vector = emb_resp.embeddings[0].values

    # 2. Retrieve relevant context from Pinecone
    search_results = index.query(
        vector=query_vector,
        top_k=req.top_k,
        include_metadata=True,
    )

    matches = search_results.get("matches", [])
    if not matches:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return QueryResponse(
            answer="I could not find verified company documentation matching your question. Please contact support.",
            citations=[],
            latency_ms=latency_ms,
        )

    context_blocks = []
    citations = []
    for match in matches:
        meta = match.get("metadata", {})
        source = str(meta.get("source", "unknown"))
        page = int(meta.get("page", 0))
        text = str(meta.get("text", ""))
        context_blocks.append(f"\n{text}")
        citations.append(
            SourceCitation(source=source, page=page, score=round(float(match.get("score", 0.0)), 4))
        )

    context_str = "\n\n---\n\n".join(context_blocks)

    # 3. Generate grounded answer using Gemini
    prompt = f"""You are an enterprise customer support assistant.
Answer the user's question ONLY using the verified context below.
If the context does not contain the answer, state clearly that the information is not available in company records.
Keep the answer concise and clear for WhatsApp readability.

Context:
{context_str}

Question: {req.question}
"""

    gen_resp = genai_client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return QueryResponse(
        answer=(gen_resp.text or "").strip(),
        citations=citations,
        latency_ms=latency_ms,
    )
