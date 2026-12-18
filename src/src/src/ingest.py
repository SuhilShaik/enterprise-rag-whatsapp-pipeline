"""
Document Ingestion Pipeline:
Extracts text from enterprise PDFs, creates overlapping chunks,
generates Gemini embeddings, and upserts vectors into Pinecone.
"""

import argparse
import hashlib
import os
from typing import List, Dict
from dotenv import load_dotenv
from google import genai
from pinecone import Pinecone
from pypdf import PdfReader

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "enterprise-rag-support")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


def extract_pdf_pages(pdf_path: str) -> List[Dict]:
    """Read a PDF file and return text per page with page numbers."""
    reader = PdfReader(pdf_path)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": idx, "text": text})
    return pages


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Split text into overlapping character chunks for context preservation."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_pdf(pdf_path: str, batch_size: int = 50) -> None:
    if not GEMINI_API_KEY or not PINECONE_API_KEY:
        raise ValueError("Set GEMINI_API_KEY and PINECONE_API_KEY in your .env file.")

    genai_client = genai.Client(api_key=GEMINI_API_KEY)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)

    source_name = os.path.basename(pdf_path)
    pages = extract_pdf_pages(pdf_path)
    vectors = []

    for page_obj in pages:
        chunks = chunk_text(page_obj["text"])
        for chunk_idx, chunk in enumerate(chunks):
            emb_response = genai_client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=chunk,
            )
            embedding = emb_response.embeddings[0].values
            vec_id = hashlib.md5(
                f"{source_name}-p{page_obj['page']}-c{chunk_idx}".encode()
            ).hexdigest()

            vectors.append(
                {
                    "id": vec_id,
                    "values": embedding,
                    "metadata": {
                        "source": source_name,
                        "page": page_obj["page"],
                        "text": chunk,
                    },
                }
            )

            if len(vectors) >= batch_size:
                index.upsert(vectors=vectors)
                vectors = []

    if vectors:
        index.upsert(vectors=vectors)

    print(f"Successfully indexed '{source_name}' into Pinecone index '{PINECONE_INDEX_NAME}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index a PDF into Pinecone for Enterprise RAG.")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    args = parser.parse_args()
    ingest_pdf(args.pdf)
