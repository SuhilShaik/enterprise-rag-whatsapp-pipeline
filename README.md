# enterprise-rag-whatsapp-pipeline
Production RAG customer support &amp; PDF/web indexing pipeline using Pinecone Vector DB, n8n, LLM APIs &amp; WhatsApp
# Enterprise RAG Customer Support & Document Indexing Pipeline

Production-ready **Retrieval-Augmented Generation (RAG)** assistant designed for enterprise customer support and internal operations. It indexes unstructured company PDFs and knowledge bases into **Pinecone Vector DB**, generates grounded answers with **Google Gemini**, and integrates directly with **WhatsApp** via **n8n** orchestration.

---

## System Architecture

1. **Document Ingestion (`src/ingest.py`):** Loads company PDFs, splits text into overlapping chunks, generates dense embeddings using Google Gemini, and upserts vectors with source metadata into Pinecone.
2. **RAG API Service (`src/app.py`):** FastAPI service exposing `/query` and `/health` endpoints. Embeds incoming user queries, retrieves top-k relevant passages from Pinecone, enforces strict grounding instructions, and returns answers with citations and latency metrics.
3. **WhatsApp Orchestration (`n8n/whatsapp_rag_workflow.json`):** Listens to incoming WhatsApp messages via webhook, calls the FastAPI `/query` endpoint, and sends grounded replies back to customers in real time.

---

## Tech Stack
- **Backend & AI:** Python 3.11, FastAPI, Google Gemini API (`google-genai`)
- **Vector Database:** Pinecone Serverless
- **Orchestration & Messaging:** n8n, WhatsApp Business Cloud API
- **Deployment:** Docker, Uvicorn

---

## Repository Structure
```text
enterprise-rag-whatsapp-pipeline/
├── src/
│   ├── ingest.py                  # PDF chunking, embedding & Pinecone indexing
│   └── app.py                     # FastAPI RAG query server
├── n8n/
│   └── whatsapp_rag_workflow.json # Importable n8n WhatsApp automation workflow
├── .env.example                   # Environment variable template (no real keys)
├── .gitignore                     # Excludes secrets, virtualenvs & raw docs
├── Dockerfile                     # Production container build
├── requirements.txt               # Python dependencies
└── README.md
