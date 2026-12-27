# Mini RAG API

![Mini RAG API](docs/screenshot.png)

FastAPI + sentence-transformers + ChromaDB retrieval-augmented generation demo by Arnav Kumar.
Ingest documents, chunk, embed, semantic search, grounded answer.
Run: pip install -r requirements.txt && uvicorn backend.main:app --reload
Sample doc: sample_docs/rag_notes.txt

Optional LLM: set OPENAI_API_KEY so /ask sends retrieved context to LLM; without key returns context.
