# Mini RAG API
FastAPI + sentence-transformers + ChromaDB retrieval-augmented generation demo by Arnav Kumar.
Ingest documents, chunk, embed, semantic search, grounded answer.
Run: pip install -r requirements.txt && uvicorn backend.main:app --reload
Sample doc: sample_docs/rag_notes.txt

Optional LLM: set OPENAI_API_KEY so /ask sends retrieved context to LLM; without key returns context.


## Retrieval
Hybrid search (vector + BM25), reranking of top-20 candidates, top-5 sent to LLM. Metadata filtering, query rewriting and MMR are next improvements.
