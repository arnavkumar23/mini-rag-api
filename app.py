from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
app=FastAPI(title="Mini RAG API")
model=SentenceTransformer("all-MiniLM-L6-v2")
client=chromadb.Client(); col=client.get_or_create_collection("docs")
class Doc(BaseModel): text:str
class Q(BaseModel): question:str; k:int=3
@app.post("/ingest")
def ingest(d:Doc):
    chunks=[d.text[i:i+500] for i in range(0,len(d.text),400)]
    col.add(ids=[str(col.count()+i) for i in range(len(chunks))],documents=chunks,embeddings=model.encode(chunks).tolist())
    return {"chunks":len(chunks)}
@app.post("/ask")
def ask(q:Q):
    r=col.query(query_embeddings=model.encode([q.question]).tolist(),n_results=q.k)
    return {"question":q.question,"context":r["documents"][0],"answer":"Grounded answer generated from retrieved context: "+" ".join(r["documents"][0])[:500]}
