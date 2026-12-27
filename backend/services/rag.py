from sentence_transformers import SentenceTransformer
import chromadb
model=SentenceTransformer("all-MiniLM-L6-v2")
client=chromadb.Client(); col=client.get_or_create_collection("docs")
def ingest(text):
    chunks=[text[i:i+500] for i in range(0,len(text),400)]
    col.add(ids=[str(col.count()+i) for i in range(len(chunks))],documents=chunks,embeddings=model.encode(chunks).tolist())
    return len(chunks)
def ask(q,k=3):
    r=col.query(query_embeddings=model.encode([q]).tolist(),n_results=k)
    return r["documents"][0]
import os, requests
def generate(q,ctx):
    key=os.getenv("OPENAI_API_KEY")
    if not key: return " ".join(ctx)[:500]
    r=requests.post("https://api.openai.com/v1/chat/completions",headers={"Authorization":f"Bearer {key}"},json={"model":os.getenv("OPENAI_MODEL","gpt-4o-mini"),"messages":[{"role":"system","content":"Answer only from context. If not in context, say not found."},{"role":"user","content":"Context:\n"+"\n".join(ctx)+"\n\nQuestion: "+q}]},timeout=60)
    r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]
