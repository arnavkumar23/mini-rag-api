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
