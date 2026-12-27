from sentence_transformers import SentenceTransformer
import chromadb
model=SentenceTransformer("all-MiniLM-L6-v2")
client=chromadb.Client(); col=client.get_or_create_collection("docs")
def ingest(text):
    chunks=[text[i:i+500] for i in range(0,len(text),400)]
    col.add(ids=[str(col.count()+i) for i in range(len(chunks))],documents=chunks,embeddings=model.encode(chunks).tolist())
    return len(chunks)
def _bm25(q,docs):
    import math,collections
    qt=q.lower().split(); N=len(docs); avg=sum(len(d.lower().split()) for d in docs)/max(N,1); out=[]
    for d in docs:
        w=d.lower().split(); tf=collections.Counter(w); sc=0
        for t in qt:
            df=sum(1 for x in docs if t in x.lower().split()); idf=math.log(1+(N-df+.5)/(df+.5)); f=tf[t]
            sc+=idf*f*2.2/(f+1.2*(.25+.75*len(w)/avg)) if f else 0
        out.append(sc)
    return out
def rerank(q,docs):
    bm=_bm25(q,docs); qt=set(q.lower().split())
    scored=[b+len(qt & set(d.lower().split())) for b,d in zip(bm,docs)]
    return [d for _,d in sorted(zip(scored,docs),reverse=True)]
def ask(q,k=5):
    # Hybrid: vector retrieve top-20, BM25+overlap rerank, return top-5 to LLM
    r=col.query(query_embeddings=model.encode([q]).tolist(),n_results=min(20,max(col.count(),1)))
    docs=r["documents"][0]
    return rerank(q,docs)[:k]
import os, requests
def generate(q,ctx):
    key=os.getenv("OPENAI_API_KEY")
    if not key: return " ".join(ctx)[:500]
    r=requests.post("https://api.openai.com/v1/chat/completions",headers={"Authorization":f"Bearer {key}"},json={"model":os.getenv("OPENAI_MODEL","gpt-4o-mini"),"messages":[{"role":"system","content":"Answer only from context. If not in context, say not found."},{"role":"user","content":"Context:\n"+"\n".join(ctx)+"\n\nQuestion: "+q}]},timeout=60)
    r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]
