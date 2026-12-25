from fastapi import APIRouter
from pydantic import BaseModel
from backend.services.rag import ingest,ask
router=APIRouter()
class Doc(BaseModel): text:str
class Q(BaseModel): question:str; k:int=3
@router.post("/ingest")
def ingest_doc(d:Doc): return {"chunks":ingest(d.text)}
@router.post("/ask")
def ask_q(q:Q):
    ctx=ask(q.question,q.k)
    return {"question":q.question,"context":ctx,"answer":" ".join(ctx)[:500]}
