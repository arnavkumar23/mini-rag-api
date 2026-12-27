from fastapi import APIRouter, UploadFile, File, HTTPException
import fitz
from pydantic import BaseModel
from backend.services.rag import ingest,ask,generate
router=APIRouter()
class Doc(BaseModel): text:str
class Q(BaseModel): question:str; k:int=3
@router.post("/ingest")
def ingest_doc(d:Doc):
    if not d.text.strip(): raise HTTPException(400,"text is empty")
    return {"chunks":ingest(d.text)}
@router.post("/ask")
def ask_q(q:Q):
    ctx=ask(q.question,q.k)
    return {"question":q.question,"context":ctx,"answer":generate(q.question,ctx)}

@router.post("/ingest-pdf")
async def ingest_pdf(file: UploadFile = File(...)):
    data=await file.read(); doc=fitz.open(stream=data,filetype="pdf")
    text="\n".join(page.get_text() for page in doc)
    return {"filename":file.filename,"chunks":ingest(text)}
