from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from backend.routes.rag import router
app=FastAPI(title="Mini RAG API")
app.include_router(router)
app.mount("/",StaticFiles(directory="frontend",html=True),name="frontend")
