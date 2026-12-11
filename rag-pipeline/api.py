"""Serve the pipeline over REST:  uvicorn api:app --reload"""
import os

from fastapi import FastAPI
from pydantic import BaseModel

from rag.pipeline import RAGPipeline

app = FastAPI(title="RAG Pipeline API")
rag = RAGPipeline(os.getenv("RAG_INDEX", "index"), os.getenv("RAG_EMBEDDER", "minilm")).load()


class Query(BaseModel):
    question: str
    k: int = 4


@app.post("/ask")
def ask(q: Query):
    return rag.ask(q.question, k=q.k)
