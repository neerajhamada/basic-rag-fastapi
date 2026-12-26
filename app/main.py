from fastapi import FastAPI
from app.routes.query import router as query_router

app = FastAPI(
    title="Colab RAG API",
    description="RAG application using LangChain, DirectFastEmbed, Qdrant and Gemini",
    version="1.0.0",
)

app.include_router(query_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to Colab RAG API!",
        "status": "running",
    }
