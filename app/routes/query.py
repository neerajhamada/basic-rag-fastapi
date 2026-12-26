import os
from pathlib import Path
from dotenv import load_dotenv

from fastapi import APIRouter
from langchain_qdrant import QdrantVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from app.embeddings import DirectFastEmbed

load_dotenv()

router = APIRouter(
    prefix="/query",
    tags=["query"],
)

db_path = Path(__file__).parent.parent.parent / "qdrant_data"
qdrant_url = os.getenv("QDRANT_URL")

# Must match the exact model used in app/index.py
embedding_model = DirectFastEmbed(model_name="BAAI/bge-base-en-v1.5")

connection_kwargs = {"url": qdrant_url} if qdrant_url else {"path": str(db_path)}

vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embedding_model,
    collection_name="sample_collection",
    **connection_kwargs,
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
)


@router.post("/")
def query(question: str):
    search_results = vector_db.similarity_search(query=question, k=3)

    context = "\n\n".join(
        [
            f"[Page {result.metadata.get('page', 'unknown')}] "
            f"{result.page_content}"
            for result in search_results
        ]
    )

    SYSTEM_PROMPT = f"""
    You are a helpful assistant that answers questions
    based on the provided context.

    If the context does not contain the answer,
    respond with "I don't know."

    Include page numbers wherever applicable.

    Context:
    {context}
    """

    response = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", question),
    ])

    return {
        "question": question,
        "answer": response.content,
    }
