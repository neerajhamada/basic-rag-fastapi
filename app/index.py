import os
from pathlib import Path
from dotenv import load_dotenv

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from app.embeddings import DirectFastEmbed

load_dotenv()

pdf_path = Path(__file__).parent / "data" / "sample.pdf"
db_path = Path(__file__).parent.parent / "qdrant_data"
qdrant_url = os.getenv("QDRANT_URL")

with pymupdf.open(str(pdf_path)) as pdf:
    docs = [
        Document(
            page_content=page.get_text(),
            metadata={"page": i + 1, "source": str(pdf_path)},
        )
        for i, page in enumerate(pdf)
        if page.get_text().strip()
    ]

print(f"Loaded {len(docs)} non-empty pages from {pdf_path}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
)
chunks = text_splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

if not chunks:
    raise ValueError("No text extracted from PDF!")

# Use the same model in app/routes/query.py
embedding_model = DirectFastEmbed(model_name="BAAI/bge-base-en-v1.5")
connection_kwargs = {"url": qdrant_url} if qdrant_url else {"path": str(db_path)}

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="sample_collection",
    force_recreate=True,
    **connection_kwargs,
)

target = qdrant_url if qdrant_url else str(db_path)
print(f"Done! Indexed {len(chunks)} chunks into {target}.")
