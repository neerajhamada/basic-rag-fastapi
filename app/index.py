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

# Set to an int (e.g., 20) for a quick test, or None to index all pages
# MAX_PAGES = 20

with pymupdf.open(str(pdf_path)) as pdf:
    # pages = pdf[:MAX_PAGES] if MAX_PAGES else pdf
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

# Faster on CPU than bge-large; use the exact same model name in app/routes/query.py
embedding_model = DirectFastEmbed(model_name="BAAI/bge-base-en-v1.5")
connection_kwargs = {"url": qdrant_url} if qdrant_url else {"path": str(db_path)}

# Embed and upload in batches so you see live progress
# batch_size = 50
# first_batch = chunks[:batch_size]
vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="sample_collection",
    force_recreate=True,
    **connection_kwargs,
)
# print(f"Indexed {len(first_batch)} / {len(chunks)} chunks")

# for i in range(batch_size, len(chunks), batch_size):
#     batch = chunks[i : i + batch_size]
#     vector_store.add_documents(batch)
#     print(f"Indexed {min(i + batch_size, len(chunks))} / {len(chunks)} chunks")

target = qdrant_url if qdrant_url else str(db_path)
print(f"Done! Indexed {len(chunks)} chunks into {target}.")
