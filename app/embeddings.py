from typing import List
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding


class DirectFastEmbed(Embeddings):
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [vec.tolist() for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return next(self.model.embed([text])).tolist()
