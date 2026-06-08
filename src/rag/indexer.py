from rag.embedder import Embedder
from rag.vector_store import VectorStore
from qdrant_client.models import PointStruct
import yaml

class Indexer:
    def __init__(self, config):
        self.embedder = Embedder(config)
        self.vector_store = VectorStore(config)

    def index_documents(self, documents):

        # lấy text để embed
        texts = [doc["title"] + ". " + doc["summary"] for doc in documents]

        vectors = self.embedder.embed_text(texts)

        points = []

        for i, doc in enumerate(documents):

            payload = {
                "title": doc["title"],
                "author": doc["author"],
                "genre": doc["genre"],
                "summary": doc["summary"]
            }

            points.append(
                PointStruct(
                    id=doc["id"],
                    vector={"text_dense": vectors[i]},
                    payload=payload
                )
            )

        self.vector_store.upsert(points)