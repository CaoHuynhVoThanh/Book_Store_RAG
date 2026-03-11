from rag.embedder import Embedder
from rag.vector_store import VectorStore
from qdrant_client.models import PointStruct


class Indexer:

    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()

    def index_documents(self, documents):

        # lấy text để embed
        texts = [doc["text"] for doc in documents]

        vectors = self.embedder.embed_text(texts)

        points = []

        for i, doc in enumerate(documents):

            payload = {
                "title": doc["title"],
                "author": doc["author"],
                "chapter": doc["chapter"],
                "text": doc["text"],
                "genre": doc["metadata"]["genre"],
                "year": doc["metadata"]["year"]
            }

            points.append(
                PointStruct(
                    id=doc["id"],
                    vector=vectors[i],
                    payload=payload
                )
            )

        self.vector_store.upsert(points)