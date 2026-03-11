from rag.embedder import Embedder
from rag.vector_store import VectorStore


class Retriever:

    def __init__(self, top_k: int = 5):
        """
        Initialize retriever
        """
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self.top_k = top_k

    def retrieve(self, query: str):
        """
        Retrieve relevant documents for a query
        """

        # tạo embedding cho query
        query_vector = self.embedder.embed_text(query)

        # search trong vector database
        results = self.vector_store.search(
            query_vector=query_vector,
            limit=self.top_k
        )

        # documents = []

        # for r in results:
        #     documents.append(r.payload["text"])

        return results