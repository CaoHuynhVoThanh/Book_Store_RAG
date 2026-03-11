from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


class VectorStore:
    def __init__(self, host="localhost", port=6333, collection_name="documents", vector_size=384):

        self.collection_name = collection_name

        self.client = QdrantClient(
            host=host,
            port=port
        )

        self.vector_size = vector_size

        self._create_collection()

    def _create_collection(self):
        """Create collection if not exists"""

        collections = self.client.get_collections().collections
        names = [c.name for c in collections]

        if self.collection_name not in names:

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )

    def upsert(self, points):

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
    def search(self, query_vector, limit=3):

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit
        )
        # print(type(results.points))
        # print(type(results.points[0]))

        return results.points