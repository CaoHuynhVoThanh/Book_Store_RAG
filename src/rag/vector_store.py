from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchValue


class VectorStore:
    def __init__(self, config):
        vs = config["vector_store"]

        self.collection_name = vs["collection_name"]
        self.vector_size = config["embedding_model"]["dimension"]

        self.client = QdrantClient(
            host=vs["host"],
            port=vs["port"]
        )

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

    def _collect_field_values(self, field_name: str):
        values = set()
        offset = None

        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in points:
                payload = point.payload
                if payload and field_name in payload:
                    value = payload[field_name]
                    if value:
                        values.add(value)

            if offset is None:
                break

        return list(values)

    def get_distinct_authors(self):
        return self._collect_field_values("author")

    def get_distinct_titles(self):
        return self._collect_field_values("title")

    def search(self, query_vector, limit=3):
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using="text_dense",
            limit=limit
        )

        return results.points

    def search_by_field(self, field_name, field_value, query_vector, limit=5):
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using="text_dense",
            limit=limit,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key=field_name,
                        match=MatchValue(value=field_value)
                    )
                ]
            )
        )

        return results.points

    def search_by_author(self, author, query_vector, limit=5):
        return self.search_by_field("author", author, query_vector, limit)

    def search_by_title(self, title, query_vector, limit=5):
        return self.search_by_field("title", title, query_vector, limit)
