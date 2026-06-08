from rapidfuzz import process, fuzz
from rag.embedder import Embedder
from rag.vector_store import VectorStore
from processing.keyword_extract import analyze_query


class Retriever:

    def __init__(self, config):
        """Initialize retriever."""
        self.embedder = Embedder(config)
        self.vector_store = VectorStore(config)
        self.top_k = config.get("top_k", 5)
        self.author_score_threshold = config.get("author_match_threshold", 60)
        self.title_score_threshold = config.get("title_match_threshold", 50)

    def _match_author(self, query: str, parsed: dict, authors: list[str]) -> str | None:
        if parsed.get("persons"):
            return parsed["persons"][0]

        match = process.extractOne(
            query,
            authors,
            scorer=fuzz.WRatio,
            processor=str.lower
        )
        if match and match[1] >= self.author_score_threshold:
            return match[0]
        return None

    def _match_title(self, query: str, titles: list[str]) -> str | None:
        match = process.extractOne(
            query,
            titles,
            scorer=fuzz.WRatio,
            processor=str.lower
        )
        if match and match[1] >= self.title_score_threshold:
            return match[0]
        return None

    def retrieve(self, query: str, top_k: int = None):
        """Retrieve relevant documents from Qdrant using author/title priority then cosine similarity."""
        query_vector = self.embedder.embed_text(query)
        limit = top_k if top_k is not None else self.top_k

        parsed = analyze_query(query)
        authors = self.vector_store.get_distinct_authors()
        titles = self.vector_store.get_distinct_titles()

        author_match = self._match_author(query, parsed, authors)
        if author_match:
            author_results = self.vector_store.search_by_author(
                author_match,
                query_vector,
                limit=limit
            )
            if author_results:
                return author_results

        title_match = self._match_title(query, titles)
        if title_match:
            title_results = self.vector_store.search_by_title(
                title_match,
                query_vector,
                limit=limit
            )
            if title_results:
                return title_results

        return self.vector_store.search(query_vector=query_vector, limit=limit)
