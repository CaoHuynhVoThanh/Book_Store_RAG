from rapidfuzz import process, fuzz
from sentence_transformers import CrossEncoder
from rag.embedder import Embedder
from rag.vector_store import VectorStore
from processing.keyword_extract import analyze_query


class Retriever:

    def __init__(self, config):
        """Initialize retriever with reranker."""
        self.embedder = Embedder(config)
        self.vector_store = VectorStore(config)
        retriever_cfg = config.get("retriever", {})
        self.top_k = retriever_cfg.get("top_k", config.get("top_k", 5))
        self.author_score_threshold = retriever_cfg.get("author_match_threshold", 60)
        self.title_score_threshold = retriever_cfg.get("title_match_threshold", 50)
        self.reranker_model = retriever_cfg.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-12-v2")
        device = config.get("embedding_model", {}).get("device", "cpu")
        self.reranker = CrossEncoder(self.reranker_model, device=device)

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

    def _rerank_results(self, query: str, results: list, top_k: int) -> list:
        """Rerank results using CrossEncoder and return top_k."""
        if len(results) <= top_k:
            return results

        texts = []
        for r in results:
            payload = r.payload
            title = payload.get("title", "")
            author = payload.get("author", "")
            summary = payload.get("summary", "")
            text = f"{title}. Author: {author}. {summary}"
            texts.append(text)

        scores = self.reranker.predict([[query, text] for text in texts])
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        reranked_results = [results[i] for i in ranked_indices]

        return reranked_results

    def retrieve(self, query: str, top_k: int = None):
        """Retrieve and rerank documents: fetch top 20, then rerank to top_k."""
        query_vector = self.embedder.embed_text(query)
        k_value = top_k if top_k is not None else self.top_k
        fetch_size = 20  # Fetch top 20 for reranking

        parsed = analyze_query(query)
        authors = self.vector_store.get_distinct_authors()
        titles = self.vector_store.get_distinct_titles()

        results = []

        author_match = self._match_author(query, parsed, authors)
        if author_match:
            author_results = self.vector_store.search_by_author(
                author_match,
                query_vector,
                limit=fetch_size
            )
            if author_results:
                results = author_results

        if not results:
            title_match = self._match_title(query, titles)
            if title_match:
                title_results = self.vector_store.search_by_title(
                    title_match,
                    query_vector,
                    limit=fetch_size
                )
                if title_results:
                    results = title_results

        if not results:
            results = self.vector_store.search(query_vector=query_vector, limit=fetch_size)

        # Rerank results to get final top_k
        reranked = self._rerank_results(query, results, k_value)
        return reranked
