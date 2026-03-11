import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name="all-MiniLM-L6-v2", device="cpu"):
        """
        Initialize embedding model
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)

    def embed_text(self, text: str):
        """
        Generate embedding for a single text
        """
        return self.model.encode(text).tolist()

    def embed_batch(self, texts: list[str]):
        """
        Generate embeddings for multiple texts
        """
        return self.model.encode(texts).tolist()


def build_qdrant_points(texts, metadatas=None):
    """
    Convert texts to Qdrant points format
    """
    embedding_model = Embedder()

    vectors = embedding_model.embed_batch(texts)

    points = []
    for i, vector in enumerate(vectors):

        payload = {
            "text": texts[i]
        }

        if metadatas:
            payload.update(metadatas[i])

        points.append({
            "id": i,
            "vector": vector,
            "payload": payload
        })

    return points