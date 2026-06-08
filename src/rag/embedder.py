import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
import yaml

class Embedder:
    def __init__(self, config):
        """
        Initialize embedding model
        """
        logger.info(f"Loading embedding model: {config['embedding_model']['name']}")
        self.model = SentenceTransformer(config['embedding_model']['name'], device=config['embedding_model']['device'])

    def embed_text(self, texts):
        return self.model.encode(texts).tolist()

    def embed_batch(self, texts: list[str]):
        """
        Generate embeddings for multiple texts
        """
        return self.model.encode(texts).tolist()


def build_qdrant_points(texts, config, metadatas=None):
    """
    Convert texts to Qdrant points format
    """
    embedding_model = Embedder(config)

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