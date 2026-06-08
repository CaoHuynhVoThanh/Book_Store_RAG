import argparse

import yaml
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_collection(config, recreate=False):
    vector_store = config["vector_store"]
    collection_name = vector_store["collection_name"]
    vector_size = config["embedding_model"]["dimension"]

    client = QdrantClient(
        host=vector_store["host"],
        port=vector_store["port"],
    )

    collections = client.get_collections().collections
    collection_exists = collection_name in [collection.name for collection in collections]

    if collection_exists and recreate:
        client.delete_collection(collection_name)
        collection_exists = False

    if collection_exists:
        print(f"Collection '{collection_name}' already exists")
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "text_dense": VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            )
        },
    )

    print(
        f"Created collection '{collection_name}' "
        f"with vector 'text_dense' size={vector_size}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Create Qdrant collection")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection if it already exists",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    create_collection(load_config(args.config), recreate=args.recreate)
