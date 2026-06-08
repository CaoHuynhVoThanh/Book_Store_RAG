import json
import sys
import os

import yaml

sys.path.append(os.path.abspath("src"))

from rag.indexer import Indexer

with open("data/books.json", encoding="utf-8") as f:
    docs = json.load(f)

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

config = load_config()
indexer = Indexer(config)
indexer.index_documents(docs)

print("Embedding build complete")