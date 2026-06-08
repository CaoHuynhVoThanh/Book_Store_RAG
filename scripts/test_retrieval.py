import sys
import os

import yaml

sys.path.append(os.path.abspath("src"))

from rag.retriever import Retriever
def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

retriever = Retriever(config=load_config())

query = "sách của Tony"

results = retriever.retrieve(query)

for r in results:
    print("score:", r.score)
    print("title:", r.payload["title"])
    print("summary:", r.payload["summary"])
    print()