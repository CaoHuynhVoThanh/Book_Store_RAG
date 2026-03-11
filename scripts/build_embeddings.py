import json
import sys
import os

sys.path.append(os.path.abspath("src"))

from rag.indexer import Indexer

with open("data/books.json") as f:
    docs = json.load(f)

indexer = Indexer()
indexer.index_documents(docs)

print("Embedding build complete")