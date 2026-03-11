import sys
import os

sys.path.append(os.path.abspath("src"))

from rag.retriever import Retriever

retriever = Retriever()

query = "uncovered the truth"

results = retriever.retrieve(query)

for r in results:
    print("score:", r.score)
    print("title:", r.payload["title"])
    print("text:", r.payload["text"])
    print()