import sys
import os
import re
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from src.prompts.templates import RECOMMEND_BOOK_PROMPT, QUERY_EXTRACTION_PROMPT
from src.core.gemini_client import GeminiClient
load_dotenv()

from rag.retriever import Retriever
def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

retriever = Retriever(config=load_config())

gemini_client = GeminiClient()
query = "Gợi ý một vài cuốn sách hành trình về phương Đông"
response = gemini_client.generate(QUERY_EXTRACTION_PROMPT.format(query=query))
match = re.search(r"\{.*\}", response, re.DOTALL)
if match:
    json_text = match.group()
    query_data = yaml.safe_load(json_text)
else:
    raise ValueError("Cannot parse LLM output")

results = retriever.retrieve(query_data["search_query"], top_k=query_data["top_k"])

for r in results:
    print("score:", r.score)
    print("title:", r.payload.get("title", "N/A"))
    print("author:", r.payload.get("author", "N/A"))
    print("summary:", r.payload.get("summary", "N/A"))
    print()
    
results_text = gemini_client.generate(RECOMMEND_BOOK_PROMPT.format(
    context="\n".join([
    f"- Tiêu đề: {r.payload.get('title', 'N/A')}\n  Tác giả: {r.payload.get('author', 'N/A')}\n  Tóm tắt: {r.payload.get('summary', 'N/A')}"
    for r in results
]),
    query=query,
    k=query_data["top_k"]
)) 
print(results_text)
