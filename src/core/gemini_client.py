import os
import google.generativeai as genai
from dotenv import load_dotenv
from src.core.base_llm import BaseLLM

load_dotenv()

class GeminiClient(BaseLLM):

    def __init__(self, model_name="gemini-2.5-flash"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")

        genai.configure(api_key=api_key)

        self.model = genai.GenerativeModel(model_name)

    def generate(self, prompt: str) -> str:
        response = self.model.generate_content(prompt)
        return response.text


if __name__ == "__main__":
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    for model in genai.list_models():
        print(model.name, model.supported_generation_methods)
