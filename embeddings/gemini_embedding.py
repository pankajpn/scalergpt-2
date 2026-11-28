
import os
import sys
from google import genai
from chromadb import EmbeddingFunction


class GeminiEmbeddingFunction(EmbeddingFunction):


    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY", "").strip()

        if not api_key or api_key.startswith("sk-paste"):
            raise ValueError(
                "GEMINI_API_KEY is missing. Configure it in your .env file."
            )


        self.client = genai.Client(
            api_key=api_key
        )

    def __call__(self, input):
        response = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=input,
            config={
                "task_type": "RETRIEVAL_DOCUMENT",
                "output_dimensionality": 768
            }
        )

        return [item.values for item in response.embeddings]

    def embed_query(self, query):
        response = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=query,
            config={
                "task_type": "RETRIEVAL_QUERY",
                "output_dimensionality": 768
            }
        )

        return response.embeddings[0].values
