from typing import List

import numpy as np

from src.config import settings


class TfidfEmbedder:
    """Instant, offline, no model download. Fine for a demo on one document."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
        self.fitted = False

    def fit_encode(self, texts: List[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts)
        self.fitted = True
        return np.asarray(matrix.todense(), dtype="float32")

    def encode_one(self, text: str) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Index a document before asking a question.")
        return np.asarray(self.vectorizer.transform([text]).todense(), dtype="float32")[0]


class OpenAIEmbedder:
    """Swap to this for real semantic search. Needs an API key."""

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = model

    def fit_encode(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return np.asarray([d.embedding for d in response.data], dtype="float32")

    def encode_one(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=[text])
        return np.asarray(response.data[0].embedding, dtype="float32")


def get_embedder():
    if settings.embedder == "openai":
        return OpenAIEmbedder()
    return TfidfEmbedder()
