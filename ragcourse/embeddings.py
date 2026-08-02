"""Embedding backends.

Two implementations share one interface:

* :class:`AzureOpenAIEmbedder` - real Azure OpenAI embeddings, with an on-disk
  cache so re-running a notebook does not re-bill you for the same text.
* :class:`LocalLSAEmbedder` - a TF-IDF + truncated SVD (latent semantic analysis)
  embedder. LSA is the classical ancestor of neural embeddings: it is genuinely
  semantic, it needs no network, and it is weak enough to make the improvement
  from real embeddings obvious when you switch modes.

Both return L2-normalized float32 arrays, so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .config import DATA_DIR, Settings, get_settings


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, leaving all-zero rows alone."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class BaseEmbedder:
    """Interface shared by every embedder in this course."""

    name: str = "base"
    dimensions: int = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def fit(self, texts: Sequence[str]) -> "BaseEmbedder":  # no-op for API models
        return self


# ----------------------------------------------------------------------
# Azure OpenAI
# ----------------------------------------------------------------------
class AzureOpenAIEmbedder(BaseEmbedder):
    """Embeddings from an Azure OpenAI deployment, with a disk cache."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        batch_size: int = 64,
        use_cache: bool = True,
        cache_dir: Optional[Path] = None,
    ):
        from openai import AzureOpenAI

        self.settings = settings or get_settings()
        self.deployment = self.settings.embedding_deployment
        self.dimensions = self.settings.embedding_dimensions
        self.name = f"azure:{self.deployment}"
        self.batch_size = batch_size
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else DATA_DIR / "embedding_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_file = self.cache_dir / f"{self.deployment}_{self.dimensions}.json"
        self._cache = {}
        if self.use_cache and self._cache_file.exists():
            try:
                self._cache = json.loads(self._cache_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._cache = {}

        kwargs = dict(
            azure_endpoint=self.settings.openai_endpoint,
            api_version=self.settings.openai_api_version,
        )
        if self.settings.uses_entra_id:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            kwargs["azure_ad_token_provider"] = get_bearer_token_provider(
                DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
            )
        else:
            kwargs["api_key"] = self.settings.openai_api_key
        self.client = AzureOpenAI(**kwargs)

        # Counters so notebooks can show what a run actually cost.
        self.api_calls = 0
        self.tokens_used = 0
        self.cache_hits = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    def _save_cache(self) -> None:
        if self.use_cache:
            self._cache_file.write_text(json.dumps(self._cache), encoding="utf-8")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        vectors: List[Optional[List[float]]] = [None] * len(texts)
        pending: List[int] = []

        for i, text in enumerate(texts):
            cached = self._cache.get(self._key(text)) if self.use_cache else None
            if cached is not None:
                vectors[i] = cached
                self.cache_hits += 1
            else:
                pending.append(i)

        for start in range(0, len(pending), self.batch_size):
            batch_idx = pending[start:start + self.batch_size]
            batch = [texts[i] or " " for i in batch_idx]
            kwargs = {"model": self.deployment, "input": batch}
            # Only version-3 models accept an explicit dimensions parameter.
            if "text-embedding-3" in self.deployment or self.dimensions not in (1536,):
                kwargs["dimensions"] = self.dimensions
            try:
                resp = self.client.embeddings.create(**kwargs)
            except Exception:
                kwargs.pop("dimensions", None)
                resp = self.client.embeddings.create(**kwargs)
            self.api_calls += 1
            if getattr(resp, "usage", None):
                self.tokens_used += resp.usage.total_tokens
            for slot, item in zip(batch_idx, resp.data):
                vectors[slot] = item.embedding
                if self.use_cache:
                    self._cache[self._key(texts[slot])] = item.embedding

        self._save_cache()
        return l2_normalize(np.array(vectors, dtype=np.float32))


# ----------------------------------------------------------------------
# Local fallback
# ----------------------------------------------------------------------
class LocalLSAEmbedder(BaseEmbedder):
    """TF-IDF + truncated SVD embeddings. Must be fitted on the corpus first."""

    def __init__(self, dimensions: int = 256, random_state: int = 0):
        self.dimensions = dimensions
        self.random_state = random_state
        self.name = f"local-lsa:{dimensions}d"
        self._vectorizer = None
        self._svd = None
        self.api_calls = 0
        self.tokens_used = 0
        self.cache_hits = 0

    def fit(self, texts: Sequence[str]) -> "LocalLSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = [t for t in texts if t and t.strip()]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            sublinear_tf=True,
            min_df=1,
            ngram_range=(1, 2),
            max_features=60000,
        )
        tfidf = self._vectorizer.fit_transform(texts)
        # SVD components cannot exceed min(n_samples, n_features) - 1.
        n_components = min(self.dimensions, min(tfidf.shape) - 1)
        n_components = max(2, n_components)
        self._svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        self._svd.fit(tfidf)
        self.dimensions = n_components
        self.name = f"local-lsa:{n_components}d"
        return self

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if self._vectorizer is None or self._svd is None:
            raise RuntimeError(
                "LocalLSAEmbedder must be fitted before use: embedder.fit(corpus_texts)"
            )
        tfidf = self._vectorizer.transform(list(texts))
        return l2_normalize(self._svd.transform(tfidf))

    @property
    def explained_variance(self) -> float:
        if self._svd is None:
            return 0.0
        return float(self._svd.explained_variance_ratio_.sum())


def get_embedder(
    settings: Optional[Settings] = None,
    corpus_texts: Optional[Sequence[str]] = None,
    local_dimensions: int = 128,
    verbose: bool = True,
) -> BaseEmbedder:
    """Return the best available embedder, fitting the local one if needed."""
    settings = settings or get_settings()
    if settings.has_azure_openai:
        try:
            embedder = AzureOpenAIEmbedder(settings)
            if verbose:
                print(f"Embedder: Azure OpenAI '{embedder.deployment}' ({embedder.dimensions}d)")
            return embedder
        except Exception as exc:
            if verbose:
                print(f"Azure OpenAI embedder unavailable ({type(exc).__name__}); falling back to local.")

    embedder = LocalLSAEmbedder(dimensions=local_dimensions)
    if corpus_texts:
        embedder.fit(corpus_texts)
        if verbose:
            print(
                f"Embedder: local LSA ({embedder.dimensions}d, "
                f"{embedder.explained_variance:.1%} variance explained)"
            )
    elif verbose:
        print("Embedder: local LSA (unfitted - call .fit(corpus_texts))")
    return embedder


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of ``a`` and every row of ``b``."""
    return l2_normalize(a) @ l2_normalize(b).T
