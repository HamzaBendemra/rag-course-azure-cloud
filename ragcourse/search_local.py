"""Local retrieval engines.

These mirror what Azure AI Search does, in a few hundred readable lines:

* :class:`BM25Index`     - lexical retrieval over an inverted index.
* :class:`VectorIndex`   - exact nearest-neighbour retrieval over embeddings.
* :class:`HybridIndex`   - both of the above, fused with reciprocal rank fusion.

Every notebook can therefore run its retrieval experiments with no Azure
resources, and the Azure-backed labs use the same ``SearchResult`` shape so the
downstream code is identical.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")

ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has",
    "have", "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "this", "these", "those", "they", "their",
}


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Lowercase, split on non-alphanumerics, optionally drop stopwords.

    This is a deliberately simple analyzer. Azure AI Search's language analyzers
    additionally do lemmatization and decompounding - Module 2 shows what that
    changes.
    """
    tokens = TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS]
    return tokens


@dataclass
class SearchResult:
    """One retrieved item. Shared by the local engines and the Azure wrappers."""

    chunk_id: str
    score: float
    content: str = ""
    title: str = ""
    service: str = ""
    url: str = ""
    doc_id: str = ""
    rank: int = 0
    source: str = ""            # which retrieval arm produced this
    components: Dict[str, float] = field(default_factory=dict)

    def snippet(self, width: int = 160) -> str:
        text = " ".join(self.content.split())
        return text[:width] + ("..." if len(text) > width else "")


def _payload(chunk) -> dict:
    """Accept either a Chunk dataclass or a plain dict."""
    if hasattr(chunk, "to_dict"):
        return chunk.to_dict()
    return dict(chunk)


class BM25Index:
    """Okapi BM25 over an in-memory inverted index.

    Parameters
    ----------
    k1: term-frequency saturation. Higher = repeated terms keep counting.
    b:  length normalization strength. 0 = ignore length, 1 = full normalization.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, tokenizer: Optional[Callable] = None):
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer or tokenize
        self.chunks: List[dict] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_len: List[int] = []
        self.avg_doc_len: float = 0.0
        self.postings: Dict[str, Dict[int, int]] = defaultdict(dict)  # term -> {doc_idx: tf}
        self.doc_freq: Dict[str, int] = defaultdict(int)
        self.n_docs: int = 0

    def add(self, chunks: Sequence) -> "BM25Index":
        for chunk in chunks:
            payload = _payload(chunk)
            idx = len(self.chunks)
            self.chunks.append(payload)
            text = f"{payload.get('title', '')} {payload.get('content', '')}"
            tokens = self.tokenizer(text)
            self.doc_tokens.append(tokens)
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term][idx] = tf
                self.doc_freq[term] += 1
        self.n_docs = len(self.chunks)
        self.avg_doc_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        return self

    def idf(self, term: str) -> float:
        """Lucene/BM25 probabilistic IDF with the +1 that keeps it non-negative."""
        df = self.doc_freq.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score_terms(self, query: str) -> Dict[int, float]:
        scores: Dict[int, float] = defaultdict(float)
        for term in self.tokenizer(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_idx, tf in postings.items():
                norm = 1 - self.b + self.b * (self.doc_len[doc_idx] / (self.avg_doc_len or 1))
                scores[doc_idx] += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * norm)
        return scores

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        scores = self.score_terms(query)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        results = []
        for rank, (doc_idx, score) in enumerate(ranked, start=1):
            payload = self.chunks[doc_idx]
            results.append(SearchResult(
                chunk_id=payload.get("chunk_id", str(doc_idx)),
                score=float(score),
                content=payload.get("content", ""),
                title=payload.get("title", ""),
                service=payload.get("service", ""),
                url=payload.get("url", ""),
                doc_id=payload.get("doc_id", ""),
                rank=rank,
                source="bm25",
            ))
        return results

    def explain(self, query: str, chunk_id: str) -> List[dict]:
        """Per-term contribution breakdown for one document. Used in Module 2."""
        try:
            doc_idx = next(i for i, c in enumerate(self.chunks) if c.get("chunk_id") == chunk_id)
        except StopIteration:
            return []
        rows = []
        for term in self.tokenizer(query):
            tf = self.postings.get(term, {}).get(doc_idx, 0)
            idf = self.idf(term)
            norm = 1 - self.b + self.b * (self.doc_len[doc_idx] / (self.avg_doc_len or 1))
            contrib = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * norm) if tf else 0.0
            rows.append({
                "term": term, "tf": tf, "df": self.doc_freq.get(term, 0),
                "idf": round(idf, 4), "contribution": round(contrib, 4),
            })
        return sorted(rows, key=lambda r: -r["contribution"])


class VectorIndex:
    """Exact nearest-neighbour search over a matrix of normalized embeddings."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: List[dict] = []
        self.matrix: Optional[np.ndarray] = None

    def add(self, chunks: Sequence, batch_size: int = 64, verbose: bool = False) -> "VectorIndex":
        payloads = [_payload(c) for c in chunks]
        texts = [f"{p.get('title', '')}\n{p.get('content', '')}" for p in payloads]
        vectors = []
        for start in range(0, len(texts), batch_size):
            vectors.append(self.embedder.embed(texts[start:start + batch_size]))
            if verbose:
                print(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)}")
        new_matrix = np.vstack(vectors) if vectors else np.zeros((0, 1), dtype=np.float32)
        self.matrix = new_matrix if self.matrix is None else np.vstack([self.matrix, new_matrix])
        self.chunks.extend(payloads)
        return self

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        if self.matrix is None or not len(self.chunks):
            return []
        q = self.embedder.embed([query])[0]
        sims = self.matrix @ q  # rows are unit vectors, so this is cosine
        top_k = min(top_k, len(sims))
        top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        results = []
        for rank, i in enumerate(top_idx, start=1):
            payload = self.chunks[int(i)]
            results.append(SearchResult(
                chunk_id=payload.get("chunk_id", str(i)),
                score=float(sims[int(i)]),
                content=payload.get("content", ""),
                title=payload.get("title", ""),
                service=payload.get("service", ""),
                url=payload.get("url", ""),
                doc_id=payload.get("doc_id", ""),
                rank=rank,
                source="vector",
            ))
        return results


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[SearchResult]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
    top_k: int = 10,
) -> List[SearchResult]:
    """Fuse ranked lists by rank position only.

    score(d) = sum over lists of  weight_i / (k + rank_of_d_in_list_i)

    Raw scores are discarded on purpose: BM25 scores and cosine similarities are
    on incomparable scales, but ranks always compare cleanly.
    """
    weights = list(weights) if weights else [1.0] * len(result_lists)
    fused: Dict[str, float] = defaultdict(float)
    components: Dict[str, Dict[str, float]] = defaultdict(dict)
    lookup: Dict[str, SearchResult] = {}

    for list_idx, (results, weight) in enumerate(zip(result_lists, weights)):
        for result in results:
            contribution = weight / (k + result.rank)
            fused[result.chunk_id] += contribution
            label = result.source or f"list{list_idx}"
            components[result.chunk_id][f"{label}_rank"] = result.rank
            components[result.chunk_id][f"{label}_rrf"] = round(contribution, 6)
            lookup.setdefault(result.chunk_id, result)

    ordered = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
    out = []
    for rank, (chunk_id, score) in enumerate(ordered, start=1):
        base = lookup[chunk_id]
        out.append(SearchResult(
            chunk_id=chunk_id, score=float(score), content=base.content,
            title=base.title, service=base.service, url=base.url,
            doc_id=base.doc_id, rank=rank, source="hybrid-rrf",
            components=components[chunk_id],
        ))
    return out


class HybridIndex:
    """BM25 + vector retrieval fused with RRF, with optional metadata filtering."""

    def __init__(self, embedder, k1: float = 1.2, b: float = 0.75, rrf_k: int = 60):
        self.bm25 = BM25Index(k1=k1, b=b)
        self.vector = VectorIndex(embedder)
        self.rrf_k = rrf_k

    def add(self, chunks: Sequence, verbose: bool = False) -> "HybridIndex":
        self.bm25.add(chunks)
        self.vector.add(chunks, verbose=verbose)
        return self

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidates: int = 50,
        weights: Optional[Sequence[float]] = None,
        filter_fn: Optional[Callable[[SearchResult], bool]] = None,
        mode: str = "hybrid",
    ) -> List[SearchResult]:
        """``mode`` is one of 'bm25', 'vector', 'hybrid'."""
        if mode == "bm25":
            results = self.bm25.search(query, top_k=candidates)
        elif mode == "vector":
            results = self.vector.search(query, top_k=candidates)
        elif mode == "hybrid":
            results = reciprocal_rank_fusion(
                [self.bm25.search(query, top_k=candidates),
                 self.vector.search(query, top_k=candidates)],
                k=self.rrf_k, weights=weights, top_k=candidates,
            )
        else:
            raise ValueError(f"unknown mode: {mode!r}")

        if filter_fn:
            results = [r for r in results if filter_fn(r)]
        results = results[:top_k]
        for rank, r in enumerate(results, start=1):
            r.rank = rank
        return results
