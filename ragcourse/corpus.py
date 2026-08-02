"""Course corpus: a small technical-documentation collection about Azure AI.

Loading strategy (in order):

1. Return the on-disk cache in ``data/corpus.json`` if present.
2. Download a pinned set of Markdown articles from the public
   ``MicrosoftDocs/azure-ai-docs`` repository and cache them.
3. Fall back to the bundled corpus in ``fallback_corpus.py`` so the notebooks
   still run with no network access at all.

The documents are real technical prose, which matters: keyword search, semantic
search and chunking all behave very differently on real docs than on toy
sentences.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .config import DATA_DIR

# The corpus is pinned to a commit, not to a branch. Retrieval scores, chunk
# counts and every number the labs print depend on the exact bytes of these
# articles, and the docs repository changes daily. To refresh: bump the SHA,
# run `python -m ragcourse.corpus --refresh`, and re-run the test suite to see
# what moved.
CORPUS_COMMIT = "93ed0d04725c089146b8f79789da690299dbc212"  # 2026-07-31
GITHUB_RAW = (
    f"https://raw.githubusercontent.com/MicrosoftDocs/azure-ai-docs/{CORPUS_COMMIT}/articles"
)

# (relative path in the docs repo, service label)
#
# All Azure AI Search articles below were verified to return substantial prose.
# The Azure OpenAI articles in this repo are INCLUDE-transclusion stubs (a few
# hundred bytes that reference ../includes/*.md), so they are not downloadable as
# readable text. The Azure OpenAI side of the corpus therefore always comes from
# the bundled documents in fallback_corpus.py - see load_documents().
PINNED_ARTICLES: Sequence[tuple] = [
    ("search/search-what-is-azure-search.md", "Azure AI Search"),
    ("search/search-lucene-query-architecture.md", "Azure AI Search"),
    ("search/index-similarity-and-scoring.md", "Azure AI Search"),
    ("search/vector-search-overview.md", "Azure AI Search"),
    ("search/vector-search-ranking.md", "Azure AI Search"),
    ("search/hybrid-search-overview.md", "Azure AI Search"),
    ("search/hybrid-search-ranking.md", "Azure AI Search"),
    ("search/semantic-search-overview.md", "Azure AI Search"),
    ("search/vector-search-how-to-create-index.md", "Azure AI Search"),
    ("search/vector-search-how-to-query.md", "Azure AI Search"),
    ("search/vector-search-integrated-vectorization.md", "Azure AI Search"),
    ("search/vector-search-how-to-chunk-documents.md", "Azure AI Search"),
    ("search/vector-search-how-to-quantization.md", "Azure AI Search"),
    ("search/vector-search-how-to-truncate-dimensions.md", "Azure AI Search"),
    ("search/vector-search-filters.md", "Azure AI Search"),
    ("search/search-filters.md", "Azure AI Search"),
    ("search/search-capacity-planning.md", "Azure AI Search"),
    ("search/search-performance-tips.md", "Azure AI Search"),
    ("search/search-security-rbac.md", "Azure AI Search"),
    ("search/search-security-trimming-for-azure-search.md", "Azure AI Search"),
]

# Documents from the bundled corpus that are always merged in, because their
# online counterparts are transclusion stubs.
BUNDLED_SUPPLEMENT_IDS = {
    "openai-embeddings",
    "openai-models",
    "openai-prompt-engineering",
    "openai-content-filter",
    "openai-quota",
}

_MIN_ACCEPTABLE_DOCS = 8


@dataclass
class Document:
    """One source document, before chunking."""

    doc_id: str
    title: str
    content: str
    service: str
    url: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Chunk:
    """One retrievable unit, after chunking."""

    chunk_id: str
    doc_id: str
    title: str
    content: str
    service: str
    url: str = ""
    position: int = 0
    token_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------
# Markdown cleanup
# ----------------------------------------------------------------------
_FRONTMATTER = re.compile(r"^---\n.*?\n---\n", re.DOTALL)
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# Transclusions are written `[!INCLUDE [name](../includes/file.md)]`. Matching
# only up to the first `]` stops inside the nested link and leaves the trailing
# `(../includes/file.md)]` behind, which then survives into retrieved passages
# and into prompts. Consume the whole construct; keep the bare form as a
# fallback for the handful of articles that omit the link.
_INCLUDE = re.compile(r"\[!INCLUDE\s*\[[^\]]*\]\([^)]*\)\s*\]|\[!INCLUDE[^\]]*\]")
_ALERT = re.compile(r">\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]")
_MULTI_BLANK = re.compile(r"\n{3,}")


def clean_markdown(raw: str) -> tuple:
    """Strip Markdown scaffolding. Returns (title, plain_text)."""
    title = ""
    raw = raw.lstrip("﻿")  # some articles are saved with a UTF-8 BOM
    fm = _FRONTMATTER.match(raw)
    if fm:
        for line in fm.group(0).splitlines():
            if line.startswith("title:"):
                title = line.split(":", 1)[1].strip().strip('"').strip("'")
                # Docs titles are often "Real Title - Service Name"
                title = title.split(" - ")[0].strip()
                break
        raw = raw[fm.end():]

    text = _HTML_COMMENT.sub("", raw)
    text = _CODE_FENCE.sub("\n", text)
    text = _MD_IMAGE.sub("", text)
    text = _INCLUDE.sub("", text)
    text = _ALERT.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)  # heading markers
    text = re.sub(r"[*_`]{1,3}", "", text)                       # emphasis
    text = re.sub(r"^\s*[-+*]\s+", "", text, flags=re.MULTILINE)  # bullets
    text = re.sub(r"^\s*\|.*\|\s*$", "", text, flags=re.MULTILINE)  # tables
    text = _MULTI_BLANK.sub("\n\n", text)

    if not title:
        for line in text.splitlines():
            if line.strip():
                title = line.strip()[:80]
                break
    return title or "Untitled", text.strip()


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def _cache_path(data_dir: Path) -> Path:
    return data_dir / "corpus.json"


def _download_articles(verbose: bool = True) -> List[Document]:
    try:
        import requests
    except ImportError:
        if verbose:
            print("  requests not installed - skipping download.")
        return []

    docs: List[Document] = []
    for rel_path, service in PINNED_ARTICLES:
        url = f"{GITHUB_RAW}/{rel_path}"
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                if verbose:
                    print(f"  [skip {resp.status_code}] {rel_path}")
                continue
            title, text = clean_markdown(resp.text)
            if len(text) < 500:  # redirect stubs and near-empty pages
                continue
            docs.append(
                Document(
                    doc_id=rel_path.replace("/", "__").removesuffix(".md"),
                    title=title,
                    content=text,
                    service=service,
                    url=f"https://learn.microsoft.com/azure/{rel_path.removesuffix('.md')}",
                )
            )
            if verbose:
                print(f"  [ok] {title}")
        except Exception as exc:  # network flakiness must never break a lesson
            if verbose:
                print(f"  [error] {rel_path}: {type(exc).__name__}")
    return docs


def load_documents(
    force_download: bool = False,
    allow_download: bool = True,
    verbose: bool = True,
    data_dir: Optional[Path] = None,
) -> List[Document]:
    """Load the course corpus as a list of :class:`Document`."""
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(data_dir)

    if cache.exists() and not force_download:
        payload = json.loads(cache.read_text(encoding="utf-8"))
        docs = [Document(**d) for d in payload["documents"]]
        if verbose:
            print(f"Loaded {len(docs)} documents from cache ({cache.relative_to(data_dir.parent)}).")
        return docs

    from .fallback_corpus import build_fallback_documents

    bundled = build_fallback_documents()

    docs: List[Document] = []
    if allow_download:
        if verbose:
            print("Downloading Azure AI Search documentation from GitHub...")
        docs = _download_articles(verbose=verbose)

    if len(docs) >= _MIN_ACCEPTABLE_DOCS:
        # Real Search docs + the bundled Azure OpenAI documents.
        supplement = [d for d in bundled if d.doc_id in BUNDLED_SUPPLEMENT_IDS]
        docs = docs + supplement
        source = "download+bundled"
        if verbose:
            print(f"Added {len(supplement)} bundled Azure OpenAI documents.")
    else:
        if verbose:
            print(
                f"Only {len(docs)} article(s) downloaded - using the bundled offline corpus instead."
            )
        docs = bundled
        source = "bundled"

    cache.write_text(
        json.dumps(
            {
                "source": source,
                "commit": CORPUS_COMMIT if source.startswith("download") else "",
                "documents": [d.to_dict() for d in docs],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    if verbose:
        print(f"Cached {len(docs)} documents to {cache}.")
    return docs


# ----------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------
def approx_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) that never needs a network call."""
    return max(1, len(text) // 4)


def chunk_documents(
    documents: Iterable[Document],
    max_tokens: int = 220,
    overlap_tokens: int = 40,
) -> List[Chunk]:
    """Split documents into overlapping, paragraph-aligned chunks.

    Module 3 explores chunking strategies properly. This is the sensible default
    that earlier modules build on.
    """
    chunks: List[Chunk] = []
    for doc in documents:
        paragraphs = [p.strip() for p in doc.content.split("\n\n") if p.strip()]
        buffer: List[str] = []
        buffer_tokens = 0
        position = 0

        def flush() -> None:
            nonlocal buffer, buffer_tokens, position
            if not buffer:
                return
            text = "\n\n".join(buffer).strip()
            if len(text) > 40:  # drop scraps
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::{position}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        content=text,
                        service=doc.service,
                        url=doc.url,
                        position=position,
                        token_count=approx_tokens(text),
                    )
                )
                position += 1
            # Carry the tail forward so context survives the boundary.
            carry: List[str] = []
            carry_tokens = 0
            for para in reversed(buffer):
                t = approx_tokens(para)
                if carry_tokens + t > overlap_tokens:
                    break
                carry.insert(0, para)
                carry_tokens += t
            buffer = carry
            buffer_tokens = carry_tokens

        for para in paragraphs:
            para_tokens = approx_tokens(para)
            if buffer_tokens + para_tokens > max_tokens and buffer:
                flush()
            # A single oversized paragraph gets hard-split on sentences.
            if para_tokens > max_tokens:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                for sent in sentences:
                    st = approx_tokens(sent)
                    if buffer_tokens + st > max_tokens and buffer:
                        flush()
                    buffer.append(sent)
                    buffer_tokens += st
            else:
                buffer.append(para)
                buffer_tokens += para_tokens
        buffer_tokens = buffer_tokens  # keep linters quiet
        if buffer:
            text = "\n\n".join(buffer).strip()
            if len(text) > 40:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::{position}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        content=text,
                        service=doc.service,
                        url=doc.url,
                        position=position,
                        token_count=approx_tokens(text),
                    )
                )
    return chunks


def load_chunks(
    max_tokens: int = 220,
    overlap_tokens: int = 40,
    verbose: bool = True,
    **kwargs,
) -> List[Chunk]:
    """Convenience: load documents and chunk them in one call."""
    docs = load_documents(verbose=verbose, **kwargs)
    chunks = chunk_documents(docs, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    if verbose:
        print(f"Produced {len(chunks)} chunks from {len(docs)} documents.")
    return chunks


# ----------------------------------------------------------------------
# Evaluation queries
# ----------------------------------------------------------------------
@dataclass
class GoldQuery:
    """An evaluation query with a *heuristic* relevance rule.

    We do not hand-label thousands of chunks. Instead each query carries terms
    that a genuinely relevant chunk should contain. Module 2 discusses why these
    are "silver" labels and what that costs you; Module 5 replaces them with an
    LLM judge.
    """

    query_id: str
    text: str
    must_include: List[str] = field(default_factory=list)
    should_include: List[str] = field(default_factory=list)
    service: Optional[str] = None

    def grade(self, chunk: Chunk) -> int:
        """Graded relevance in {0, 1, 2}.

        The rule is conjunctive: a chunk must contain *every* ``must_include``
        term before it can be relevant at all, and the number of matching
        ``should_include`` terms decides whether it is partially (1) or highly
        (2) relevant. An earlier disjunctive version marked over half the corpus
        relevant for broad queries, which made recall@10 mathematically
        meaningless - a good reminder to sanity-check label counts before
        trusting any evaluation number.
        """
        blob = f"{chunk.title}\n{chunk.content}".lower()
        if self.service and chunk.service != self.service:
            return 0
        if not self.must_include or not all(t.lower() in blob for t in self.must_include):
            return 0
        supporting = sum(1 for t in self.should_include if t.lower() in blob)
        if supporting >= 2:
            return 2
        if supporting == 1:
            return 1
        return 0


GOLD_QUERIES: List[GoldQuery] = [
    GoldQuery("q1", "How does hybrid search combine keyword and vector results?",
              ["hybrid"], ["reciprocal rank fusion", "rrf", "fusion"]),
    GoldQuery("q2", "What is reciprocal rank fusion and how is the score calculated?",
              ["reciprocal rank fusion"], ["rrf", "rank", "fusion"]),
    GoldQuery("q3", "How do I create a vector index with HNSW?",
              ["hnsw"], ["vector index", "algorithm", "vector search"]),
    GoldQuery("q4", "What similarity metrics are supported for vector search?",
              ["cosine"], ["euclidean", "dotproduct", "similarity metric"]),
    GoldQuery("q5", "How does semantic ranking improve relevance?",
              ["semantic rank"], ["semantic", "reranking", "l2"]),
    GoldQuery("q6", "How do I filter search results by a metadata field?",
              ["filter"], ["odata", "filterable", "facet"]),
    GoldQuery("q7", "What is integrated vectorization at query time?",
              ["integrated vectorization"], ["vectorizer", "embedding", "query time"]),
    GoldQuery("q8", "How is BM25 scoring used to rank full text search results?",
              ["bm25"], ["scoring", "relevance", "term frequency"]),
    GoldQuery("q9", "What are embeddings and how do they represent meaning?",
              ["embedding", "vector"], ["semantic", "meaning", "similarity", "model"]),
    GoldQuery("q10", "How should I write prompts to reduce hallucination?",
              ["prompt"], ["instruction", "grounding", "system message"]),
    GoldQuery("q11", "How do I control access and secure my search service?",
              ["security"], ["role", "authentication", "encryption", "rbac"]),
    GoldQuery("q12", "How do I plan capacity and scale replicas and partitions?",
              ["partition"], ["replica", "capacity", "scale"]),
    GoldQuery("q13", "What causes slow query performance and how do I fix it?",
              ["performance"], ["latency", "slow", "throughput", "optimi"]),
    GoldQuery("q14", "Which embedding model dimensions are available?",
              ["dimension"], ["text-embedding", "embedding model"]),
    GoldQuery("q15", "How do quotas and rate limits work for model deployments?",
              ["quota"], ["rate limit", "tokens per minute", "tpm"]),
]


def build_qrels(chunks: Sequence[Chunk], queries: Sequence[GoldQuery] = None) -> Dict[str, Dict[str, int]]:
    """Materialise relevance judgments: ``{query_id: {chunk_id: grade}}``."""
    queries = queries or GOLD_QUERIES
    qrels: Dict[str, Dict[str, int]] = {}
    for q in queries:
        graded = {c.chunk_id: q.grade(c) for c in chunks}
        qrels[q.query_id] = {cid: g for cid, g in graded.items() if g > 0}
    return qrels


def describe_qrels(qrels: Dict[str, Dict[str, int]], queries: Sequence[GoldQuery] = None) -> str:
    queries = queries or GOLD_QUERIES
    by_id = {q.query_id: q for q in queries}
    rows = ["query_id  n_relevant  query", "-" * 70]
    for qid, judgments in qrels.items():
        rows.append(f"{qid:<9} {len(judgments):>10}  {by_id[qid].text[:44]}")
    return "\n".join(rows)


def _refresh_cache() -> int:
    """Re-download the pinned articles and rewrite ``data/corpus.json``.

        python -m ragcourse.corpus --refresh

    Run this after bumping ``CORPUS_COMMIT``, then run the test suite: the
    corpus is an input to nearly every number the labs print, so a refresh is
    a content change, not a housekeeping one.
    """
    docs = load_documents(force_download=True, verbose=True)
    chunks = chunk_documents(docs)
    qrels = build_qrels(chunks)
    print(f"\n{len(docs)} documents -> {len(chunks)} chunks at commit {CORPUS_COMMIT[:12]}")
    print(describe_qrels(qrels))
    empty = [qid for qid, judgments in qrels.items() if not judgments]
    if empty:
        print(f"\nWARNING: gold queries with no relevant chunk: {empty}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--refresh" in sys.argv:
        sys.exit(_refresh_cache())
    print(__doc__)
