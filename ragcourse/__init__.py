"""Shared helpers for the Retrieval Augmented Generation course.

Import what you need directly::

    from ragcourse import get_settings, load_chunks, get_embedder, get_llm
    from ragcourse.search_local import HybridIndex
    from ragcourse.metrics import evaluate_run

Every component works with or without Azure credentials. See
``setup/00_environment_setup.ipynb``.
"""

from .config import DATA_DIR, REPO_ROOT, Settings, get_settings
from .corpus import (
    Chunk,
    Document,
    GOLD_QUERIES,
    GoldQuery,
    build_qrels,
    chunk_documents,
    describe_qrels,
    load_chunks,
    load_documents,
)
from .embeddings import (
    AzureOpenAIEmbedder,
    LocalLSAEmbedder,
    cosine_similarity_matrix,
    get_embedder,
    l2_normalize,
)
from .grading import Grader
from .llm import AzureOpenAIChat, LLMResponse, LocalExtractiveLLM, get_llm
from .metrics import (
    compare_runs,
    evaluate_run,
    ndcg_at_k,
    per_query_table,
    precision_at_k,
    print_table,
    recall_at_k,
    reciprocal_rank,
)
from .rag import (
    GROUNDED_SYSTEM_PROMPT,
    RAGAnswer,
    RAGPipeline,
    build_user_message,
    format_context,
    make_azure_retriever,
    make_local_retriever,
)
from .search_local import (
    BM25Index,
    HybridIndex,
    SearchResult,
    VectorIndex,
    reciprocal_rank_fusion,
    tokenize,
)

__version__ = "1.0.0"

__all__ = [
    "DATA_DIR", "REPO_ROOT", "Settings", "get_settings",
    "Chunk", "Document", "GoldQuery", "GOLD_QUERIES",
    "load_documents", "load_chunks", "chunk_documents", "build_qrels", "describe_qrels",
    "AzureOpenAIEmbedder", "LocalLSAEmbedder", "get_embedder",
    "l2_normalize", "cosine_similarity_matrix",
    "AzureOpenAIChat", "LocalExtractiveLLM", "LLMResponse", "get_llm",
    "BM25Index", "VectorIndex", "HybridIndex", "SearchResult",
    "reciprocal_rank_fusion", "tokenize",
    "recall_at_k", "precision_at_k", "ndcg_at_k", "reciprocal_rank",
    "evaluate_run", "per_query_table", "compare_runs", "print_table",
    "RAGPipeline", "RAGAnswer", "GROUNDED_SYSTEM_PROMPT",
    "format_context", "build_user_message",
    "make_local_retriever", "make_azure_retriever",
    "Grader",
]


def environment_report() -> None:
    """Print the current capability summary. Every notebook starts with this."""
    print(get_settings(refresh=True).summary())
