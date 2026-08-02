"""Azure AI Search helpers.

Wraps index creation, document upload and querying so the notebooks can focus on
retrieval concepts instead of SDK boilerplate. Results come back as the same
:class:`~ragcourse.search_local.SearchResult` objects the local engines produce,
so downstream code is identical in Azure mode and local mode.

Verified against azure-search-documents 11.6.0 and 12.0.0. Only the API surface
common to both is used.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

from .config import Settings, get_settings
from .search_local import SearchResult, _payload

DEFAULT_SEMANTIC_CONFIG = "rag-course-semantic"
DEFAULT_VECTOR_PROFILE = "rag-course-hnsw"
DEFAULT_ALGORITHM = "rag-course-hnsw-algo"
DEFAULT_VECTORIZER = "rag-course-vectorizer"


def get_credential(settings: Optional[Settings] = None):
    """API key credential when a key is set, otherwise Entra ID."""
    settings = settings or get_settings()
    if settings.search_api_key:
        from azure.core.credentials import AzureKeyCredential

        return AzureKeyCredential(settings.search_api_key)
    from azure.identity import DefaultAzureCredential

    return DefaultAzureCredential()


def get_index_client(settings: Optional[Settings] = None):
    from azure.search.documents.indexes import SearchIndexClient

    settings = settings or get_settings()
    return SearchIndexClient(endpoint=settings.search_endpoint, credential=get_credential(settings))


def get_search_client(index_name: Optional[str] = None, settings: Optional[Settings] = None):
    from azure.search.documents import SearchClient

    settings = settings or get_settings()
    return SearchClient(
        endpoint=settings.search_endpoint,
        index_name=index_name or settings.search_index_name,
        credential=get_credential(settings),
    )


# ----------------------------------------------------------------------
# Index definition
# ----------------------------------------------------------------------
def build_index_definition(
    index_name: str,
    dimensions: int = 1536,
    with_vectorizer: bool = False,
    settings: Optional[Settings] = None,
    m: int = 4,
    ef_construction: int = 400,
    ef_search: int = 500,
    metric: str = "cosine",
):
    """Build a SearchIndex with a vector field, semantic config and filterable metadata."""
    from azure.search.documents.indexes.models import (
        AzureOpenAIVectorizer,
        AzureOpenAIVectorizerParameters,
        HnswAlgorithmConfiguration,
        HnswParameters,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SemanticConfiguration,
        SemanticField,
        SemanticPrioritizedFields,
        SemanticSearch,
        VectorSearch,
        VectorSearchProfile,
    )

    settings = settings or get_settings()

    fields = [
        SearchField(name="chunk_id", type=SearchFieldDataType.String, key=True, filterable=True),
        SearchField(name="doc_id", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchField(name="title", type=SearchFieldDataType.String, searchable=True,
                    filterable=True, sortable=True, analyzer_name="en.microsoft"),
        SearchField(name="content", type=SearchFieldDataType.String, searchable=True,
                    analyzer_name="en.microsoft"),
        SearchField(name="service", type=SearchFieldDataType.String, filterable=True,
                    facetable=True, searchable=True),
        SearchField(name="url", type=SearchFieldDataType.String, filterable=False, retrievable=True),
        SearchField(name="position", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SearchField(name="token_count", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=dimensions,
            vector_search_profile_name=DEFAULT_VECTOR_PROFILE,
            # Vectors are not human readable and cost bandwidth to return.
            retrievable=False,
        ),
    ]

    profile_kwargs = dict(name=DEFAULT_VECTOR_PROFILE, algorithm_configuration_name=DEFAULT_ALGORITHM)
    vectorizers = None
    if with_vectorizer:
        profile_kwargs["vectorizer_name"] = DEFAULT_VECTORIZER
        vectorizers = [
            AzureOpenAIVectorizer(
                vectorizer_name=DEFAULT_VECTORIZER,
                parameters=AzureOpenAIVectorizerParameters(
                    resource_url=settings.openai_endpoint,
                    deployment_name=settings.embedding_deployment,
                    model_name=settings.embedding_deployment,
                    api_key=settings.openai_api_key,
                ),
            )
        ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name=DEFAULT_ALGORITHM,
                parameters=HnswParameters(
                    m=m, ef_construction=ef_construction, ef_search=ef_search, metric=metric
                ),
            )
        ],
        profiles=[VectorSearchProfile(**profile_kwargs)],
        vectorizers=vectorizers,
    )

    semantic_search = SemanticSearch(
        configurations=[
            SemanticConfiguration(
                name=DEFAULT_SEMANTIC_CONFIG,
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="title"),
                    content_fields=[SemanticField(field_name="content")],
                    keywords_fields=[SemanticField(field_name="service")],
                ),
            )
        ]
    )

    return SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic_search,
    )


def create_index(
    index_name: Optional[str] = None,
    dimensions: int = 1536,
    with_vectorizer: bool = False,
    recreate: bool = False,
    settings: Optional[Settings] = None,
    verbose: bool = True,
):
    """Create (or replace) the course index. Returns the created SearchIndex."""
    settings = settings or get_settings()
    index_name = index_name or settings.search_index_name
    client = get_index_client(settings)

    if recreate:
        try:
            client.delete_index(index_name)
            if verbose:
                print(f"Deleted existing index '{index_name}'.")
        except Exception:
            pass

    definition = build_index_definition(
        index_name, dimensions=dimensions, with_vectorizer=with_vectorizer, settings=settings
    )
    result = client.create_or_update_index(definition)
    if verbose:
        print(f"Index '{result.name}' ready with {len(result.fields)} fields ({dimensions}d vectors).")
    return result


def upload_chunks(
    chunks: Sequence,
    embedder=None,
    index_name: Optional[str] = None,
    settings: Optional[Settings] = None,
    batch_size: int = 100,
    verbose: bool = True,
) -> int:
    """Embed (unless the index vectorizes for you) and upload chunks. Returns count."""
    settings = settings or get_settings()
    client = get_search_client(index_name, settings)

    payloads = [_payload(c) for c in chunks]
    vectors = None
    if embedder is not None:
        texts = [f"{p.get('title', '')}\n{p.get('content', '')}" for p in payloads]
        if verbose:
            print(f"Embedding {len(texts)} chunks...")
        vectors = embedder.embed(texts)

    uploaded = 0
    for start in range(0, len(payloads), batch_size):
        batch = []
        for offset, payload in enumerate(payloads[start:start + batch_size]):
            doc = {
                "chunk_id": _sanitize_key(payload["chunk_id"]),
                "doc_id": payload.get("doc_id", ""),
                "title": payload.get("title", ""),
                "content": payload.get("content", ""),
                "service": payload.get("service", ""),
                "url": payload.get("url", ""),
                "position": int(payload.get("position", 0)),
                "token_count": int(payload.get("token_count", 0)),
            }
            if vectors is not None:
                doc["content_vector"] = vectors[start + offset].tolist()
            batch.append(doc)
        result = client.upload_documents(documents=batch)
        uploaded += sum(1 for r in result if r.succeeded)
        if verbose:
            print(f"  uploaded {uploaded}/{len(payloads)}")
    return uploaded


def _sanitize_key(key: str) -> str:
    """Document keys allow only letters, digits, underscore, dash and equals."""
    import re

    return re.sub(r"[^A-Za-z0-9_\-=]", "_", str(key))


# ----------------------------------------------------------------------
# Querying
# ----------------------------------------------------------------------
def search(
    query: str,
    mode: str = "hybrid",
    top_k: int = 10,
    k_nearest: int = 50,
    embedder=None,
    filter_expression: Optional[str] = None,
    index_name: Optional[str] = None,
    settings: Optional[Settings] = None,
    use_integrated_vectorization: bool = False,
    select: Optional[Sequence[str]] = None,
) -> List[SearchResult]:
    """Query Azure AI Search.

    ``mode`` is one of:
      * ``keyword``  - BM25 only
      * ``vector``   - pure nearest neighbour
      * ``hybrid``   - both, fused server-side with RRF
      * ``semantic`` - hybrid plus the semantic reranker (L2)
    """
    from azure.search.documents.models import QueryCaptionType, QueryType, VectorizableTextQuery, VectorizedQuery

    settings = settings or get_settings()
    client = get_search_client(index_name, settings)

    params = {
        "top": top_k,
        "select": list(select) if select else ["chunk_id", "doc_id", "title", "content", "service", "url"],
    }
    if filter_expression:
        params["filter"] = filter_expression

    if mode in ("vector", "hybrid", "semantic"):
        if use_integrated_vectorization:
            vector_query = VectorizableTextQuery(
                text=query, k_nearest_neighbors=k_nearest, fields="content_vector"
            )
        else:
            if embedder is None:
                raise ValueError("mode requires either an embedder or use_integrated_vectorization=True")
            vector = embedder.embed([query])[0].tolist()
            vector_query = VectorizedQuery(
                vector=vector, k_nearest_neighbors=k_nearest, fields="content_vector"
            )
        params["vector_queries"] = [vector_query]

    if mode in ("keyword", "hybrid", "semantic"):
        params["search_text"] = query
    else:
        params["search_text"] = None

    if mode == "semantic":
        params["query_type"] = QueryType.SEMANTIC
        params["semantic_configuration_name"] = DEFAULT_SEMANTIC_CONFIG
        params["query_caption"] = QueryCaptionType.EXTRACTIVE

    results = []
    for rank, item in enumerate(client.search(**params), start=1):
        reranker = item.get("@search.reranker_score")
        results.append(SearchResult(
            chunk_id=item.get("chunk_id", ""),
            score=float(reranker if reranker is not None else item.get("@search.score", 0.0)),
            content=item.get("content", ""),
            title=item.get("title", ""),
            service=item.get("service", ""),
            url=item.get("url", ""),
            doc_id=item.get("doc_id", ""),
            rank=rank,
            source=f"azure-{mode}",
            components={
                "search_score": item.get("@search.score", 0.0),
                **({"reranker_score": reranker} if reranker is not None else {}),
            },
        ))
    return results


def index_exists(index_name: Optional[str] = None, settings: Optional[Settings] = None) -> bool:
    settings = settings or get_settings()
    try:
        get_index_client(settings).get_index(index_name or settings.search_index_name)
        return True
    except Exception:
        return False


def document_count(index_name: Optional[str] = None, settings: Optional[Settings] = None) -> int:
    try:
        return get_search_client(index_name, settings).get_document_count()
    except Exception:
        return 0
