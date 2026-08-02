"""Unit tests for the shared package.

These cover the algorithms the notebooks teach and the invariants the course
content depends on. Everything is deterministic and offline: a failure here
means a lab's printed numbers have moved.
"""

from __future__ import annotations

import math

import pytest

from ragcourse.config import Settings, _clean
from ragcourse.corpus import (
    GOLD_QUERIES,
    Chunk,
    Document,
    build_qrels,
    chunk_documents,
    clean_markdown,
)
from ragcourse.metrics import (
    average_precision,
    citation_coverage,
    context_precision,
    evaluate_run,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from ragcourse.search_local import BM25Index, reciprocal_rank_fusion, tokenize


# ----------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------
def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Hybrid-Search, RRF!") == ["hybrid", "search", "rrf"]


def test_tokenize_removes_stopwords_by_default():
    assert tokenize("the vector and the index") == ["vector", "index"]
    assert tokenize("the vector and the index", remove_stopwords=False) == [
        "the", "vector", "and", "the", "index",
    ]


# ----------------------------------------------------------------------
# BM25
# ----------------------------------------------------------------------
@pytest.fixture
def bm25() -> BM25Index:
    chunks = [
        Chunk("c1", "d1", "Hybrid search", "hybrid search fuses keyword and vector results", "S"),
        Chunk("c2", "d2", "Vector search", "vector search uses embeddings and cosine similarity", "S"),
    ]
    return BM25Index().add(chunks)


def test_bm25_idf_matches_the_lucene_formula(bm25):
    # Both documents contain "search": N=2, df=2 -> log(1 + 0.5/2.5)
    assert bm25.idf("search") == pytest.approx(math.log(1 + 0.5 / 2.5))
    # Only one contains "hybrid": N=2, df=1 -> log(1 + 1.5/1.5) = log(2)
    assert bm25.idf("hybrid") == pytest.approx(math.log(2.0))


def test_bm25_idf_is_never_negative_and_is_zero_for_unseen_terms(bm25):
    assert bm25.idf("nonexistent") == 0.0
    for term in bm25.postings:
        assert bm25.idf(term) >= 0.0


def test_bm25_ranks_the_matching_document_first(bm25):
    top = bm25.search("hybrid keyword fusion", top_k=2)
    assert top[0].chunk_id == "c1"
    assert top[0].rank == 1


def test_bm25_explain_accounts_for_every_query_term(bm25):
    rows = bm25.explain("hybrid embeddings", "c1")
    assert {r["term"] for r in rows} == {"hybrid", "embeddings"}
    contributions = {r["term"]: r["contribution"] for r in rows}
    assert contributions["hybrid"] > 0
    # "embeddings" appears in the corpus but not in c1.
    assert contributions["embeddings"] == 0.0


# ----------------------------------------------------------------------
# Reciprocal rank fusion
# ----------------------------------------------------------------------
def _results(ids, source):
    from ragcourse.search_local import SearchResult

    return [SearchResult(chunk_id=c, score=0.0, rank=i, source=source) for i, c in enumerate(ids, 1)]


def test_rrf_score_is_the_sum_of_reciprocal_ranks():
    fused = reciprocal_rank_fusion([_results(["a", "b"], "bm25"), _results(["b", "a"], "vector")], k=60)
    scores = {r.chunk_id: r.score for r in fused}
    # Both appear at ranks 1 and 2, so both score 1/61 + 1/62.
    expected = 1 / 61 + 1 / 62
    assert scores["a"] == pytest.approx(expected)
    assert scores["b"] == pytest.approx(expected)


def test_rrf_promotes_the_document_both_arms_rank_highly():
    fused = reciprocal_rank_fusion([_results(["a", "b"], "bm25"), _results(["a", "c"], "vector")], k=60)
    assert fused[0].chunk_id == "a"
    assert fused[0].rank == 1


def test_rrf_weights_shift_the_ordering():
    lists = [_results(["a"], "bm25"), _results(["b"], "vector")]
    assert reciprocal_rank_fusion(lists, weights=[2.0, 1.0])[0].chunk_id == "a"
    assert reciprocal_rank_fusion(lists, weights=[1.0, 2.0])[0].chunk_id == "b"


def test_rrf_records_per_arm_components():
    fused = reciprocal_rank_fusion([_results(["a"], "bm25"), _results(["a"], "vector")], k=60)
    assert fused[0].components["bm25_rank"] == 1
    assert fused[0].components["vector_rank"] == 1


# ----------------------------------------------------------------------
# Retrieval metrics
# ----------------------------------------------------------------------
def test_recall_and_precision_at_k():
    judgments = {"a": 1, "b": 1}
    assert recall_at_k(["a", "c"], judgments, k=10) == pytest.approx(0.5)
    assert precision_at_k(["a", "c"], judgments, k=10) == pytest.approx(0.5)


def test_recall_is_zero_when_nothing_is_relevant():
    assert recall_at_k(["a"], {}, k=10) == 0.0


def test_reciprocal_rank_uses_the_first_hit():
    judgments = {"a": 1}
    assert reciprocal_rank(["c", "a"], judgments, k=10) == pytest.approx(0.5)
    assert reciprocal_rank(["c", "d"], judgments, k=10) == 0.0


def test_ndcg_is_one_for_a_perfect_ranking_and_less_when_swapped():
    judgments = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], judgments, k=10) == pytest.approx(1.0)
    swapped = ndcg_at_k(["b", "a"], judgments, k=10)
    assert swapped == pytest.approx((1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))
    assert swapped < 1.0


def test_average_precision_rewards_early_hits():
    judgments = {"a": 1, "b": 1}
    assert average_precision(["a", "c", "b"], judgments, k=10) == pytest.approx((1.0 + 2 / 3) / 2)


def test_evaluate_run_averages_over_queries_and_labels_by_k():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": ["a"], "q2": ["z"]}
    scores = evaluate_run(run, qrels, k=5, metrics=["recall"])
    assert scores == {"recall@5": 0.5}


# ----------------------------------------------------------------------
# Generation-side metrics
# ----------------------------------------------------------------------
def test_context_precision_detects_ungrounded_content():
    assert context_precision("vector search", ["vector search is supported"]) == pytest.approx(1.0)
    assert context_precision("kubernetes clusters", ["vector search is supported"]) == 0.0


def test_citation_coverage_flags_invalid_markers():
    report = citation_coverage("Grounded claim [1] and another [9].", ["1", "2"])
    assert report["n_citations"] == 2
    assert report["invalid_citations"] == ["9"]
    assert report["all_valid"] is False


# ----------------------------------------------------------------------
# Markdown cleaning
# ----------------------------------------------------------------------
def test_clean_markdown_takes_the_title_from_frontmatter():
    title, text = clean_markdown('---\ntitle: "Vector search - Azure AI Search"\n---\n\nBody text.\n')
    assert title == "Vector search"
    assert "title:" not in text
    assert text.strip() == "Body text."


def test_clean_markdown_strips_code_fences_links_and_headings():
    title, text = clean_markdown("# Heading\n\nSee [the docs](https://example.com/x).\n\n```python\ncode()\n```\n")
    assert "https://example.com" not in text
    assert "the docs" in text
    assert "code()" not in text
    assert "#" not in text


def test_clean_markdown_removes_include_transclusions_entirely():
    """Docs use `[!INCLUDE [name](path.md)]`; a naive pattern leaves `(path.md)]`."""
    _, text = clean_markdown("Intro.\n\n[!INCLUDE [banner](./includes/search-fiq-banner.md)]\n\nBody.\n")
    assert "includes/" not in text
    assert "INCLUDE" not in text
    assert ")]" not in text
    assert "Intro." in text and "Body." in text


# ----------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------
def test_chunk_ids_are_unique_and_positions_are_sequential(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    by_doc: dict = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c.position)
    for positions in by_doc.values():
        assert positions == list(range(len(positions)))


def test_chunks_respect_the_token_budget_with_slack_for_atomic_sentences():
    doc = Document("d", "T", "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(12)), "S")
    produced = chunk_documents([doc], max_tokens=100, overlap_tokens=20)
    assert len(produced) > 1
    # The splitter flushes before exceeding the budget, so a chunk can overshoot
    # only by the single unit that would not fit anywhere else.
    assert max(c.token_count for c in produced) <= 200


def test_chunk_overlap_carries_context_across_the_boundary():
    doc = Document("d", "T", "\n\n".join(f"Sentence number {i} about vectors." for i in range(40)), "S")
    produced = chunk_documents([doc], max_tokens=60, overlap_tokens=20)
    assert len(produced) >= 2
    tail = produced[0].content.split("\n\n")[-1]
    assert tail in produced[1].content


def test_every_chunk_carries_the_metadata_retrieval_needs(chunks):
    for c in chunks[:50]:
        assert c.doc_id and c.title and c.service
        assert c.token_count > 0


# ----------------------------------------------------------------------
# Gold queries and qrels
# ----------------------------------------------------------------------
def test_gold_query_grading_is_conjunctive_on_must_include():
    from ragcourse.corpus import GoldQuery

    q = GoldQuery("q", "text", must_include=["hnsw"], should_include=["graph", "layer"])
    assert q.grade(Chunk("c", "d", "T", "cosine similarity only", "S")) == 0
    assert q.grade(Chunk("c", "d", "T", "hnsw index", "S")) == 0          # no supporting terms
    assert q.grade(Chunk("c", "d", "T", "hnsw graph", "S")) == 1
    assert q.grade(Chunk("c", "d", "T", "hnsw graph layer", "S")) == 2


def test_every_gold_query_has_relevant_chunks_in_the_shipped_corpus(chunks):
    """A query with no relevant chunk silently drags every average to zero."""
    qrels = build_qrels(chunks)
    empty = sorted(qid for qid, judgments in qrels.items() if not judgments)
    assert empty == [], f"gold queries with no relevant chunk: {empty}"
    assert len(qrels) == len(GOLD_QUERIES)


def test_relevance_labels_stay_well_below_the_corpus_size(chunks):
    """Labelling most of the corpus relevant makes recall@k meaningless."""
    qrels = build_qrels(chunks)
    for qid, judgments in qrels.items():
        share = len(judgments) / len(chunks)
        assert share < 0.25, f"{qid} marks {share:.0%} of the corpus relevant"


# ----------------------------------------------------------------------
# Shipped corpus integrity
# ----------------------------------------------------------------------
def test_corpus_is_substantial_and_carries_source_urls(documents):
    assert len(documents) >= 20
    assert all(len(d.content) > 500 for d in documents)
    assert sum(1 for d in documents if d.url) >= 15


def test_tracked_corpus_was_built_from_the_pinned_commit(repo_root):
    """A corpus built from a moving branch cannot be reproduced later."""
    import json

    from ragcourse.corpus import CORPUS_COMMIT

    payload = json.loads((repo_root / "data" / "corpus.json").read_text(encoding="utf-8"))
    assert payload["source"].startswith("download"), (
        "the tracked corpus fell back to the bundled documents; rebuild it online with "
        "`python -m ragcourse.corpus --refresh`"
    )
    assert payload["commit"] == CORPUS_COMMIT, (
        "data/corpus.json predates the current CORPUS_COMMIT; run "
        "`python -m ragcourse.corpus --refresh`"
    )


def test_corpus_text_is_free_of_markdown_scaffolding(documents):
    """Residue here ends up in retrieved passages and in prompts."""
    for doc in documents:
        assert "includes/" not in doc.content, f"INCLUDE residue in {doc.doc_id}"
        assert "```" not in doc.content, f"code fence in {doc.doc_id}"
        assert "<!--" not in doc.content, f"HTML comment in {doc.doc_id}"


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
def test_placeholder_values_count_as_unconfigured():
    assert _clean("<your-key-here>") is None
    assert _clean("   ") is None
    assert _clean(None) is None
    assert _clean("  real-value  ") == "real-value"


def test_force_local_disables_every_azure_capability():
    settings = Settings(
        search_endpoint="https://x.search.windows.net",
        openai_endpoint="https://x.openai.azure.com",
        foundry_project_endpoint="https://x.services.ai.azure.com",
        force_local=True,
    )
    assert not settings.has_azure_search
    assert not settings.has_azure_openai
    assert not settings.has_foundry_project


def test_entra_id_is_used_when_an_endpoint_has_no_key():
    assert Settings(openai_endpoint="https://x.openai.azure.com").uses_entra_id
    assert not Settings(openai_endpoint="https://x.openai.azure.com", openai_api_key="k").uses_entra_id
