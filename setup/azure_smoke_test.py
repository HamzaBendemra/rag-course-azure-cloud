#!/usr/bin/env python
"""Exercise the Azure code paths against real resources.

    python setup/azure_smoke_test.py --yes
    python setup/azure_smoke_test.py --yes --keep   # leave the scratch index

The offline suite covers everything that can be checked without credentials,
which is most of the course but *none* of the Azure branches: index creation,
document upload, the four query modes, the embedding client and the chat
client all go untested until someone runs them. This script is that someone.

It is deliberately not part of `pytest`. It costs money (a few cents), it
needs credentials, and it creates and deletes a real index — none of which
belongs in a test suite that runs on every push. Run it after provisioning,
after changing anything in `azure_search.py`, `embeddings.py` or `llm.py`, and
when an SDK version bumps.

The scratch index is named `<your-index>-smoke` so it cannot disturb the index
the notebooks build.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


class Report:
    """Collects step outcomes so one failure does not hide the rest."""

    def __init__(self) -> None:
        self.rows: list = []

    def step(self, name: str, fn):
        start = time.perf_counter()
        try:
            detail = fn() or ""
            self.rows.append((True, name, detail, time.perf_counter() - start))
            print(f"  [ok]   {name}  {detail}")
            return True
        except Exception as exc:
            self.rows.append((False, name, f"{type(exc).__name__}: {exc}", time.perf_counter() - start))
            print(f"  [FAIL] {name}")
            print("         " + "\n         ".join(traceback.format_exc().strip().splitlines()[-4:]))
            return False

    def summary(self) -> int:
        failed = [r for r in self.rows if not r[0]]
        total_time = sum(r[3] for r in self.rows)
        print("\n" + "=" * 66)
        print(f"  {len(self.rows) - len(failed)}/{len(self.rows)} steps passed in {total_time:.1f}s")
        for ok, name, detail, _ in self.rows:
            if not ok:
                print(f"    FAILED  {name}: {detail}")
        print("=" * 66)
        return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yes", action="store_true", help="confirm that this may spend money")
    parser.add_argument("--keep", action="store_true", help="do not delete the scratch index")
    parser.add_argument("--chunks", type=int, default=25, help="how many chunks to upload (default 25)")
    args = parser.parse_args()

    if not args.yes:
        print(__doc__)
        print("Refusing to run without --yes: this calls billed APIs and creates an index.")
        return 2

    import ragcourse as rc
    from ragcourse import azure_search

    settings = rc.get_settings(refresh=True)
    print(settings.summary())
    print()

    if settings.force_local:
        print("RAG_COURSE_FORCE_LOCAL is set - unset it to test the Azure paths.")
        return 2
    if not (settings.has_azure_openai and settings.has_azure_search):
        print("Both Azure OpenAI and Azure AI Search must be configured for this script.")
        return 2

    index_name = f"{settings.search_index_name}-smoke"
    report = Report()
    state: dict = {}

    print(f"Scratch index: {index_name}\n")

    # ---------------------------------------------------------------- corpus
    def load():
        chunks = rc.load_chunks(verbose=False)[: args.chunks]
        state["chunks"] = chunks
        return f"{len(chunks)} chunks"

    report.step("load corpus", load)

    # ---------------------------------------------------------------- embeddings
    def embed():
        embedder = rc.AzureOpenAIEmbedder(settings)
        vectors = embedder.embed(["hybrid search fuses keyword and vector results", "cosine similarity"])
        assert vectors.shape == (2, embedder.dimensions), f"unexpected shape {vectors.shape}"
        norms = (vectors**2).sum(axis=1) ** 0.5
        assert all(abs(n - 1.0) < 1e-3 for n in norms), f"vectors are not unit length: {norms}"
        state["embedder"] = embedder
        return f"{embedder.dimensions}d, {embedder.api_calls} call(s)"

    if not report.step("Azure OpenAI embeddings", embed):
        return report.summary()

    def embedding_cache():
        embedder = state["embedder"]
        before = embedder.api_calls
        embedder.embed(["hybrid search fuses keyword and vector results"])
        assert embedder.api_calls == before, "a cached text still hit the API"
        return f"{embedder.cache_hits} cache hit(s)"

    report.step("embedding disk cache", embedding_cache)

    # ---------------------------------------------------------------- chat
    def chat():
        llm = rc.AzureOpenAIChat(settings)
        response = llm.chat(
            [
                {"role": "system", "content": rc.GROUNDED_SYSTEM_PROMPT},
                {"role": "user", "content": "Sources:\n[1] RRF fuses ranked lists using 1/(k+rank).\n\nQuestion: How does RRF score documents?"},
            ],
            temperature=0.0,
            max_tokens=120,
        )
        assert response.content.strip(), "the model returned an empty answer"
        assert response.total_tokens > 0, "no usage was reported"
        state["llm"] = llm
        dialect = "max_completion_tokens" if llm.uses_completion_tokens else "max_tokens"
        sampling = "accepts temperature" if llm.accepts_sampling_params else "fixed sampling"
        return f"{llm.deployment}: {dialect}, {sampling}, {response.total_tokens} tokens, ${response.estimated_cost_usd():.6f}"

    if not report.step("Azure OpenAI chat", chat):
        return report.summary()

    def pricing_known():
        llm = state["llm"]
        cost = rc.llm.LLMResponse(content="", prompt_tokens=1_000_000).estimated_cost_usd(llm.deployment)
        assert cost > 0, (
            f"no price is recorded for deployment {llm.deployment!r}; "
            "Module 5's cost lab will report zero. Add it to PRICING_PER_MTOK."
        )
        return f"${cost:.2f} per 1M input tokens"

    report.step("deployment has a known price", pricing_known)

    # ---------------------------------------------------------------- index
    def create_index():
        azure_search.create_index(
            index_name=index_name,
            dimensions=state["embedder"].dimensions,
            recreate=True,
            settings=settings,
            verbose=False,
        )
        assert azure_search.index_exists(index_name, settings), "index was not created"
        return index_name

    if not report.step("create index", create_index):
        return report.summary()

    try:
        def upload():
            count = azure_search.upload_chunks(
                state["chunks"], embedder=state["embedder"], index_name=index_name,
                settings=settings, verbose=False,
            )
            assert count == len(state["chunks"]), f"uploaded {count} of {len(state['chunks'])}"
            # Indexing is not synchronous; give it a moment before querying.
            for _ in range(20):
                if azure_search.document_count(index_name, settings) >= count:
                    break
                time.sleep(1.5)
            return f"{count} documents"

        report.step("upload documents", upload)

        query = "How does hybrid search combine keyword and vector results?"

        def make_mode_check(mode: str):
            def check():
                results = azure_search.search(
                    query, mode=mode, top_k=5, embedder=state["embedder"],
                    index_name=index_name, settings=settings,
                )
                assert results, f"{mode} search returned nothing"
                assert results[0].chunk_id, "results carry no chunk_id"
                assert results[0].content, "results carry no content"
                assert [r.rank for r in results] == list(range(1, len(results) + 1)), "ranks are not sequential"
                return f"{len(results)} hits, top score {results[0].score:.4f}"

            return check

        for mode in ("keyword", "vector", "hybrid"):
            report.step(f"search mode: {mode}", make_mode_check(mode))

        # The semantic ranker needs a paid tier; treat absence as a skip.
        def semantic():
            try:
                return make_mode_check("semantic")()
            except Exception as exc:
                if "semantic" in str(exc).lower():
                    return "unavailable on this tier (skipped)"
                raise

        report.step("search mode: semantic", semantic)

        def filtered():
            results = azure_search.search(
                query, mode="hybrid", top_k=5, embedder=state["embedder"],
                index_name=index_name, settings=settings,
                filter_expression="service eq 'Azure AI Search'",
            )
            assert all(r.service == "Azure AI Search" for r in results), "filter leaked other services"
            return f"{len(results)} hits"

        report.step("metadata filter", filtered)

        def pipeline():
            rag = rc.RAGPipeline(
                rc.make_azure_retriever(mode="hybrid", embedder=state["embedder"],
                                        index_name=index_name, settings=settings),
                state["llm"],
                top_k=4,
            )
            answer = rag.answer(query, max_tokens=150)
            assert answer.results, "the pipeline retrieved nothing"
            assert answer.answer.strip(), "the pipeline produced no answer"
            return f"{len(answer.results)} passages, {answer.total_seconds:.2f}s, ${answer.estimated_cost_usd:.6f}"

        report.step("end-to-end RAG pipeline", pipeline)

    finally:
        if args.keep:
            print(f"\n  --keep: leaving index '{index_name}' in place. Delete it when done.")
        else:
            try:
                azure_search.get_index_client(settings).delete_index(index_name)
                print(f"\n  cleaned up scratch index '{index_name}'")
            except Exception as exc:
                print(f"\n  WARNING: could not delete '{index_name}': {type(exc).__name__}: {exc}")

    return report.summary()


if __name__ == "__main__":
    sys.exit(main())
