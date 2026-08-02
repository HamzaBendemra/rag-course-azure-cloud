"""The end-to-end RAG pipeline used from Module 1 onward.

Kept deliberately small and readable: retrieve, build a prompt, generate, return
the answer together with the passages that produced it. Later modules swap
pieces in and out (rerankers, query rewriting, agents) without changing the shape.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .metrics import citation_coverage, context_precision
from .search_local import SearchResult

GROUNDED_SYSTEM_PROMPT = """You are a precise technical assistant answering questions about Azure AI services.

Rules:
1. Answer ONLY from the numbered sources provided in the user message.
2. Cite the source number in square brackets after each claim, like this [2].
3. If the sources do not contain the answer, reply exactly:
   I don't have enough information to answer that.
4. Do not use knowledge from outside the sources, even if you are confident.
5. Be concise. Prefer three sentences over ten."""


def format_context(results: Sequence[SearchResult], max_chars_per_result: int = 1200) -> str:
    """Number the passages so the model has stable citation targets.

    The highest ranked passage is placed LAST, immediately before the question.
    Models attend more strongly to the start and end of their input than to the
    middle ("lost in the middle"), so this ordering is a free accuracy win.
    """
    blocks = []
    for i, r in enumerate(results, start=1):
        body = r.content[:max_chars_per_result].strip()
        blocks.append(f"[{i}] Title: {r.title}\nService: {r.service}\n{body}")
    return "\n\n".join(reversed(blocks))


def build_user_message(question: str, results: Sequence[SearchResult]) -> str:
    return f"""Sources:
{format_context(results)}

Question: {question}"""


@dataclass
class RAGAnswer:
    """Everything needed to display, audit and evaluate one answer."""

    question: str
    answer: str
    results: List[SearchResult] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieval_seconds: float = 0.0
    generation_seconds: float = 0.0
    model: str = ""
    estimated_cost_usd: float = 0.0

    @property
    def total_seconds(self) -> float:
        return self.retrieval_seconds + self.generation_seconds

    @property
    def contexts(self) -> List[str]:
        return [r.content for r in self.results]

    @property
    def refused(self) -> bool:
        return "don't have enough information" in self.answer.lower()

    def citations(self) -> dict:
        return citation_coverage(self.answer, [str(i) for i in range(1, len(self.results) + 1)])

    def groundedness_proxy(self) -> float:
        return context_precision(self.answer, self.contexts)

    def cited_sources(self) -> List[SearchResult]:
        """Map the [n] markers in the answer back to the passages they refer to."""
        indices = {int(m) for m in re.findall(r"\[(\d+)\]", self.answer)}
        return [r for i, r in enumerate(self.results, start=1) if i in indices]

    def display(self, show_sources: bool = True, max_sources: int = 5) -> None:
        print("Q:", self.question)
        print("-" * 70)
        print(self.answer)
        print("-" * 70)
        print(
            f"{len(self.results)} passages | "
            f"{self.prompt_tokens}+{self.completion_tokens} tokens | "
            f"retrieval {self.retrieval_seconds*1000:.0f} ms | "
            f"generation {self.generation_seconds*1000:.0f} ms | "
            f"${self.estimated_cost_usd:.6f}"
        )
        if show_sources:
            print()
            for i, r in enumerate(self.results[:max_sources], start=1):
                print(f"  [{i}] {r.title}  (score {r.score:.4f})")
                print(f"      {r.snippet(120)}")


class RAGPipeline:
    """retrieve -> build prompt -> generate -> package the result."""

    def __init__(
        self,
        retriever: Callable[[str, int], List[SearchResult]],
        llm,
        system_prompt: str = GROUNDED_SYSTEM_PROMPT,
        top_k: int = 5,
        reranker: Optional[Callable[[str, List[SearchResult]], List[SearchResult]]] = None,
        query_transform: Optional[Callable[[str], str]] = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = system_prompt
        self.top_k = top_k
        self.reranker = reranker
        self.query_transform = query_transform

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[SearchResult]:
        k = top_k or self.top_k
        query = self.query_transform(question) if self.query_transform else question
        # Over-retrieve when a reranker will trim the list back down.
        fetch = k * 4 if self.reranker else k
        results = self.retriever(query, fetch)
        if self.reranker:
            results = self.reranker(question, results)
        return results[:k]

    def answer(
        self,
        question: str,
        top_k: Optional[int] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
        **llm_kwargs,
    ) -> RAGAnswer:
        t0 = time.perf_counter()
        results = self.retrieve(question, top_k)
        t1 = time.perf_counter()

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": build_user_message(question, results)},
        ]
        response = self.llm.chat(
            messages, temperature=temperature, max_tokens=max_tokens, **llm_kwargs
        )
        t2 = time.perf_counter()

        return RAGAnswer(
            question=question,
            answer=response.content.strip(),
            results=results,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            retrieval_seconds=t1 - t0,
            generation_seconds=t2 - t1,
            model=response.model,
            estimated_cost_usd=response.estimated_cost_usd(),
        )

    def batch(self, questions: Sequence[str], **kwargs) -> List[RAGAnswer]:
        return [self.answer(q, **kwargs) for q in questions]


def make_local_retriever(index, mode: str = "hybrid", **search_kwargs):
    """Adapt a local HybridIndex/BM25Index/VectorIndex to the retriever interface."""
    def retriever(query: str, top_k: int) -> List[SearchResult]:
        # HybridIndex takes a mode; BM25Index and VectorIndex do not.
        try:
            return index.search(query, top_k=top_k, mode=mode, **search_kwargs)
        except TypeError:
            return index.search(query, top_k=top_k, **search_kwargs)
    return retriever


def make_azure_retriever(mode: str = "hybrid", embedder=None, **search_kwargs):
    """Adapt Azure AI Search to the retriever interface."""
    from . import azure_search

    def retriever(query: str, top_k: int) -> List[SearchResult]:
        return azure_search.search(
            query, mode=mode, top_k=top_k, embedder=embedder, **search_kwargs
        )
    return retriever
