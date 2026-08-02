"""Generation backends.

* :class:`AzureOpenAIChat` - a thin wrapper over the Azure OpenAI chat
  completions API that also tracks tokens and estimated cost.
* :class:`LocalExtractiveLLM` - a non-neural stand-in that answers by selecting
  the sentences from the supplied context that best overlap the question, and
  refuses when overlap is too low.

The local model is deliberately simple. It is not trying to be a language model;
it exists so that the *pipeline* around the model - retrieval, prompt assembly,
citation handling, refusal behaviour, evaluation - can be built and tested end to
end with no credentials. Answer text will be clumsy. Everything else is real.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config import Settings, get_settings

# Indicative USD per 1M tokens, checked August 2026. Prices move and vary by
# region and deployment type - check the Azure pricing page for yours. These
# exist so the cost labs have something concrete to compute with, and Module 5
# Lab 2 has you substitute your own figures.
#
# The gpt-4.x entries are kept for anyone still running those deployments.
# They are all Deprecated on Azure: existing deployments keep working until
# their retirement date, but a subscription that has never deployed them can
# no longer create one.
PRICING_PER_MTOK = {
    "gpt-5":                  {"input": 1.25,  "output": 10.00},
    "gpt-5-mini":             {"input": 0.25,  "output": 2.00},
    "gpt-5-nano":             {"input": 0.05,  "output": 0.40},
    "gpt-4o-mini":            {"input": 0.15,  "output": 0.60},
    "gpt-4o":                 {"input": 2.50,  "output": 10.00},
    "gpt-4.1-mini":           {"input": 0.40,  "output": 1.60},
    "gpt-4.1":                {"input": 2.00,  "output": 8.00},
    "text-embedding-3-small": {"input": 0.02,  "output": 0.00},
    "text-embedding-3-large": {"input": 0.13,  "output": 0.00},
}


@dataclass
class LLMResponse:
    """Normalized result shape shared by both backends."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    finish_reason: str = "stop"
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    raw: Any = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def estimated_cost_usd(self, model: Optional[str] = None) -> float:
        key = model or self.model
        price = PRICING_PER_MTOK.get(key)
        if price is None:
            # Unknown deployment name -> match on family, longest name first so
            # that a "gpt-5-mini" deployment is not priced as "gpt-5".
            for name in sorted(PRICING_PER_MTOK, key=len, reverse=True):
                if name in str(key):
                    price = PRICING_PER_MTOK[name]
                    break
        if price is None:
            return 0.0
        return (
            self.prompt_tokens / 1_000_000 * price["input"]
            + self.completion_tokens / 1_000_000 * price["output"]
        )


# ----------------------------------------------------------------------
# Reasoning-model parameter compatibility
# ----------------------------------------------------------------------
# The gpt-5 family and the o-series changed two things about chat completions:
#
#   * `max_tokens` became `max_completion_tokens`, because output tokens and
#     internal reasoning tokens are now billed and bounded separately.
#   * `temperature` and `top_p` accept only their default value. The decoding
#     path is no longer a single softmax sample, so exposing those knobs would
#     mean exposing something that does not correspond to what the model does.
#
# Deployment names are chosen by whoever created them, so the name is a hint
# and not an answer. We start from the hint and let the service correct us:
# a rejected parameter flips the dialect for the rest of the session.
_REASONING_NAME = re.compile(r"(^|[-_/])(o[134]|gpt-?5)", re.IGNORECASE)

_PARAM_ERROR_HINTS = (
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "unsupported parameter",
    "unsupported value",
)


def looks_like_reasoning_model(deployment: str) -> bool:
    """True when the deployment name suggests a gpt-5 or o-series model."""
    return bool(_REASONING_NAME.search(deployment or ""))


def _rejects(exc: Exception, *names: str) -> bool:
    """True when an API error blames one of ``names``."""
    message = str(exc).lower()
    if not any(hint in message for hint in _PARAM_ERROR_HINTS):
        return False
    return any(name in message for name in names)


class BaseLLM:
    name: str = "base"

    def chat(self, messages: Sequence[Dict[str, Any]], **kwargs) -> LLMResponse:
        raise NotImplementedError

    def complete(self, prompt: str, system: Optional[str] = None, **kwargs) -> str:
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs).content


class AzureOpenAIChat(BaseLLM):
    """Chat completions against an Azure OpenAI deployment."""

    def __init__(self, settings: Optional[Settings] = None, deployment: Optional[str] = None):
        from openai import AzureOpenAI

        self.settings = settings or get_settings()
        self.deployment = deployment or self.settings.chat_deployment
        self.name = f"azure:{self.deployment}"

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

        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.call_count = 0

        # Provisional; corrected by the service on the first rejected call.
        reasoning = looks_like_reasoning_model(self.deployment)
        self.uses_completion_tokens = reasoning
        self.accepts_sampling_params = not reasoning

    def _create(self, params: Dict[str, Any], temperature: float, max_tokens: int):
        """Call the API, adapting to whichever parameter dialect it accepts."""
        for _ in range(3):
            attempt = dict(params)
            if max_tokens is not None:
                key = "max_completion_tokens" if self.uses_completion_tokens else "max_tokens"
                attempt[key] = max_tokens
            if self.accepts_sampling_params and temperature is not None:
                attempt["temperature"] = temperature

            try:
                return self.client.chat.completions.create(**attempt)
            except Exception as exc:
                if _rejects(exc, "max_tokens") and not self.uses_completion_tokens:
                    self.uses_completion_tokens = True
                    continue
                if _rejects(exc, "temperature", "top_p") and self.accepts_sampling_params:
                    # Reasoning models fix these; drop them rather than fail.
                    self.accepts_sampling_params = False
                    continue
                raise
        raise RuntimeError(
            f"could not find a parameter dialect accepted by deployment {self.deployment!r}"
        )

    def chat(
        self,
        messages: Sequence[Dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 600,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> LLMResponse:
        params: Dict[str, Any] = {
            "model": self.deployment,
            "messages": list(messages),
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = kwargs.pop("tool_choice", "auto")
        if response_format:
            params["response_format"] = response_format
        # An explicit top_p from the caller is a sampling parameter too.
        if "top_p" in kwargs and not self.accepts_sampling_params:
            kwargs.pop("top_p")
        params.update(kwargs)

        completion = self._create(params, temperature, max_tokens)
        choice = completion.choices[0]
        usage = completion.usage

        tool_calls = []
        for tc in (choice.message.tool_calls or []):
            tool_calls.append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            })

        self.call_count += 1
        self.total_prompt_tokens += usage.prompt_tokens if usage else 0
        self.total_completion_tokens += usage.completion_tokens if usage else 0

        return LLMResponse(
            content=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=self.deployment,
            finish_reason=choice.finish_reason or "stop",
            tool_calls=tool_calls,
            raw=completion,
        )


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "of", "to", "in", "on", "for", "with", "at", "by", "from", "as", "it", "its",
    "this", "that", "these", "those", "how", "what", "why", "when", "which", "who",
    "do", "does", "did", "can", "could", "should", "would", "i", "my", "you", "your",
    "me", "we", "us", "there", "their", "if", "not", "no", "so", "than", "then",
}


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS and len(w) > 2}


class LocalExtractiveLLM(BaseLLM):
    """Offline stand-in: extracts the best-matching sentences from the context."""

    name = "local-extractive"

    def __init__(self, max_sentences: int = 3, min_overlap: int = 1):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.call_count = 0

    def chat(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> LLMResponse:
        messages = list(messages)
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = str(m.get("content") or "")
                break

        # Agentic labs: if a search tool is offered and we have not yet seen a
        # tool result in this conversation, request a search first.
        if tools:
            already_searched = any(m.get("role") == "tool" for m in messages)
            if not already_searched:
                tool_name = tools[0]["function"]["name"]
                question = _extract_question(user_text) or user_text
                return LLMResponse(
                    content="",
                    model=self.name,
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "id": "call_local_1",
                        "name": tool_name,
                        "arguments": json.dumps({"query": question.strip()[:200]}),
                    }],
                )

        question = _extract_question(user_text) or user_text
        context = _extract_context(user_text, messages)
        answer = self._extractive_answer(question, context)

        self.call_count += 1
        prompt_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4
        completion_tokens = max(1, len(answer) // 4)
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens

        return LLMResponse(
            content=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self.name,
            finish_reason="stop",
        )

    def _extractive_answer(self, question: str, context: str) -> str:
        if not context.strip():
            return "I don't have enough information to answer that."

        q_words = _content_words(question)
        scored = []
        # Keep any [n] / [S1] style marker that precedes a passage so the local
        # model can still emit citations.
        current_source = ""
        for block in context.split("\n"):
            marker = re.match(r"\s*\[([^\]]{1,12})\]", block)
            if marker:
                current_source = marker.group(1)
            for sent in re.split(r"(?<=[.!?])\s+", block):
                sent = sent.strip()
                if len(sent) < 40:
                    continue
                overlap = len(q_words & _content_words(sent))
                if overlap >= self.min_overlap:
                    scored.append((overlap, current_source, sent))

        if not scored:
            return "I don't have enough information to answer that."

        scored.sort(key=lambda x: -x[0])
        picked = scored[: self.max_sentences]
        parts = []
        for _, source, sent in picked:
            sent = re.sub(r"^\[[^\]]{1,12}\]\s*", "", sent)
            parts.append(f"{sent} [{source}]" if source else sent)
        return " ".join(parts)


def _extract_question(user_text: str) -> str:
    """Pull the question out of a RAG prompt that also contains context."""
    for marker in ("Question:", "QUESTION:", "User question:"):
        if marker in user_text:
            return user_text.split(marker)[-1].strip()
    lines = [l.strip() for l in user_text.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        if line.endswith("?"):
            return line
    return lines[-1] if lines else user_text


def _extract_context(user_text: str, messages: Sequence[Dict[str, Any]]) -> str:
    """Everything that is not the question counts as context."""
    tool_output = "\n".join(
        str(m.get("content") or "") for m in messages if m.get("role") == "tool"
    )
    body = user_text
    for marker in ("Question:", "QUESTION:", "User question:"):
        if marker in body:
            body = body.split(marker)[0]
            break
    return (body + "\n" + tool_output).strip()


def get_llm(settings: Optional[Settings] = None, verbose: bool = True, **kwargs) -> BaseLLM:
    """Return the best available generation backend."""
    settings = settings or get_settings()
    if settings.has_azure_openai:
        try:
            llm = AzureOpenAIChat(settings, **kwargs)
            if verbose:
                print(f"LLM: Azure OpenAI '{llm.deployment}'")
            return llm
        except Exception as exc:
            if verbose:
                print(f"Azure OpenAI chat unavailable ({type(exc).__name__}); falling back to local.")
    llm = LocalExtractiveLLM()
    if verbose:
        print("LLM: local extractive stand-in (answers are extracted, not generated)")
    return llm
