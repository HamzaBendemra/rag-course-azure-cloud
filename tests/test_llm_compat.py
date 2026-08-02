"""Reasoning-model parameter compatibility.

The gpt-5 family and the o-series renamed `max_tokens` to
`max_completion_tokens` and refuse any `temperature`/`top_p` other than the
default. Deployment names are user-chosen, so `AzureOpenAIChat` guesses from
the name and then lets the service correct it. These tests drive that logic
with a fake client - no network, no credentials.
"""

from __future__ import annotations

import pytest

from ragcourse.llm import (
    PRICING_PER_MTOK,
    AzureOpenAIChat,
    LLMResponse,
    looks_like_reasoning_model,
)


class _Rejects(Exception):
    """Stands in for openai.BadRequestError."""


class FakeCompletions:
    """Records calls and rejects whichever parameters it was told to reject."""

    def __init__(self, reject: tuple = ()):
        self.reject = reject
        self.calls: list = []

    def create(self, **params):
        self.calls.append(params)
        for name in self.reject:
            if name in params:
                raise _Rejects(
                    f"Unsupported parameter: '{name}' is not supported with this model."
                )

        class _Usage:
            prompt_tokens, completion_tokens = 11, 7

        class _Message:
            content, tool_calls = "answer", None

        class _Choice:
            message, finish_reason = _Message(), "stop"

        class _Completion:
            choices, usage = [_Choice()], _Usage()

        return _Completion()


def _chat(deployment: str, reject: tuple = ()) -> AzureOpenAIChat:
    """An AzureOpenAIChat wired to a fake client, bypassing __init__."""
    chat = AzureOpenAIChat.__new__(AzureOpenAIChat)
    chat.deployment = deployment
    chat.name = f"azure:{deployment}"
    chat.total_prompt_tokens = chat.total_completion_tokens = chat.call_count = 0

    fake = FakeCompletions(reject)
    chat.client = type("C", (), {"chat": type("D", (), {"completions": fake})()})()
    chat._fake = fake

    reasoning = looks_like_reasoning_model(deployment)
    chat.uses_completion_tokens = reasoning
    chat.accepts_sampling_params = not reasoning
    return chat


MESSAGES = [{"role": "user", "content": "hi"}]


# ----------------------------------------------------------------------
# Name heuristic
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "name", ["gpt-5", "gpt-5-mini", "gpt5-nano", "o1", "o3-mini", "o4-mini", "my-gpt-5-deploy"]
)
def test_reasoning_names_are_recognised(name):
    assert looks_like_reasoning_model(name)


@pytest.mark.parametrize("name", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "text-embedding-3-small", ""])
def test_non_reasoning_names_are_not_recognised(name):
    assert not looks_like_reasoning_model(name)


# ----------------------------------------------------------------------
# Parameter dialect
# ----------------------------------------------------------------------
def test_classic_deployment_sends_max_tokens_and_temperature():
    chat = _chat("gpt-4o-mini")
    chat.chat(MESSAGES, temperature=0.0, max_tokens=123)
    sent = chat._fake.calls[-1]
    assert sent["max_tokens"] == 123
    assert sent["temperature"] == 0.0
    assert "max_completion_tokens" not in sent


def test_reasoning_deployment_sends_max_completion_tokens_and_no_temperature():
    chat = _chat("gpt-5-mini")
    chat.chat(MESSAGES, temperature=0.0, max_tokens=123)
    sent = chat._fake.calls[-1]
    assert sent["max_completion_tokens"] == 123
    assert "max_tokens" not in sent
    assert "temperature" not in sent


def test_a_rejected_max_tokens_is_retried_as_max_completion_tokens():
    """The deployment name gave no hint, so the service has to teach us."""
    chat = _chat("my-custom-deployment", reject=("max_tokens",))
    response = chat.chat(MESSAGES, max_tokens=50)
    assert response.content == "answer"
    assert "max_tokens" in chat._fake.calls[0]
    assert chat._fake.calls[-1]["max_completion_tokens"] == 50
    assert chat.uses_completion_tokens


def test_a_rejected_temperature_is_dropped_and_retried():
    chat = _chat("house-style-model", reject=("temperature",))
    assert chat.chat(MESSAGES, temperature=0.7).content == "answer"
    assert "temperature" not in chat._fake.calls[-1]
    assert not chat.accepts_sampling_params


def test_both_rejections_converge_in_one_call():
    chat = _chat("house-style-model", reject=("max_tokens", "temperature"))
    assert chat.chat(MESSAGES, temperature=0.7, max_tokens=64).content == "answer"
    sent = chat._fake.calls[-1]
    assert sent["max_completion_tokens"] == 64 and "temperature" not in sent


def test_the_learned_dialect_is_reused_for_later_calls():
    """One correction per session, not one per call."""
    chat = _chat("house-style-model", reject=("max_tokens",))
    chat.chat(MESSAGES, max_tokens=10)
    calls_after_first = len(chat._fake.calls)
    chat.chat(MESSAGES, max_tokens=10)
    assert len(chat._fake.calls) == calls_after_first + 1


def test_top_p_is_dropped_for_reasoning_deployments():
    chat = _chat("gpt-5-mini")
    chat.chat(MESSAGES, top_p=0.9)
    assert "top_p" not in chat._fake.calls[-1]


def test_unrelated_errors_are_not_swallowed():
    chat = _chat("gpt-4o-mini", reject=("messages",))
    with pytest.raises(_Rejects):
        chat.chat(MESSAGES)


def test_usage_is_accumulated_across_calls():
    chat = _chat("gpt-5-mini")
    chat.chat(MESSAGES)
    chat.chat(MESSAGES)
    assert chat.call_count == 2
    assert chat.total_prompt_tokens == 22
    assert chat.total_completion_tokens == 14


# ----------------------------------------------------------------------
# Pricing
# ----------------------------------------------------------------------
def test_cost_uses_the_most_specific_matching_family():
    """A gpt-5-mini deployment must not be billed at gpt-5 rates."""
    response = LLMResponse(content="", prompt_tokens=1_000_000, completion_tokens=0)
    assert response.estimated_cost_usd("my-gpt-5-mini-prod") == pytest.approx(
        PRICING_PER_MTOK["gpt-5-mini"]["input"]
    )
    assert response.estimated_cost_usd("my-gpt-5-prod") == pytest.approx(
        PRICING_PER_MTOK["gpt-5"]["input"]
    )


def test_cost_is_zero_for_an_unknown_model():
    assert LLMResponse(content="", prompt_tokens=1000).estimated_cost_usd("mystery") == 0.0


def test_the_default_chat_deployment_has_a_price():
    from ragcourse.config import Settings

    assert Settings().chat_deployment in PRICING_PER_MTOK
