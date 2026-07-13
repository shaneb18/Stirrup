"""Tests for the optional LiteLLM client."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("litellm")

from stirrup.clients import litellm_client as litellm_module
from stirrup.clients.litellm_client import LiteLLMClient
from stirrup.core.exceptions import OutputTokenLimitError


@pytest.mark.parametrize("context_window_tokens", [0, -1])
def test_context_window_must_be_positive(context_window_tokens: int) -> None:
    """Invalid context capacity is rejected before an Agent can divide by it."""
    with pytest.raises(ValueError, match="context_window_tokens must be positive"):
        LiteLLMClient(model="test/provider-model", context_window_tokens=context_window_tokens)


async def test_output_limit_is_forwarded_independently_of_context_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider output cap is not repurposed as Agent context capacity."""
    provider_call = AsyncMock(side_effect=RuntimeError("stop after capturing request"))
    monkeypatch.setattr(litellm_module, "acompletion", provider_call)
    client = LiteLLMClient(
        model="test/provider-model",
        max_tokens=789,
        context_window_tokens=76_543,
    )

    with pytest.raises(RuntimeError, match="stop after capturing request"):
        await client.generate([], {})

    call = provider_call.await_args
    assert call is not None
    assert call.kwargs["max_tokens"] == 789
    assert client.max_tokens == 789
    assert client.context_window_tokens == 76_543


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
async def test_output_limit_is_reported_without_retrying(
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str,
) -> None:
    """An output-cap finish is not recoverable input-context overflow."""
    provider_call = AsyncMock(return_value={"choices": [SimpleNamespace(finish_reason=finish_reason)]})
    monkeypatch.setattr(litellm_module, "acompletion", provider_call)
    client = LiteLLMClient(model="test/provider-model", max_tokens=789)

    with pytest.raises(OutputTokenLimitError, match=r"test/provider-model.*max_tokens=789.*Increase max_tokens"):
        await client.generate([], {})

    provider_call.assert_awaited_once()
