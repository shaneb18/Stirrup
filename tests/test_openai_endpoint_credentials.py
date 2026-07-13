"""Shared endpoint and credential tests for OpenAI SDK clients."""

import httpx
import pytest
from openai import OpenAIError
from pytest import MonkeyPatch

from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.clients.open_responses_client import OpenResponsesClient

type ClientType = type[ChatCompletionsClient] | type[OpenResponsesClient]
type Client = ChatCompletionsClient | OpenResponsesClient

CLIENT_TYPES = [
    pytest.param(ChatCompletionsClient, id="chat-completions"),
    pytest.param(OpenResponsesClient, id="open-responses"),
]

pytestmark = pytest.mark.parametrize("client_type", CLIENT_TYPES)


def _set_provider_keys(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")


async def _assert_sdk_configuration(
    client: Client,
    *,
    expected_host: str | None = None,
    expected_base_url: str | None = None,
    expected_api_key: str,
) -> None:
    try:
        if expected_host is not None:
            assert client._client.base_url.host == expected_host  # noqa: SLF001
        if expected_base_url is not None:
            assert str(client._client.base_url) == expected_base_url  # noqa: SLF001
        assert client._client.auth_headers == {"Authorization": f"Bearer {expected_api_key}"}  # noqa: SLF001
    finally:
        await client._client.close()  # noqa: SLF001


@pytest.mark.parametrize(
    ("base_url", "expected_host", "expected_api_key"),
    [
        (None, "api.openai.com", "openai-key"),
        ("https://api.openai.com/v1", "api.openai.com", "openai-key"),
        ("https://API.OPENAI.COM./v1", "api.openai.com.", "openai-key"),
        ("https://api\u3002openai\uff0ecom/v1", "api.openai.com", "openai-key"),
        ("https://openrouter.ai/api/v1", "openrouter.ai", "openrouter-key"),
        ("https://API.OPENROUTER.AI./api/v1", "api.openrouter.ai.", "openrouter-key"),
        ("https://openrouter\u3002ai/api/v1", "openrouter.ai", "openrouter-key"),
        ("https://openrouter\uff0eai/api/v1", "openrouter.ai", "openrouter-key"),
        ("https://openrouter\uff61ai/api/v1", "openrouter.ai", "openrouter-key"),
    ],
)
async def test_environment_api_key_matches_effective_endpoint(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
    base_url: str | None,
    expected_host: str,
    expected_api_key: str,
) -> None:
    """The SDK sends only the environment credential selected for its actual host."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    _set_provider_keys(monkeypatch)

    client = client_type(model="gpt-4o", base_url=base_url)

    await _assert_sdk_configuration(
        client,
        expected_host=expected_host,
        expected_api_key=expected_api_key,
    )


@pytest.mark.parametrize(
    "base_url",
    [
        "https://gateway.example/v1",
        "https://uploads.openai.com/v1",
        "https://openrouter.ai.evil.example/v1",
        "https://evilopenrouter.ai/v1",
    ],
)
@pytest.mark.parametrize("from_environment", [False, True], ids=["explicit", "environment"])
def test_custom_endpoint_requires_explicit_api_key(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
    base_url: str,
    from_environment: bool,
) -> None:
    """Provider credentials are never inferred for an unrelated canonical host."""
    _set_provider_keys(monkeypatch)
    if from_environment:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
        explicit_base_url = None
    else:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        explicit_base_url = base_url

    with pytest.raises(OpenAIError, match="explicit api_key"):
        client_type(model="gpt-4o", base_url=explicit_base_url)


@pytest.mark.parametrize(
    ("environment_base_url", "expected_base_url", "expected_api_key"),
    [
        ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1/", "openrouter-key"),
        ("https://openrouter\u3002ai/api/v1", "https://openrouter.ai/api/v1/", "openrouter-key"),
        ("https://api.openai.com/v1", "https://api.openai.com/v1/", "openai-key"),
    ],
)
async def test_environment_base_url_routes_matching_api_key(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
    environment_base_url: str,
    expected_base_url: str,
    expected_api_key: str,
) -> None:
    """The environment endpoint and Authorization credential resolve together."""
    monkeypatch.setenv("OPENAI_BASE_URL", environment_base_url)
    _set_provider_keys(monkeypatch)

    client = client_type(model="gpt-4o")

    await _assert_sdk_configuration(
        client,
        expected_base_url=expected_base_url,
        expected_api_key=expected_api_key,
    )


async def test_explicit_api_key_wins_for_custom_endpoint(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
) -> None:
    """A constructor credential is never replaced by an environment key."""
    _set_provider_keys(monkeypatch)

    client = client_type(
        model="gpt-4o",
        base_url="https://gateway.example/v1",
        api_key="explicit-key",
    )

    await _assert_sdk_configuration(client, expected_api_key="explicit-key")


def test_openrouter_endpoint_does_not_fall_back_to_openai_api_key(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
) -> None:
    """An OpenAI credential is not sent to OpenRouter when its key is missing."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(OpenAIError, match="OPENROUTER_API_KEY"):
        client_type(model="gpt-4o", base_url="https://openrouter.ai/api/v1")


def test_default_openai_endpoint_requires_openai_api_key(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
) -> None:
    """The default endpoint reports a missing OpenAI credential."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")

    with pytest.raises(OpenAIError, match="OPENAI_API_KEY"):
        client_type(model="gpt-4o")


@pytest.mark.parametrize(
    "base_url",
    [
        "https://evil.example@openrouter.ai/v1",
        "https://user:pass@openrouter.ai/v1",
        "https://openrouter.ai@evil.example/v1",
    ],
)
@pytest.mark.parametrize("from_environment", [False, True], ids=["explicit", "environment"])
def test_base_url_with_userinfo_is_rejected(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
    base_url: str,
    from_environment: bool,
) -> None:
    """Endpoint credentials cannot be overridden by URL userinfo."""
    _set_provider_keys(monkeypatch)
    if from_environment:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
        explicit_base_url = None
    else:
        explicit_base_url = base_url

    with pytest.raises(httpx.InvalidURL, match="userinfo"):
        client_type(model="gpt-4o", base_url=explicit_base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://openrouter.ai:bad/v1",
        "https://[::1",
        "//api.openai.com/v1",
        "ftp://api.openai.com/v1",
    ],
)
@pytest.mark.parametrize("api_key", ["explicit-key", None], ids=["explicit-key", "environment-key"])
def test_invalid_base_url_is_rejected(
    monkeypatch: MonkeyPatch,
    client_type: ClientType,
    base_url: str,
    api_key: str | None,
) -> None:
    """Invalid endpoints fail before a client can retain credentials."""
    _set_provider_keys(monkeypatch)

    with pytest.raises(httpx.InvalidURL):
        client_type(model="gpt-4o", base_url=base_url, api_key=api_key)
