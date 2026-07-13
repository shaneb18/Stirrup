"""Tests for secure web-page fetching."""

import socket
import threading
import time
from collections.abc import Awaitable
from typing import Any, cast

import httpx
import pytest
from pytest import MonkeyPatch
from tenacity import wait_none

from stirrup.core.models import Tool, ToolResult
from stirrup.tools import web
from stirrup.tools.web import (
    FetchWebPageParams,
    WebFetchMetadata,
    _get_fetch_web_page_tool,
)


async def run_web_fetch_tool(
    tool: Tool[FetchWebPageParams, WebFetchMetadata],
    url: str,
) -> ToolResult[WebFetchMetadata]:
    result = tool.executor(FetchWebPageParams(url=url))
    return await cast(Awaitable[ToolResult[WebFetchMetadata]], result)


def mock_public_dns(monkeypatch: MonkeyPatch) -> None:
    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        del host
        return [(socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


async def test_web_fetch_returns_tool_error_for_local_file_path() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, request=request, text="<html>unused</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "/home/user/stageplot/preview.png")

    assert requests == []
    assert result.success is False
    assert result.metadata is not None
    assert result.metadata.pages_fetched == ["/home/user/stageplot/preview.png"]
    assert "only supports absolute http:// or https:// URLs" in result.content


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com:not-a-port/page",
        "http://93.184.216.34:65536/page",
    ],
)
async def test_web_fetch_returns_tool_error_for_malformed_url(url: str) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, request=request, text="<html>unused</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, url)

    assert result.success is False
    assert requests == []


async def test_web_fetch_still_fetches_absolute_http_urls(monkeypatch: MonkeyPatch) -> None:
    mock_public_dns(monkeypatch)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/page")

    assert [str(request.url) for request in requests] == ["https://93.184.216.34/page"]
    assert result.success is True
    assert result.metadata is not None
    assert result.metadata.pages_fetched == ["https://example.com/page"]


async def test_web_fetch_connects_to_validated_ip_with_original_host_and_sni(monkeypatch: MonkeyPatch) -> None:
    resolution_calls: list[tuple[str, int]] = []

    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        resolution_calls.append((host, port))
        return [
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.35", port)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com:8443/page")

    assert result.success is True
    assert resolution_calls == [("example.com", 8443)]
    assert len(requests) == 1
    assert requests[0].url.host == "93.184.216.35"
    assert requests[0].headers["host"] == "example.com:8443"
    assert requests[0].headers["connection"] == "close"
    assert requests[0].extensions["sni_hostname"] == "example.com"


async def test_web_fetch_tries_the_next_validated_address_after_connection_failure(
    monkeypatch: MonkeyPatch,
) -> None:
    resolution_calls = 0

    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        nonlocal resolution_calls
        del host
        resolution_calls += 1
        return [
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.35", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectError("first address unavailable", request=request)
        return httpx.Response(
            200,
            request=request,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/page")

    assert result.success is True
    assert resolution_calls == 1
    assert [request.url.host for request in requests] == ["93.184.216.34", "93.184.216.35"]
    assert [request.headers["host"] for request in requests] == ["example.com", "example.com"]
    assert [request.extensions["sni_hostname"] for request in requests] == ["example.com", "example.com"]


async def test_web_fetch_retries_transient_failure_without_resolving_again(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(web, "WEB_FETCH_RETRY_WAIT", wait_none())
    resolution_calls = 0

    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        nonlocal resolution_calls
        del host
        resolution_calls += 1
        return [(socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ConnectError("temporary connection failure", request=request)
        return httpx.Response(
            200,
            request=request,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/page")

    assert result.success is True
    assert resolution_calls == 1
    assert [request.url.host for request in requests] == ["93.184.216.34", "93.184.216.34"]


async def test_web_fetch_retries_every_validated_address_before_failing(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(web, "WEB_FETCH_RETRY_WAIT", wait_none())
    resolution_calls = 0

    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        nonlocal resolution_calls
        del host
        resolution_calls += 1
        return [
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.35", port)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.36", port)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.37", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) % 2:
            raise httpx.ConnectError("address unavailable", request=request)
        raise httpx.ReadTimeout("address timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/page")

    assert result.success is False
    assert resolution_calls == 1
    assert [request.url.host for request in requests] == 3 * [
        "93.184.216.34",
        "93.184.216.35",
        "93.184.216.36",
        "93.184.216.37",
    ]


async def test_web_fetch_tries_public_ipv4_and_ipv6_addresses_in_resolver_order(
    monkeypatch: MonkeyPatch,
) -> None:
    public_ipv6 = "2606:2800:220:1:248:1893:25c8:1946"

    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[
        tuple[
            socket.AddressFamily,
            socket.SocketKind,
            int,
            str,
            tuple[str, int] | tuple[str, int, int, int],
        ]
    ]:
        del host
        return [
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.35", port)),
            (socket.AF_INET6, type, socket.IPPROTO_TCP, "", (public_ipv6, port, 0, 0)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host != "93.184.216.34":
            raise httpx.ConnectError("address unavailable", request=request)
        return httpx.Response(
            200,
            request=request,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/page")

    assert result.success is True
    assert [request.url.host for request in requests] == ["93.184.216.35", public_ipv6, "93.184.216.34"]


async def test_web_fetch_does_not_try_another_address_after_http_error(monkeypatch: MonkeyPatch) -> None:
    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        del host
        return [
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.35", port)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        status_code = 503 if request.url.host == "93.184.216.35" else 200
        return httpx.Response(status_code, request=request, text="<html>response</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/page")

    assert result.success is False
    assert [request.url.host for request in requests] == ["93.184.216.35"]


async def test_web_fetch_does_not_share_cookies_between_logical_hosts(monkeypatch: MonkeyPatch) -> None:
    mock_public_dns(monkeypatch)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        headers = {"Set-Cookie": "session=first-host; Path=/"} if len(requests) == 1 else {}
        return httpx.Response(
            200,
            request=request,
            headers=headers,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        client.cookies.set("preexisting", "client-cookie", domain="93.184.216.34")
        tool = _get_fetch_web_page_tool(client)
        first_result = await run_web_fetch_tool(tool, "https://first.example/page")
        second_result = await run_web_fetch_tool(tool, "https://second.example/page")

    assert first_result.success is True
    assert second_result.success is True
    assert [request.headers["host"] for request in requests] == ["first.example", "second.example"]
    assert [request.headers.get("cookie") for request in requests] == [None, None]
    assert list(client.cookies.jar) == []


async def test_web_fetch_clients_ignore_environment_proxies(monkeypatch: MonkeyPatch) -> None:
    mock_public_dns(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    client_configs: list[dict[str, object]] = []
    real_async_client = httpx.AsyncClient

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    def recording_async_client(**kwargs: object) -> httpx.AsyncClient:
        client_configs.append(kwargs)
        return real_async_client(transport=httpx.MockTransport(handler), **cast(Any, kwargs))

    monkeypatch.setattr(web.httpx, "AsyncClient", recording_async_client)

    provider = web.WebToolProvider(brave_api_key="test-key")
    async with provider:
        pass

    tool = _get_fetch_web_page_tool()
    result = await run_web_fetch_tool(tool, "https://example.com/page")

    assert result.success is True
    assert len(client_configs) == 3
    assert sum(config.get("trust_env") is False for config in client_configs) == 2
    assert sum("trust_env" not in config for config in client_configs) == 1
    search_config = next(config for config in client_configs if "trust_env" not in config)
    assert search_config.get("follow_redirects") is True


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "10.0.0.1",
        "169.254.169.254",
        "192.88.99.2",
        "224.0.0.1",
        "240.0.0.1",
        "0.0.0.0",
        "[::1]",
        "[fd00::1]",
        "[fe80::1]",
        "[ff02::1]",
        "[2001:db8::1]",
        "[fec0::1]",
        "[4000::1]",
        "[::]",
    ],
)
async def test_web_fetch_rejects_non_public_ip_literals(host: str) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, request=request, text="<html>blocked</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, f"http://{host}/secret")

    assert result.success is False
    assert requests == []


async def test_web_fetch_rejects_hostname_resolving_to_private_address(monkeypatch: MonkeyPatch) -> None:
    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        del host
        return [
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("10.0.0.8", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, request=request, text="<html>blocked</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://internal.example/secret")

    assert result.success is False
    assert requests == []


async def test_web_fetch_rejects_mixed_public_and_ipv6_site_local_resolution(
    monkeypatch: MonkeyPatch,
) -> None:
    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[
        tuple[
            socket.AddressFamily,
            socket.SocketKind,
            int,
            str,
            tuple[str, int] | tuple[str, int, int, int],
        ]
    ]:
        del host
        return [
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port)),
            (socket.AF_INET6, type, socket.IPPROTO_TCP, "", ("fec0::1", port, 0, 0)),
            (socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.35", port)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, request=request, text="<html>blocked</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://mixed.example/secret")

    assert result.success is False
    assert requests == []


async def test_web_fetch_validates_redirect_destinations(monkeypatch: MonkeyPatch) -> None:
    mock_public_dns(monkeypatch)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(302, request=request, headers={"Location": "http://127.0.0.1/secret"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/redirect")

    assert result.success is False
    assert [str(request.url) for request in requests] == ["https://93.184.216.34/redirect"]


async def test_web_fetch_returns_tool_error_when_dns_resolution_fails(monkeypatch: MonkeyPatch) -> None:
    def getaddrinfo(host: str, port: int, *, type: socket.SocketKind) -> list[object]:
        del host, port, type
        raise socket.gaierror("host not found")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, request=request, text="<html>blocked</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://missing.example/page")

    assert result.success is False
    assert requests == []


async def test_web_fetch_bounds_dns_resolution_by_provider_timeout(monkeypatch: MonkeyPatch) -> None:
    release_resolver = threading.Event()

    def getaddrinfo(
        host: str,
        port: int,
        *,
        type: socket.SocketKind,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        del host
        release_resolver.wait(timeout=0.4)
        return [(socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            text="<html><body><main><p>Example body</p></main></body></html>",
        )

    real_async_client = httpx.AsyncClient

    def mock_async_client(**kwargs: object) -> httpx.AsyncClient:
        return real_async_client(transport=httpx.MockTransport(handler), **cast(Any, kwargs))

    monkeypatch.setattr(web.httpx, "AsyncClient", mock_async_client)
    started_at = time.perf_counter()

    try:
        async with web.WebToolProvider(timeout=0.05) as tools:
            tool = next(tool for tool in tools if tool.name == "fetch_web_page")
            result = await run_web_fetch_tool(tool, "https://example.com/page")
    finally:
        release_resolver.set()

    elapsed = time.perf_counter() - started_at
    assert result.success is False
    assert elapsed < 0.2
    assert requests == []
    assert "Timed out resolving destination host" in result.content


async def test_web_fetch_limits_redirects_to_ten(monkeypatch: MonkeyPatch) -> None:
    mock_public_dns(monkeypatch)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        redirect_number = int(request.url.path.removeprefix("/redirect/"))
        return httpx.Response(
            302,
            request=request,
            headers={"Location": f"/redirect/{redirect_number + 1}"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tool = _get_fetch_web_page_tool(client)
        result = await run_web_fetch_tool(tool, "https://example.com/redirect/0")

    assert result.success is False
    assert len(requests) == 11
