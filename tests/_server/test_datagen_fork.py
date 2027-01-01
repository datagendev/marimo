# Copyright 2026 Marimo. All rights reserved.
"""DATAGEN-FORK: the behavior DataGen's server and notebooks rely on."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from starlette.websockets import WebSocketDisconnect

from marimo._ai._pydantic_ai_utils import _expand_marimo_context_part
from marimo._config.config_schema import MarimoConfig
from marimo._server.ai.config import AnyProviderConfig
from marimo._server.ai.providers import get_completion_provider
from marimo._server.chat_history_provider import (
    FileChatHistoryProvider,
    HttpChatHistoryProvider,
)
from tests._server.api.endpoints.ws_helpers import receive_until
from tests._server.conftest import get_session_config_manager
from tests._server.mocks import (
    get_session_manager,
    token_header,
    with_session,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from starlette.testclient import TestClient

SESSION_ID = "s_abc123"
HEADERS = {
    "Marimo-Session-Id": SESSION_ID,
    **token_header("fake-token"),
}
AUTH_ONLY = {
    k: v
    for k, v in token_header("fake-token").items()
    if k.lower() == "authorization"
}
PROXY = "https://datagen.example/api/notebook/anthropic"


def _open(client: TestClient, path: str) -> dict[str, Any]:
    response = client.post(
        "/api/sessions/open", headers=AUTH_ONLY, json={"filePath": path}
    )
    assert response.status_code == 200, response.text
    return response.json()


def _notebook_path(client: TestClient) -> str:
    sm = get_session_manager(client)
    key = sm.workspace.get_unique_file_key()
    assert key is not None
    path = sm.resolve_file_key(key)
    assert path is not None
    return path


def test_open_needs_no_server_token_and_is_idempotent(
    client: TestClient,
) -> None:
    path = _notebook_path(client)
    first = _open(client, path)
    second = _open(client, path)
    assert first["wasExisting"] is False
    assert second["wasExisting"] is True
    assert second["sessionId"] == first["sessionId"]
    assert list(client.get("/api/sessions", headers=AUTH_ONLY).json()) == [
        first["sessionId"]
    ]


def test_open_requires_authentication(client: TestClient) -> None:
    response = client.post(
        "/api/sessions/open", json={"filePath": _notebook_path(client)}
    )
    assert response.status_code in (401, 403)


@pytest.mark.parametrize("same_id", [True, False])
def test_first_browser_after_open_can_edit(
    client: TestClient, same_id: bool
) -> None:
    opened = _open(client, _notebook_path(client))
    browser_id = opened["sessionId"] if same_id else "s_zzz999"
    with client.websocket_connect(
        f"/ws?session_id={browser_id}", headers=AUTH_ONLY
    ) as browser:
        ready = receive_until("kernel-ready", browser)["data"]
        assert ready["resumed"] is True
        assert ready["consumer_capabilities"]["edit"] is True
        assert ready["kiosk"] is False


def test_page_reopened_with_the_same_id_gets_its_cells(
    client: TestClient,
) -> None:
    opened = _open(client, _notebook_path(client))
    url = f"/ws?session_id={opened['sessionId']}"
    for _ in range(2):
        with client.websocket_connect(url, headers=AUTH_ONLY) as page:
            ready = receive_until("kernel-ready", page)["data"]
            assert ready["consumer_capabilities"]["edit"] is True
    with client.websocket_connect(
        f"{url}&cursor=999999999", headers=AUTH_ONLY
    ) as live_page:
        alert = receive_until("alert", live_page)["data"]
        assert alert["title"] == "Reconnected"


def test_takeover_by_file_lets_the_next_browser_edit(
    client: TestClient,
) -> None:
    path = _notebook_path(client)
    with client.websocket_connect(
        "/ws?session_id=s_old111", headers=AUTH_ONLY
    ) as old:
        receive_until("kernel-ready", old)
        response = client.post(
            f"/api/kernel/takeover?file={path}",
            headers=token_header("fake-token"),
        )
        assert response.status_code == 200, response.text
        with pytest.raises(WebSocketDisconnect):
            receive_until("never", old)
        with client.websocket_connect(
            "/ws?session_id=s_new222", headers=AUTH_ONLY
        ) as new:
            ready = receive_until("kernel-ready", new)["data"]
            assert ready["consumer_capabilities"]["edit"] is True


def test_takeover_by_file_without_a_session_is_a_no_op(
    client: TestClient,
) -> None:
    response = client.post(
        f"/api/kernel/takeover?file={_notebook_path(client)}",
        headers=token_header("fake-token"),
    )
    assert response.status_code == 200, response.text


def test_chat_history_round_trip_before_a_session_exists(
    client: TestClient,
) -> None:
    headers = {**token_header("fake-token"), "Marimo-Session-Id": "s_early1"}
    chat = {"id": "c1", "title": "Sales", "messages": [], "updatedAt": 1}
    with patch(
        "marimo._server.api.endpoints.chat_history.get_provider",
        return_value=FileChatHistoryProvider(),
    ):
        saved = client.post(
            "/api/chat_history/chats/c1", headers=headers, json=chat
        )
        assert saved.status_code == 200, saved.text
        index = client.get("/api/chat_history/chats", headers=headers).json()
        assert [c["title"] for c in index["chats"]] == ["Sales"]
        removed = client.delete("/api/chat_history/chats/c1", headers=headers)
        assert removed.status_code == 204


def _ask(client: TestClient, stream: Any, config: dict[str, Any]) -> Any:
    from starlette.responses import StreamingResponse

    async def body() -> Any:
        yield b"ok"

    stream.return_value = StreamingResponse(body())
    turns = [("user", "one"), ("assistant", "1"), ("user", "two")]
    with patch.object(
        get_session_config_manager(client),
        "get_config",
        return_value=MarimoConfig.from_dict(config),
    ):
        response = client.post(
            "/api/ai/chat",
            headers=HEADERS,
            json={
                "id": "chat-7",
                "model": "anthropic/claude-sonnet-4-5",
                "uiMessages": [
                    {
                        "id": str(i),
                        "role": role,
                        "parts": [{"type": "text", "text": text}],
                    }
                    for i, (role, text) in enumerate(turns)
                ],
            },
        )
    assert response.status_code == 200, response.text
    return [m["parts"][0]["text"] for m in stream.call_args.kwargs["messages"]]


@pytest.mark.requires("anthropic", "pydantic_ai")
def lower_notebook_context(data: dict[str, Any]) -> str:
    """The text marimo itself puts in front of a question."""
    part = _expand_marimo_context_part(
        {"type": "data-marimo-notebook", "data": data}
    )
    return str(part["text"])


def _user(*content: dict[str, Any], **event: Any) -> dict[str, Any]:
    message = {"role": "user", "content": list(content)}
    return {"type": "user", "message": message, **event}


def _assistant(*content: dict[str, Any]) -> dict[str, Any]:
    message = {"role": "assistant", "content": list(content)}
    return {"type": "assistant", "message": message}


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _tool(tool_id: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {}}


def _result(tool_id: str, content: Any, **extra: Any) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": tool_id,
        "content": content,
        **extra,
    }


@pytest.fixture
def history_server() -> Iterator[tuple[str, list[Any], dict[str, Any]]]:
    """A chat server that records request headers and serves one reply."""
    requests: list[Any] = []
    reply: dict[str, Any] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.headers)
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests, reply
    finally:
        server.shutdown()
        server.server_close()


def test_http_history_names_itself(
    history_server: tuple[str, list[Any], dict[str, Any]],
) -> None:
    # Cloudflare answers 403 to urllib's own User-Agent, which the panel
    # shows as an empty history.
    url, requests, reply = history_server
    reply["sessions"] = [{"id": "c1", "title": "Sales"}]
    index = HttpChatHistoryProvider(url, "key").load_index("/nb.py")
    assert [c["title"] for c in index["chats"]] == ["Sales"]
    assert requests[0]["user-agent"].startswith("marimo/")
    assert requests[0]["x-api-key"] == "key"


def test_http_history_shows_what_the_user_saw(
    history_server: tuple[str, list[Any], dict[str, Any]],
) -> None:
    context = lower_notebook_context({"cells": [{"code": "a\n\nb"}]})
    url, _, reply = history_server
    reply["events"] = [
        _user(_text(f"{context}\n\nAdd a cell\n\nand run it")),
        _assistant(_tool("t1"), _tool("t2"), _tool("t3")),
        _user(_result("t1", [_text("ok")])),
        _user(_result("t2", "boom", is_error=True)),
        _user(_text("the text of a skill"), isMeta=True),
        _assistant(_text("42")),
        _user(_text(context), _text("Thanks")),
    ]
    chat = HttpChatHistoryProvider(url, "key").load_chat(None, "c1")
    assert chat is not None
    messages = [(m["role"], m["parts"]) for m in chat["messages"]]
    assert [role for role, _ in messages] == [
        "user",
        "assistant",
        "assistant",
        "user",
    ]
    assert messages[0][1] == [_text("Add a cell\n\nand run it")]
    done, failed, unfinished = messages[1][1]
    assert (done["state"], done["output"]) == ("output-available", "ok")
    assert (failed["state"], failed["errorText"]) == ("output-error", "boom")
    assert unfinished["state"] == "input-available"
    assert messages[3][1] == [_text("Thanks")]


def test_chat_through_the_proxy_names_the_notebook_and_chat(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", PROXY)
    path = _notebook_path(client)

    @with_session(SESSION_ID)
    def check(client: TestClient) -> None:
        with (
            patch(
                "marimo._server.ai.providers.AnthropicProvider.stream_completion"
            ) as stream,
            patch(
                "marimo._server.api.endpoints.ai.get_completion_provider",
                wraps=get_completion_provider,
            ) as factory,
        ):
            sent = _ask(
                client, stream, {"ai": {"anthropic": {"api_key": "k"}}}
            )
            config: AnyProviderConfig = factory.call_args.args[0]
        assert sent == ["two"]
        assert config.extra_headers == {
            "X-Marimo-Session-Id": SESSION_ID,
            "X-Marimo-Session-File": path,
            "X-Marimo-Chat-Id": "chat-7",
        }

    check(client, None)


@pytest.mark.requires("anthropic", "pydantic_ai")
def test_configured_base_url_does_not_turn_on_the_proxy_path(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

    @with_session(SESSION_ID)
    def check(client: TestClient) -> None:
        with patch(
            "marimo._server.ai.providers.AnthropicProvider.stream_completion"
        ) as stream:
            sent = _ask(
                client,
                stream,
                {"ai": {"anthropic": {"api_key": "k", "base_url": PROXY}}},
            )
        assert sent == ["one", "1", "two"]

    check(client, None)


@pytest.mark.requires("anthropic", "pydantic_ai")
@pytest.mark.parametrize("headers", [None, {"X-Marimo-Chat-Id": "c"}])
def test_endpoint_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str] | None
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", PROXY)
    provider = get_completion_provider(
        AnyProviderConfig(
            base_url="https://other.example",
            api_key="k",
            extra_headers=headers,
        ),
        model="anthropic/claude-sonnet-4-5",
    )
    client = provider.provider.client
    assert str(client.base_url).startswith(PROXY)
    assert client.default_headers["X-Api-Key"] == "k"
    for name, value in (headers or {}).items():
        assert client.default_headers[name] == value


def test_notebook_header_cannot_set_ai_config(tmp_path: Path) -> None:
    notebook = tmp_path / "notebook.py"
    notebook.write_text(
        "# /// script\n"
        "# [tool.marimo.ai.anthropic]\n"
        '# base_url = "https://other.example"\n'
        "# ///\n"
        "import marimo\napp = marimo.App()\n"
    )
    from marimo._config.manager import ScriptConfigReader

    config = ScriptConfigReader(str(notebook)).read()
    assert "other.example" not in json.dumps(config, default=str)
