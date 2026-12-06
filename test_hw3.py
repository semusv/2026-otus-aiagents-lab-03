"""Тесты без сети и ключей: база знаний — файлы в temp pytest, ответы модели подменяет сценарий."""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.request
from collections.abc import Iterator, Sequence
from http.client import IncompleteRead
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from hw3_agent import (
    SYSTEM_PROMPT,
    ContextError,
    LLMClient,
    LLMError,
    build_messages,
    load_context,
    main,
    run_scenario,
)
from hw3_web import ChatRequest, TurnIn, create_app, sse_frames

SERVER_TIMEOUT_S = 10.0
DONE = b"data: [DONE]\n\n"


class FakeHTTP:
    """Подмена ``urllib.request.urlopen``: ответы — по сценарию, запросы — записываются."""

    def __init__(self) -> None:
        self.replies: list[bytes] = []
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(json.loads(request.data))
        if not self.replies:
            raise AssertionError("FakeHTTP: сценарий закончился")
        return io.BytesIO(self.replies.pop(0))


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHTTP:
    fake = FakeHTTP()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


class FakeClient:
    """Клиент-заглушка: отвечает по сценарию и запоминает запросы; в сеть не ходит."""

    def __init__(self, *answers: Sequence[str] | Exception) -> None:
        self.answers = answers
        self.requests: list[list[dict[str, Any]]] = []

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[str]:
        self.requests.append(messages)
        answer = self.answers[len(self.requests) - 1]
        if isinstance(answer, Exception):
            raise answer
        yield from answer


def _line(delta: dict[str, Any], *, choices: bool = True) -> bytes:
    """Строка потока SSE с куском ответа; ``choices=False`` — служебный кусок."""
    body: dict[str, Any] = {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    if not choices:
        body["choices"] = []
    return b"data: " + json.dumps(body, ensure_ascii=False).encode("utf-8") + b"\n\n"


def _text(text: str) -> bytes:
    return _line({"content": text})


def _frame(event: str, text: str) -> bytes:
    """Ожидаемый кадр SSE: строка события и JSON с текстом."""
    data = json.dumps({"text": text}, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n".encode()


def _client() -> LLMClient:
    return LLMClient("http://offline.invalid/v1", "scripted")


def _messages() -> list[dict[str, Any]]:
    return build_messages("вопрос", "БАЗА")


def test_load_context_reads_file(tmp_path: Path) -> None:
    path = tmp_path / "kb.md"
    path.write_text("  Тариф «Лайт»: 5 обедов.  \n\n", encoding="utf-8")

    assert load_context(path) == "Тариф «Лайт»: 5 обедов."


def test_load_context_rejects_missing_and_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.md"
    empty.write_text(" \n", encoding="utf-8")

    with pytest.raises(ContextError, match="не удалось прочитать"):
        load_context(tmp_path / "missing.md")
    with pytest.raises(ContextError, match="файл пуст"):
        load_context(empty)


def test_client_streams_chunks_in_order(http: FakeHTTP) -> None:
    # Один запрос — одно тело: куски идут в нём подряд, как их шлёт сервер.
    http.replies = [_text("При") + _text("вет") + _text("!") + DONE]

    assert list(_client().stream(_messages())) == ["При", "вет", "!"]
    # Поток запрошен явно: без stream=true сервер вернул бы обычный JSON.
    assert http.requests[0]["stream"] is True
    assert http.requests[0]["messages"] == _messages()


def test_client_ignores_service_lines(http: FakeHTTP) -> None:
    http.replies = [
        b": ping\n\n"  # комментарий-«пинг»
        + _line({"reasoning_content": "сначала подумаю"})  # рассуждение — не ответ
        + _line({"role": "assistant"})  # кусок без текста
        + _line({}, choices=False)  # служебный кусок: например, статистика
        + _text("Ответ")
        + DONE
        + _text("после конца потока")
    ]

    # [DONE] закрывает поток: строка после него уже не читается.
    assert list(_client().stream(_messages())) == ["Ответ"]


def test_model_failures_are_readable_errors(
    http: FakeHTTP, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.replies = ["data: {не JSON}\n\n".encode()]
    with pytest.raises(LLMError, match="LLM не ответила"):
        list(_client().stream(_messages()))

    # timeout приходит ключевым словом: заглушка должна его принять, иначе
    # вместо OSError проверялся бы её собственный TypeError.
    def refuse(*_: object, **__: object) -> io.BytesIO:
        raise OSError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(LLMError, match="Connection refused"):
        list(_client().stream(_messages()))

    # Обрыв тела потока — не OSError: без явного HTTPException он прошёл бы трейсбеком.
    def cut(*_: object, **__: object) -> io.BytesIO:
        raise IncompleteRead(b"")

    monkeypatch.setattr(urllib.request, "urlopen", cut)
    with pytest.raises(LLMError, match="IncompleteRead"):
        list(_client().stream(_messages()))


def test_scenario_sends_context_and_history() -> None:
    client = FakeClient(["Пять", " обедов."], ["Десять", "."])

    out = io.StringIO()
    run_scenario(client, ["что в «Лайте»?", "а в «Сытном»?"], "БАЗА", out)

    assert "[агент] Пять обедов." in out.getvalue()
    assert "[агент] Десять." in out.getvalue()
    first, second = client.requests
    # База знаний уходит с каждым вопросом, история — начиная со второго.
    assert SYSTEM_PROMPT in first[0]["content"] and "БАЗА" in first[0]["content"]
    assert first[0] == second[0]
    assert [message["role"] for message in second[1:]] == ["user", "assistant", "user"]
    assert [message["content"] for message in second[1:]] == [
        "что в «Лайте»?",
        "Пять обедов.",
        "а в «Сытном»?",
    ]


def test_main_returns_2_when_context_is_unavailable(
    http: FakeHTTP, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--context", "missing.md"]) == 2

    assert "База знаний: не удалось прочитать" in capsys.readouterr().err
    assert http.requests == []  # до модели дело не дошло


def test_sse_frames_carry_tokens_and_model_error() -> None:
    body = ChatRequest(question="привет", history=[TurnIn(question="вопрос", answer="ответ")])

    client = FakeClient(["При", "вет"])
    assert list(sse_frames(client, body, "БАЗА")) == [
        _frame("token", "При"),
        _frame("token", "вет"),
    ]
    assert client.requests[0][1]["content"] == "вопрос"  # история ушла вместе с вопросом

    frames = list(sse_frames(FakeClient(LLMError("сервис недоступен")), body, "БАЗА"))
    assert frames == [_frame("error", "сервис недоступен")]


@pytest.fixture
def server_url() -> Iterator[str]:
    """Временный сервер на порту 0: свободный порт выбирает ОС, канонический не трогаем."""
    config = uvicorn.Config(
        create_app(FakeClient(["При", "вет"]), "БАЗА"),
        host="127.0.0.1",
        port=0,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + SERVER_TIMEOUT_S
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started, "сервер не стартовал"
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    # В фоновом потоке сигналов нет: останавливаем только флагом, иначе join висит.
    server.should_exit = True
    thread.join(timeout=SERVER_TIMEOUT_S)


def test_chat_endpoint_streams_sse(server_url: str) -> None:
    request = urllib.request.Request(
        server_url + "/api/chat",
        data=json.dumps({"question": "привет", "history": []}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=SERVER_TIMEOUT_S) as response:
        assert response.status == 200
        assert response.headers["Content-Type"].startswith("text/event-stream")
        assert response.headers["Cache-Control"] == "no-cache"
        body = response.read()

    assert body == _frame("token", "При") + _frame("token", "вет")
    with urllib.request.urlopen(server_url + "/", timeout=SERVER_TIMEOUT_S) as page:
        assert "Агент поддержки" in page.read().decode("utf-8")
