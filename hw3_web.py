"""Веб-режим: страница чата и потоковый ответ агента в браузере.

Ответ идёт по Server-Sent Events (SSE): сервер держит соединение открытым и
шлёт события строками ``event:`` и ``data:``, а браузер показывает их сразу,
не дожидаясь конца ответа.

Запуск: ``uv run python hw3_web.py`` → http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.sse import EventSourceResponse, format_sse_event
from pydantic import BaseModel

from hw3_agent import (
    ContextError,
    LLMClient,
    LLMError,
    add_model_args,
    agent_from_args,
    build_messages,
    configure_stdio,
)

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
PAGE_FILE = Path(__file__).with_name("hw3_index.html")
EVENT_TOKEN = "token"
EVENT_ERROR = "error"
# Без этих заголовков прокси копит события и отдаёт их пачкой — поток не виден.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class TurnIn(BaseModel):
    """Прошедший шаг диалога: вопрос и ответ агента на него."""

    question: str
    answer: str


class ChatRequest(BaseModel):
    """Новый вопрос и история диалога: браузер присылает её сам, сервер не хранит."""

    question: str
    history: list[TurnIn] = []


def _sse(event: str, text: str) -> bytes:
    return format_sse_event(event=event, data_str=json.dumps({"text": text}, ensure_ascii=False))


def sse_frames(client: LLMClient, body: ChatRequest, context: str) -> Iterator[bytes]:
    """Ответ агента как кадры SSE: по кадру на кусок текста.

    Статус ответа уже отправлен, поэтому сбой модели тоже уходит событием:
    иначе браузер получит оборванный поток без объяснения.
    """
    history = [(turn.question, turn.answer) for turn in body.history]
    try:
        for chunk in client.stream(build_messages(body.question, context, history)):
            yield _sse(EVENT_TOKEN, chunk)
    except LLMError as exc:
        yield _sse(EVENT_ERROR, str(exc))


def create_app(client: LLMClient, context: str) -> FastAPI:
    """Приложение с одним агентом: страница чата и потоковый эндпоинт."""
    app = FastAPI(title="Агент поддержки «Термос»", redoc_url=None)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(PAGE_FILE.read_text(encoding="utf-8"))

    # response_class не ставим: эндпоинт сам возвращает готовый Response.
    @app.post("/api/chat")
    def chat(body: ChatRequest) -> EventSourceResponse:
        """Ответ агента потоком SSE-событий."""
        return EventSourceResponse(sse_frames(client, body, context), headers=SSE_HEADERS)

    return app


def main(argv: Sequence[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description="Веб-режим агента поддержки")
    add_model_args(parser)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="порт веб-сервера")
    args = parser.parse_args(argv)
    try:
        client, context = agent_from_args(args)
    except ContextError as exc:
        print(f"База знаний: {exc}", file=sys.stderr)
        return 2

    print(f"Страница: http://{HOST}:{args.port}")
    uvicorn.run(create_app(client, context), host=HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
