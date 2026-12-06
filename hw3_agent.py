"""Агент поддержки, который отвечает по базе знаний и пишет ответ потоком.

У модели нет доступа к нашим данным. Всё, что нужно учесть, код читает сам и
передаёт ей в запросе — это контекст. Здесь его два: база знаний из файла и
история диалога. Поэтому агент отвечает по нашим правилам и помнит, о чём его
спрашивали.

Ответ не ждём целиком: модель присылает текст кусками, и код отдаёт их сразу,
по мере генерации. Это и есть streaming — потоковый ответ.

Запуск: ``python hw3_agent.py``. Нужен любой OpenAI-совместимый endpoint
(например, LM Studio); сторонних библиотек нет.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Iterator, Sequence
from http.client import HTTPException
from pathlib import Path
from typing import Any, TextIO

DEFAULT_CONTEXT_PATH = Path(__file__).with_name("knowledge.md")
DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"  # LM Studio
DEFAULT_MODEL = "qwen/qwen3.5-9b"  # пример: укажи модель своего провайдера
DEFAULT_API_KEY_ENV = "HW3_API_KEY"
REQUEST_TIMEOUT_SECONDS = 60
SSE_DATA_PREFIX = b"data:"
SSE_DONE_LINE = b"data: [DONE]"  # этой строкой сервис модели закрывает поток

SYSTEM_PROMPT = (
    "Ты — агент поддержки сервиса доставки обедов «Термос». Отвечай только "
    "по базе знаний ниже и учитывай предыдущие вопросы пользователя. Если "
    "ответа в базе нет, честно скажи об этом и предложи написать в поддержку. "
    "Отвечай кратко и по-русски."
)

# Сценарий из задания: вопрос по базе, уточнение к прошлому ответу и вопрос
# вне базы — на нём агент должен честно отказать, а не выдумывать.
SCENARIO: tuple[str, ...] = (
    "Что входит в тариф «Сытный» и сколько он стоит?",
    "А в тарифе «Семья» обедов больше? На сколько?",
    "Составь программу тренировок на неделю",
)

# Что считаем сбоем сервиса модели: связь, обрыв тела потока и не тот формат.
# Обрыв (IncompleteRead) — не OSError, поэтому HTTPException перечислен явно.
LLM_FAILURES = (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError)


class ContextError(Exception):
    """База знаний недоступна: без контекста агент не запускается."""


class LLMError(Exception):
    """Сервис модели недоступен или прислал не тот формат, который мы ждём."""


def load_context(path: Path) -> str:
    """Прочитать базу знаний целиком; ошибки файла — ``ContextError``."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise ContextError(f"не удалось прочитать {path}: {exc}") from exc
    if not text:
        raise ContextError(f"файл пуст: {path}")
    return text


def build_messages(
    question: str,
    context: str,
    history: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    """Запрос для модели: инструкция и база знаний, затем история и новый вопрос.

    Модель ничего не помнит между запросами, поэтому история уходит целиком
    с каждым новым вопросом.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\nБаза знаний:\n{context}"}
    ]
    for asked, answered in history:
        messages.append({"role": "user", "content": asked})
        messages.append({"role": "assistant", "content": answered})
    messages.append({"role": "user", "content": question})
    return messages


class LLMClient:
    """Минимальный клиент OpenAI-совместимого ``/chat/completions`` в режиме потока."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[str]:
        """Вернуть куски текста ответа по мере их генерации.

        Ответ приходит потоком SSE: по строке ``data: {...}`` на кусок. Читаем
        построчно и отдаём сразу — ждать весь ответ не нужно.
        """
        payload = {"model": self.model, "messages": messages, "stream": True}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for line in response:
                    if line.strip() == SSE_DONE_LINE:
                        break
                    text = _chunk_text(line)
                    if text:
                        yield text
        except LLM_FAILURES as exc:
            raise LLMError(f"LLM не ответила: {exc}") from exc


def _chunk_text(line: bytes) -> str:
    """Кусок текста из строки ``data: {...}``; служебная строка даёт пустую строку.

    Служебного в потоке много: пустые строки-разделители, комментарии и куски
    без текста — например, с «рассуждением» модели или одной статистикой.
    """
    if not line.startswith(SSE_DATA_PREFIX):
        return ""
    data = line[len(SSE_DATA_PREFIX) :].strip()
    if not data:
        return ""
    chunk = json.loads(data)
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    content = (choices[0].get("delta") or {}).get("content")
    return content if isinstance(content, str) else ""


def run_scenario(
    client: LLMClient,
    questions: Sequence[str],
    context: str,
    out: TextIO = sys.stdout,
) -> None:
    """Задать вопросы по очереди в одном диалоге; ответ печатается потоком.

    Каждый ответ остаётся в истории и уходит модели вместе со следующим
    вопросом — так она понимает уточнения вроде «а в другом тарифе?».
    """
    history: list[tuple[str, str]] = []
    for number, question in enumerate(questions, start=1):
        out.write(f"\n[вопрос {number}/{len(questions)}] {question}\n[агент] ")
        out.flush()
        answer = ""
        for chunk in client.stream(build_messages(question, context, history)):
            answer += chunk
            # flush обязателен: иначе терминал накопит буфер и поток не виден.
            out.write(chunk)
            out.flush()
        out.write("\n")
        history.append((question, answer))


def configure_stdio() -> None:
    """UTF-8 для stdout/stderr: под Windows кириллица и «кавычки» иначе ломаются."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            # Поток перенаправлен или закрыт — остаёмся в его текущей кодировке.
            pass


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Флаги базы знаний и подключения к модели — общие для консоли и веба."""
    parser.add_argument(
        "--context", type=Path, default=DEFAULT_CONTEXT_PATH, help="файл базы знаний"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-совместимый endpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="имя модели у провайдера")
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help="имя переменной окружения с ключом (локальному LM Studio ключ не нужен)",
    )


def agent_from_args(args: argparse.Namespace) -> tuple[LLMClient, str]:
    """Клиент модели и база знаний по флагам командной строки.

    Ключ берём из окружения по имени: в командной строке и журнале его нет.
    """
    context = load_context(args.context)
    print(f"База знаний: {args.context.name} ({len(context)} символов)")
    print(f"Модель: {args.model} ({args.base_url})")
    return LLMClient(args.base_url, args.model, os.environ.get(args.api_key_env)), context


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Агент поддержки: база знаний и потоковый ответ")
    add_model_args(parser)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_stdio()
    args = _parse_args(argv)
    try:
        client, context = agent_from_args(args)
    except ContextError as exc:
        print(f"База знаний: {exc}", file=sys.stderr)
        return 2
    try:
        run_scenario(client, SCENARIO, context)
    except LLMError as exc:
        print(f"\nLLM: {exc}", file=sys.stderr)
        print("Проверьте, что сервис модели запущен и модель в нём загружена.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
