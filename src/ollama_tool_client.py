"""Client minimal pour les appels d'outils natifs d'Ollama en P7."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import socket
import time
from typing import Any, Mapping, Sequence
from urllib import error, request

from ollama_client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMConfigurationError,
    LLMResponseError,
    LLMUnavailableError,
)


@dataclass(frozen=True)
class NativeToolCall:
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class NativeToolResponse:
    tool_calls: tuple[NativeToolCall, ...]
    model: str
    duration_seconds: float


class _NoRedirectHandler(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise error.HTTPError(req.full_url, code, "Redirection refusée.", headers, fp)


def _validate_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    if not messages or len(messages) > 4:
        raise LLMConfigurationError("Le nombre de messages natifs est invalide.")
    validated: list[dict[str, str]] = []
    total_length = 0
    for message in messages:
        if set(message) != {"role", "content"}:
            raise LLMConfigurationError("Un message natif possède un schéma invalide.")
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user"} or not isinstance(content, str) or not content.strip():
            raise LLMConfigurationError("Un message natif possède un contenu invalide.")
        total_length += len(content)
        validated.append({"role": role, "content": content})
    if total_length > 16_000:
        raise LLMConfigurationError("Les messages natifs dépassent la taille autorisée.")
    return validated


def _validate_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not 1 <= len(tools) <= 2:
        raise LLMConfigurationError("Un ou deux outils natifs sont requis.")
    validated: list[dict[str, Any]] = []
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Mapping) or set(tool) != {"type", "function"}:
            raise LLMConfigurationError("Un outil natif possède un schéma invalide.")
        function = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, Mapping):
            raise LLMConfigurationError("Un outil natif doit être une fonction.")
        if set(function) != {"name", "description", "parameters"}:
            raise LLMConfigurationError("Une fonction native possède des clés invalides.")
        name = function.get("name")
        description = function.get("description")
        parameters = function.get("parameters")
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or not isinstance(description, str)
            or not description
            or not isinstance(parameters, Mapping)
        ):
            raise LLMConfigurationError("Une définition d'outil natif est invalide.")
        names.add(name)
        validated.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": dict(parameters),
                },
            }
        )
    return validated


class OllamaNativeToolClient:
    """POST /api/chat avec `tools`, sans `format`, proxy ou redirection."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = 30.0,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        if base_url != DEFAULT_BASE_URL:
            raise LLMConfigurationError("Le client natif exige la boucle locale configurée.")
        if model != DEFAULT_MODEL:
            raise LLMConfigurationError(f"Le seul modèle autorisé est {DEFAULT_MODEL}.")
        if timeout_seconds <= 0 or timeout_seconds > 120:
            raise LLMConfigurationError("Le délai natif doit être compris entre 0 et 120 s.")
        self.base_url = base_url
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.options = dict(
            options
            or {
                "temperature": 0.3,
                "seed": 42,
                "top_p": 0.9,
                "top_k": 40,
                "num_ctx": 2048,
                "num_predict": 128,
                "num_thread": 4,
            }
        )
        self._opener = request.build_opener(request.ProxyHandler({}), _NoRedirectHandler())

    def chat_with_tools(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tools: Sequence[Mapping[str, Any]],
    ) -> NativeToolResponse:
        payload = {
            "model": self.model,
            "messages": _validate_messages(messages),
            "tools": _validate_tools(tools),
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "options": self.options,
        }
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = request.Request(
            f"{self.base_url}/api/chat",
            data=encoded,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with self._opener.open(http_request, timeout=self.timeout_seconds) as response:
                status = response.getcode()
                body = response.read()
        except error.HTTPError as exc:
            exc.close()
            raise LLMResponseError(f"Ollama a retourné une erreur HTTP {exc.code}.") from None
        except (error.URLError, TimeoutError, socket.timeout, ConnectionError, OSError):
            raise LLMUnavailableError("Le service Ollama local est indisponible.") from None
        duration = time.monotonic() - started
        if status != 200:
            raise LLMResponseError(f"Ollama a retourné une erreur HTTP {status}.")
        try:
            decoded = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise LLMResponseError("Ollama a retourné un JSON natif invalide.") from None
        message = decoded.get("message") if isinstance(decoded, dict) else None
        raw_calls = message.get("tool_calls") if isinstance(message, dict) else None
        if raw_calls is None:
            raw_calls = []
        if not isinstance(raw_calls, list):
            raise LLMResponseError("Les appels d'outils natifs sont invalides.")
        calls: list[NativeToolCall] = []
        for raw_call in raw_calls:
            function = raw_call.get("function") if isinstance(raw_call, dict) else None
            if not isinstance(function, dict) or set(function) not in (
                {"name", "arguments"},
                {"index", "name", "arguments"},
            ):
                raise LLMResponseError("Un appel d'outil natif est invalide.")
            index = function.get("index", 0)
            name = function.get("name")
            arguments = function.get("arguments")
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or not isinstance(name, str)
                or not isinstance(arguments, dict)
            ):
                raise LLMResponseError("Le nom, l'index ou les arguments natifs sont invalides.")
            calls.append(NativeToolCall(name=name, arguments=dict(arguments)))
        return NativeToolResponse(
            tool_calls=tuple(calls),
            model=self.model,
            duration_seconds=duration,
        )


class MockNativeToolClient:
    """Mock natif scripté qui ne conserve aucun message ni argument."""

    def __init__(self, scripted_calls: Sequence[Sequence[NativeToolCall]]) -> None:
        self._scripted = deque(tuple(calls) for calls in scripted_calls)
        self.call_count = 0
        self.model = "mock:native-tools"

    def chat_with_tools(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tools: Sequence[Mapping[str, Any]],
    ) -> NativeToolResponse:
        _validate_messages(messages)
        _validate_tools(tools)
        self.call_count += 1
        calls = self._scripted.popleft() if self._scripted else ()
        return NativeToolResponse(
            tool_calls=tuple(calls),
            model=self.model,
            duration_seconds=0.0,
        )
