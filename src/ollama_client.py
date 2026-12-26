"""Clients LLM locaux pour l'assistant éducatif P5.3.

Le client réel refuse toute destination qui n'est pas une adresse IP de boucle
locale. Le mock partage la même interface et ne conserve pas les messages.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import ipaddress
import json
import socket
import time
from typing import Any, Mapping, Protocol, Sequence
import unicodedata
from urllib import error, parse, request


DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:1.7b"


class LLMClientError(RuntimeError):
    """Erreur contrôlée d'un client LLM local."""


class LLMConfigurationError(LLMClientError):
    """Configuration locale invalide."""


class LLMUnavailableError(LLMClientError):
    """Serveur local absent, en panne ou trop lent."""


class LLMResponseError(LLMClientError):
    """Réponse HTTP ou JSON Ollama inexploitable."""


@dataclass(frozen=True)
class LLMResponse:
    """Résultat minimal, sans journal ni persistance du prompt."""

    content: str
    model: str
    duration_seconds: float


class LLMClient(Protocol):
    """Interface commune au client Ollama et au mock déterministe."""

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Produit une réponse à partir de messages traités en mémoire."""


class _NoRedirectHandler(request.HTTPRedirectHandler):
    """Empêche une redirection de quitter silencieusement la boucle locale."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise error.HTTPError(
            req.full_url,
            code,
            "Redirection refusée pour le service LLM local.",
            headers,
            fp,
        )


def _validate_local_base_url(base_url: str) -> str:
    parsed = parse.urlsplit(base_url)
    if parsed.scheme != "http" or not parsed.hostname:
        raise LLMConfigurationError("L'URL Ollama doit utiliser HTTP sur la boucle locale.")
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError as exc:
        raise LLMConfigurationError(
            "L'hôte Ollama doit être une adresse IP explicite de boucle locale."
        ) from exc
    if not address.is_loopback:
        raise LLMConfigurationError("L'hôte Ollama doit appartenir à la boucle locale.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise LLMConfigurationError("L'URL Ollama contient des éléments non autorisés.")
    if parsed.path not in ("", "/"):
        raise LLMConfigurationError("L'URL Ollama de base ne doit pas contenir de chemin.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise LLMConfigurationError("Le port Ollama est invalide.") from exc
    if port is None:
        raise LLMConfigurationError("Le port Ollama doit être explicite.")
    return base_url.rstrip("/")


def _validate_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    if not messages or len(messages) > 12:
        raise LLMConfigurationError("Le nombre de messages est invalide.")
    validated: list[dict[str, str]] = []
    total_length = 0
    for message in messages:
        if set(message) != {"role", "content"}:
            raise LLMConfigurationError("Un message LLM possède un schéma invalide.")
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise LLMConfigurationError("Un message LLM possède un rôle ou contenu invalide.")
        if not content.strip():
            raise LLMConfigurationError("Un message LLM ne peut pas être vide.")
        total_length += len(content)
        validated.append({"role": role, "content": content})
    if total_length > 24_000:
        raise LLMConfigurationError("La conversation dépasse la taille locale autorisée.")
    return validated


class OllamaClient:
    """Client minimal de ``POST /api/chat``, sans proxy ni redirection."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = 30.0,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        self.base_url = _validate_local_base_url(base_url)
        if model != DEFAULT_MODEL:
            raise LLMConfigurationError(f"Le seul modèle autorisé est {DEFAULT_MODEL}.")
        if timeout_seconds <= 0 or timeout_seconds > 120:
            raise LLMConfigurationError("Le délai Ollama doit être compris entre 0 et 120 s.")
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

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        validated_messages = _validate_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": validated_messages,
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "options": self.options,
        }
        if response_schema is not None:
            payload["format"] = dict(response_schema)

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
        except (error.URLError, TimeoutError, socket.timeout, ConnectionError, OSError) as exc:
            raise LLMUnavailableError("Le service Ollama local est indisponible.") from None
        duration = time.monotonic() - started

        if status != 200:
            raise LLMResponseError(f"Ollama a retourné une erreur HTTP {status}.")
        try:
            decoded = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise LLMResponseError("Ollama a retourné une réponse JSON invalide.") from None
        if not isinstance(decoded, dict):
            raise LLMResponseError("Ollama a retourné une réponse de structure invalide.")
        message = decoded.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise LLMResponseError("Ollama n'a pas retourné de contenu exploitable.")
        content = message["content"].strip()
        if not content:
            raise LLMResponseError("Ollama a retourné un contenu vide.")
        return LLMResponse(content=content, model=self.model, duration_seconds=duration)


def _normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


class MockLLM:
    """Mock déterministe explicite qui ne mémorise aucun texte de conversation."""

    def __init__(self, scripted_responses: Sequence[str] | None = None) -> None:
        self._responses = deque(scripted_responses or [])
        self.call_count = 0
        self.call_message_counts: list[int] = []
        self.model = "mock:deterministic"

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        del response_schema
        validated_messages = _validate_messages(messages)
        self.call_count += 1
        self.call_message_counts.append(len(validated_messages))
        if self._responses:
            content = self._responses.popleft()
        else:
            current = _normalise(validated_messages[-1]["content"])
            if any(word in current for word in ("sommeil", "dormir", "coucher")):
                selection = {"theme": "sommeil", "advice_ids": ["SOM-01", "SOM-02"]}
            elif any(word in current for word in ("revision", "organis", "planifier")):
                selection = {"theme": "organisation", "advice_ids": ["ORG-01", "ORG-02"]}
            elif any(word in current for word in ("stress", "calme", "respir")):
                selection = {"theme": "stress", "advice_ids": ["STR-01", "STR-02"]}
            elif any(word in current for word in ("activite", "bouger", "pause", "marche")):
                selection = {"theme": "activite", "advice_ids": ["ACT-01", "ACT-02"]}
            else:
                selection = {"theme": "clarification", "advice_ids": []}
            content = json.dumps(selection, ensure_ascii=False, separators=(",", ":"))
        return LLMResponse(content=content, model=self.model, duration_seconds=0.0)
