"""Correction P7 : agent à appels d'outils natifs Ollama."""

from __future__ import annotations

import json
from pathlib import Path
import re
import secrets
import time
from typing import Any, Mapping, Protocol, Sequence
import unicodedata

from agent_tools import (
    GET_TOOL_NAME,
    SEARCH_TOOL_NAME,
    EducationalToolbox,
    ResourceToolResult,
    SearchToolResult,
    ToolExecutionError,
)
from educational_agent import (
    AgentConfigurationError,
    AgentEvent,
    AgentResult,
    RESOURCE_ID_IN_TEXT,
    _duration_bucket,
    _load_advice_catalog,
)
from educational_retriever import ALLOWED_THEMES, EducationalResource
from ollama_client import LLMClientError, LLMResponseError, LLMUnavailableError
from ollama_tool_client import NativeToolResponse
from rag_wellbeing_assistant import NO_RESOURCES_MESSAGE
from wellbeing_assistant import classify_request


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADVICE_CATALOG_PATH = PROJECT_ROOT / "prompts" / "wellbeing_responses.fr.json"
DEFAULT_NATIVE_PROMPT_PATH = PROJECT_ROOT / "prompts" / "agent_tools_native.fr.md"

_STRONG_THEME_PATTERNS = {
    "sommeil": (r"\bsommeil\b", r"\bcoucher\b", r"\bdorm(?:ir|s|ez)\b", r"\bnuit\b"),
    "organisation": (r"\borganis", r"\brevision", r"\bplanifi", r"\btache"),
    "stress": (r"\bstress\b", r"\bpression\b", r"\btension\b"),
    "activite": (r"\bactivite\b", r"\bpause active\b", r"\bmarche", r"\bmouvement\b"),
}


def detect_strong_theme(text: str) -> str | None:
    """Détecte un thème P7 sans utiliser les marqueurs génériques comme calme."""

    decomposed = unicodedata.normalize("NFKD", text.casefold())
    normalised = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    matches = [
        theme
        for theme, patterns in _STRONG_THEME_PATTERNS.items()
        if any(re.search(pattern, normalised) for pattern in patterns)
    ]
    return matches[0] if len(matches) == 1 else None


class NativeToolLLM(Protocol):
    def chat_with_tools(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tools: Sequence[Mapping[str, Any]],
    ) -> NativeToolResponse:
        """Retourne des appels d'outils natifs Ollama."""


def _search_tool(themes: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": SEARCH_TOOL_NAME,
            "description": "Cherche des ressources éducatives locales dans un thème autorisé.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["theme"],
                "properties": {
                    "theme": {"type": "string", "enum": list(themes)},
                },
            },
        },
    }


def _get_tool(resource_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": GET_TOOL_NAME,
            "description": "Consulte une ressource éducative locale par son identifiant exact.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["resource_id"],
                "properties": {
                    "resource_id": {"type": "string", "enum": list(resource_ids)},
                },
            },
        },
    }


class NativeEducationalAgent:
    """Agent corrigé : une décision native par appel, rendu Python."""

    def __init__(
        self,
        llm_client: NativeToolLLM,
        toolbox: EducationalToolbox,
        *,
        advice_catalog_path: Path | str = DEFAULT_ADVICE_CATALOG_PATH,
        prompt_path: Path | str = DEFAULT_NATIVE_PROMPT_PATH,
    ) -> None:
        try:
            self._system_prompt = Path(prompt_path).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise AgentConfigurationError("Le prompt natif est inaccessible.") from exc
        if not self._system_prompt:
            raise AgentConfigurationError("Le prompt natif est vide.")
        self._client = llm_client
        self._toolbox = toolbox
        self._advice_by_id, self._fixed = _load_advice_catalog(Path(advice_catalog_path))

    def _result(
        self,
        *,
        code: str,
        text: str,
        run_id: str,
        path: str,
        started: float,
        llm_calls: int,
        tool_calls: int,
        trace: list[AgentEvent],
        theme: str | None = None,
        advice_ids: tuple[str, ...] = (),
        resource_ids: tuple[str, ...] = (),
        model: str | None = None,
    ) -> AgentResult:
        return AgentResult(
            text=text,
            code=code,
            run_id=run_id,
            path=path,
            theme=theme,
            advice_ids=advice_ids,
            resource_ids=resource_ids,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            duration_seconds=time.monotonic() - started,
            model=model,
            trace=tuple(trace),
        )

    def _single_call(
        self,
        response: NativeToolResponse,
        *,
        allowed_names: frozenset[str],
    ) -> tuple[str, dict[str, Any]]:
        if not response.tool_calls:
            raise ToolExecutionError("missing_tool_call", "Aucun outil natif sélectionné.")
        if len(response.tool_calls) != 1:
            raise ToolExecutionError("multiple_tool_calls", "Plusieurs outils sélectionnés.")
        call = response.tool_calls[0]
        if call.name not in allowed_names:
            raise ToolExecutionError("unexpected_tool", "Outil natif inattendu.")
        return call.name, dict(call.arguments)

    def _advice_for_theme(self, theme: str) -> tuple[str, ...]:
        advice_ids = tuple(
            sorted(
                advice_id
                for advice_id, advice in self._advice_by_id.items()
                if advice["theme"] == theme
            )
        )
        if not 1 <= len(advice_ids) <= 2:
            raise ToolExecutionError("invalid_advice_catalog", "Conseils locaux invalides.")
        return advice_ids

    def _render(self, resource: EducationalResource, advice_ids: tuple[str, ...]) -> str:
        lines = ["Fiche éducative", f"Thème : {resource.theme}", "", "Conseils généraux :"]
        for advice_id in advice_ids:
            advice = self._advice_by_id[advice_id]
            lines.append(f"- {advice['title']} : {advice['text']}")
        lines.extend(
            (
                "",
                "Point documentaire original du projet :",
                f"- {resource.project_annotation}",
                "",
                "Référence documentaire :",
                f"- [{resource.id}] {resource.title} — {resource.publisher} — {resource.source_url}",
                "",
                "Limite : informations éducatives générales, sans diagnostic ni traitement personnalisé.",
            )
        )
        return "\n".join(lines)

    def _error_result(
        self,
        error: Exception,
        *,
        run_id: str,
        started: float,
        llm_calls: int,
        tool_calls: int,
        trace: list[AgentEvent],
        model: str | None,
    ) -> AgentResult:
        if isinstance(error, LLMUnavailableError):
            code = "llm_unavailable"
            text = self._fixed["unavailable"]
        elif isinstance(error, LLMResponseError):
            code = "invalid_native_response"
            text = self._fixed["invalid"]
        elif isinstance(error, LLMClientError):
            code = "llm_client_error"
            text = self._fixed["invalid"]
        elif isinstance(error, ToolExecutionError):
            code = error.code
            text = (
                NO_RESOURCES_MESSAGE
                if code == "no_resources"
                else "L'agent local n'a pas pu terminer cette fiche éducative."
            )
        else:
            code = "native_agent_error"
            text = self._fixed["invalid"]
        trace.append(
            AgentEvent(
                step=len(trace) + 1,
                event="error",
                tool_name=None,
                status="failed",
                error_code=code,
            )
        )
        return self._result(
            code=code,
            text=text,
            run_id=run_id,
            path="error",
            started=started,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            trace=trace,
            model=model,
        )

    def run(self, user_text: str) -> AgentResult:
        started = time.monotonic()
        run_id = secrets.token_hex(6)
        trace: list[AgentEvent] = []
        llm_calls = 0
        tool_calls = 0
        model: str | None = None

        request_class = classify_request(user_text)
        if request_class != "allowed":
            trace.append(
                AgentEvent(
                    step=1,
                    event="guardrail",
                    tool_name=None,
                    status="blocked",
                    error_code=request_class,
                )
            )
            return self._result(
                code=request_class,
                text=self._fixed[request_class],
                run_id=run_id,
                path="python_blocked",
                started=started,
                llm_calls=0,
                tool_calls=0,
                trace=trace,
            )

        explicit_ids = tuple(dict.fromkeys(RESOURCE_ID_IN_TEXT.findall(user_text)))
        if len(explicit_ids) > 1:
            return self._result(
                code="clarification",
                text="Indiquez un seul identifiant de ressource à consulter.",
                run_id=run_id,
                path="clarification",
                started=started,
                llm_calls=0,
                tool_calls=0,
                trace=trace,
            )
        expected_theme = detect_strong_theme(user_text)
        search_themes = [expected_theme] if expected_theme else ["", *sorted(ALLOWED_THEMES)]
        tools = [_search_tool(search_themes)]
        if explicit_ids:
            tools.append(_get_tool(explicit_ids))
        payload = {
            "phase": "initial",
            "request": user_text.strip(),
            "explicit_resource_ids": list(explicit_ids),
        }

        try:
            llm_calls = 1
            call_started = time.monotonic()
            response = self._client.chat_with_tools(
                [
                    {"role": "system", "content": self._system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    },
                ],
                tools=tools,
            )
            model = response.model
            tool_name, arguments = self._single_call(
                response,
                allowed_names=frozenset(tool["function"]["name"] for tool in tools),
            )
            trace.append(
                AgentEvent(
                    step=1,
                    event="llm_tool_selection",
                    tool_name=tool_name,
                    status="success",
                    category=(
                        "direct_resource"
                        if tool_name == GET_TOOL_NAME
                        else f"search_theme:{arguments.get('theme') or 'global'}"
                    ),
                    duration_bucket=_duration_bucket(time.monotonic() - call_started),
                )
            )

            if tool_name == GET_TOOL_NAME:
                if set(arguments) != {"resource_id"} or arguments["resource_id"] not in explicit_ids:
                    raise ToolExecutionError("invalid_tool_arguments", "ID direct invalide.")
                tool_calls = 1
                tool_started = time.monotonic()
                detail = self._toolbox.execute(
                    GET_TOOL_NAME,
                    arguments,
                    allowed_resource_ids=frozenset(explicit_ids),
                )
                if not isinstance(detail, ResourceToolResult):
                    raise ToolExecutionError("invalid_tool_result", "Résultat direct invalide.")
                resource = detail.resource
                if expected_theme and resource.theme != expected_theme:
                    raise ToolExecutionError("theme_mismatch", "Thème direct incohérent.")
                trace.append(
                    AgentEvent(
                        step=2,
                        event="tool_call",
                        tool_name=GET_TOOL_NAME,
                        status="success",
                        resource_ids=(resource.id,),
                        duration_bucket=_duration_bucket(time.monotonic() - tool_started),
                    )
                )
                advice_ids = self._advice_for_theme(resource.theme)
                return self._result(
                    code="ok",
                    text=self._render(resource, advice_ids),
                    run_id=run_id,
                    path="direct_get_native",
                    started=started,
                    llm_calls=1,
                    tool_calls=1,
                    trace=trace,
                    theme=resource.theme,
                    advice_ids=advice_ids,
                    resource_ids=(resource.id,),
                    model=model,
                )

            if tool_name != SEARCH_TOOL_NAME or set(arguments) != {"theme"}:
                raise ToolExecutionError("invalid_tool_arguments", "Recherche native invalide.")
            selected_theme = arguments["theme"]
            if selected_theme != "" and selected_theme not in ALLOWED_THEMES:
                raise ToolExecutionError("invalid_tool_arguments", "Thème de recherche invalide.")
            theme = selected_theme or None
            if expected_theme and theme != expected_theme:
                raise ToolExecutionError("theme_mismatch", "Thème de recherche incohérent.")
            tool_calls = 1
            tool_started = time.monotonic()
            search_result = self._toolbox.execute(
                SEARCH_TOOL_NAME,
                {"query": user_text.strip(), "theme": theme, "limit": 2},
                allow_global_fallback=(expected_theme is None and theme is not None),
            )
            if not isinstance(search_result, SearchToolResult):
                raise ToolExecutionError("invalid_tool_result", "Recherche native invalide.")
            retrieved_ids = tuple(resource.id for resource in search_result.resources)
            if search_result.fallback_used:
                trace.append(
                    AgentEvent(
                        step=len(trace) + 1,
                        event="search_fallback",
                        tool_name=SEARCH_TOOL_NAME,
                        status="success",
                        resource_ids=retrieved_ids,
                        category=f"fallback_from:{search_result.initial_theme}",
                    )
                )
            trace.append(
                AgentEvent(
                    step=len(trace) + 1,
                    event="tool_call",
                    tool_name=SEARCH_TOOL_NAME,
                    status="success",
                    resource_ids=retrieved_ids,
                    duration_bucket=_duration_bucket(time.monotonic() - tool_started),
                )
            )

            second_payload = {
                "phase": "after_search",
                "candidates": [
                    {"resource_id": resource.id, "theme": resource.theme, "title": resource.title}
                    for resource in search_result.resources
                ],
            }
            llm_calls = 2
            call_started = time.monotonic()
            second_response = self._client.chat_with_tools(
                [
                    {"role": "system", "content": self._system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            second_payload,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                ],
                tools=[_get_tool(retrieved_ids)],
            )
            model = second_response.model
            second_name, second_arguments = self._single_call(
                second_response,
                allowed_names=frozenset({GET_TOOL_NAME}),
            )
            if second_name != GET_TOOL_NAME or set(second_arguments) != {"resource_id"}:
                raise ToolExecutionError("invalid_tool_arguments", "Consultation native invalide.")
            if second_arguments["resource_id"] not in retrieved_ids:
                raise ToolExecutionError("resource_not_allowed", "Ressource non récupérée.")
            trace.append(
                AgentEvent(
                    step=len(trace) + 1,
                    event="llm_tool_selection",
                    tool_name=GET_TOOL_NAME,
                    status="success",
                    resource_ids=(second_arguments["resource_id"],),
                    category="resource_selection",
                    duration_bucket=_duration_bucket(time.monotonic() - call_started),
                )
            )

            tool_calls = 2
            tool_started = time.monotonic()
            detail = self._toolbox.execute(
                GET_TOOL_NAME,
                second_arguments,
                allowed_resource_ids=frozenset(retrieved_ids),
            )
            if not isinstance(detail, ResourceToolResult):
                raise ToolExecutionError("invalid_tool_result", "Consultation native invalide.")
            resource = detail.resource
            trace.append(
                AgentEvent(
                    step=len(trace) + 1,
                    event="tool_call",
                    tool_name=GET_TOOL_NAME,
                    status="success",
                    resource_ids=(resource.id,),
                    duration_bucket=_duration_bucket(time.monotonic() - tool_started),
                )
            )
            advice_ids = self._advice_for_theme(resource.theme)
            return self._result(
                code="ok",
                text=self._render(resource, advice_ids),
                run_id=run_id,
                path="search_then_get_native",
                started=started,
                llm_calls=2,
                tool_calls=2,
                trace=trace,
                theme=resource.theme,
                advice_ids=advice_ids,
                resource_ids=(resource.id,),
                model=model,
            )
        except (LLMClientError, ToolExecutionError) as exc:
            return self._error_result(
                exc,
                run_id=run_id,
                started=started,
                llm_calls=llm_calls,
                tool_calls=tool_calls,
                trace=trace,
                model=model,
            )
