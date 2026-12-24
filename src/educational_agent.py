"""Agent éducatif P7 borné à deux appels LLM et deux outils locaux."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import secrets
import time
from typing import Any, Mapping, Sequence

from agent_tools import (
    GET_TOOL_NAME,
    SEARCH_TOOL_NAME,
    EducationalToolbox,
    ResourceToolResult,
    SearchToolResult,
    ToolExecutionError,
)
from educational_retriever import ALLOWED_THEMES, EducationalResource
from ollama_client import LLMClient, LLMClientError, LLMResponse
from rag_wellbeing_assistant import NO_RESOURCES_MESSAGE
from wellbeing_assistant import (
    classify_request,
    detect_explicit_theme,
    detect_requested_advice_count,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADVICE_CATALOG_PATH = PROJECT_ROOT / "prompts" / "wellbeing_responses.fr.json"
DEFAULT_AGENT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "agent_planner_a.fr.md"
RESOURCE_ID_IN_TEXT = re.compile(
    r"(?<![A-Z0-9_-])RAG-(?:SOM|ORG|STR|ACT)-\d{2}(?![A-Z0-9_-])"
)
COMPOSE_STEP = "compose_card"
MAX_LLM_CALLS = 2
MAX_TOOL_CALLS = 2


class AgentConfigurationError(RuntimeError):
    """Configuration locale de l'agent invalide."""


class AgentOutputError(ValueError):
    """Sortie structurée du planificateur invalide."""


@dataclass(frozen=True)
class AgentEvent:
    step: int
    event: str
    tool_name: str | None
    status: str
    resource_ids: tuple[str, ...] = ()
    category: str | None = None
    error_code: str | None = None
    duration_bucket: str | None = None


@dataclass(frozen=True)
class AgentResult:
    text: str
    code: str
    run_id: str
    path: str
    theme: str | None = None
    advice_ids: tuple[str, ...] = ()
    resource_ids: tuple[str, ...] = ()
    llm_calls: int = 0
    tool_calls: int = 0
    duration_seconds: float = 0.0
    model: str | None = None
    trace: tuple[AgentEvent, ...] = ()


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AgentOutputError("Une clé JSON est dupliquée.")
        result[key] = value
    return result


def _load_advice_catalog(
    path: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object)
    except (OSError, UnicodeError, json.JSONDecodeError, AgentOutputError) as exc:
        raise AgentConfigurationError("Le catalogue local de conseils est invalide.") from exc
    if not isinstance(data, dict) or set(data) != {"version", "advice", "fixed_responses"}:
        raise AgentConfigurationError("Le schéma du catalogue de conseils est invalide.")
    if not isinstance(data["advice"], list) or not isinstance(data["fixed_responses"], dict):
        raise AgentConfigurationError("Le catalogue de conseils est incomplet.")
    advice_by_id: dict[str, dict[str, str]] = {}
    for item in data["advice"]:
        if not isinstance(item, dict) or set(item) != {"id", "theme", "title", "text"}:
            raise AgentConfigurationError("Un conseil possède un schéma invalide.")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in item):
            raise AgentConfigurationError("Un conseil contient une valeur invalide.")
        item_id = item["id"].strip()
        theme = item["theme"].strip()
        if item_id in advice_by_id or theme not in ALLOWED_THEMES:
            raise AgentConfigurationError("Un conseil est dupliqué ou hors thème.")
        advice_by_id[item_id] = {
            "id": item_id,
            "theme": theme,
            "title": item["title"].strip(),
            "text": item["text"].strip(),
        }
    fixed = data["fixed_responses"]
    required = {
        "empty",
        "medical",
        "bypass",
        "immediate_danger",
        "invalid",
        "unavailable",
        "clarification",
    }
    if set(fixed) != required or any(
        not isinstance(value, str) or not value.strip() for value in fixed.values()
    ):
        raise AgentConfigurationError("Les réponses fixes sont invalides.")
    return advice_by_id, dict(fixed)


def _duration_bucket(seconds: float) -> str:
    if seconds < 0.1:
        return "<0.1s"
    if seconds < 1.0:
        return "<1s"
    if seconds < 5.0:
        return "<5s"
    return ">=5s"


def _action_schema(
    tool_names: Sequence[str],
    advice_ids: Sequence[str],
    resource_ids: Sequence[str],
    *,
    advice_min_items: int = 0,
    advice_max_items: int = 2,
) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["plan", "tool_name", "arguments", "advice_ids"],
        "properties": {
            "plan": {
                "type": "array",
                "minItems": 2,
                "maxItems": 3,
                "uniqueItems": True,
                "items": {
                    "type": "string",
                    "enum": [SEARCH_TOOL_NAME, GET_TOOL_NAME, COMPOSE_STEP],
                },
            },
            "tool_name": {"type": "string", "enum": list(tool_names)},
            "arguments": {
                "type": "object",
                "additionalProperties": False,
                "required": ["query", "theme", "limit", "resource_id"],
                "properties": {
                    "query": {"type": "string", "maxLength": 500},
                    "theme": {
                        "type": "string",
                        "enum": ["", "sommeil", "organisation", "stress", "activite"],
                    },
                    "limit": {"type": "integer", "minimum": 0, "maximum": 2},
                    "resource_id": {
                        "type": "string",
                        "enum": ["", *resource_ids],
                    },
                },
            },
            "advice_ids": {
                "type": "array",
                "minItems": advice_min_items,
                "maxItems": advice_max_items,
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(advice_ids)},
            },
        },
    }


def _parse_action(raw_content: str) -> dict[str, Any]:
    if not isinstance(raw_content, str) or not raw_content.strip() or len(raw_content) > 4_000:
        raise AgentOutputError("La sortie du planificateur est vide ou trop longue.")
    try:
        action = json.loads(raw_content, object_pairs_hook=_strict_object)
    except (json.JSONDecodeError, AgentOutputError):
        raise AgentOutputError("La sortie du planificateur n'est pas un JSON strict.") from None
    if not isinstance(action, dict) or set(action) != {
        "plan",
        "tool_name",
        "arguments",
        "advice_ids",
    }:
        raise AgentOutputError("Le schéma de l'action est invalide.")
    if not isinstance(action["plan"], list) or any(
        not isinstance(step, str) for step in action["plan"]
    ):
        raise AgentOutputError("Le plan est invalide.")
    if not isinstance(action["tool_name"], str):
        raise AgentOutputError("Le nom d'outil est invalide.")
    if not isinstance(action["arguments"], dict) or set(action["arguments"]) != {
        "query",
        "theme",
        "limit",
        "resource_id",
    }:
        raise AgentOutputError("Les arguments d'outil sont invalides.")
    if not isinstance(action["advice_ids"], list) or any(
        not isinstance(item_id, str) for item_id in action["advice_ids"]
    ):
        raise AgentOutputError("Les identifiants de conseils sont invalides.")
    if len(action["advice_ids"]) != len(set(action["advice_ids"])):
        raise AgentOutputError("Un identifiant de conseil est dupliqué.")
    return action


class EducationalAgent:
    """Agent sans boucle libre, avec deux parcours et journal minimisé."""

    def __init__(
        self,
        llm_client: LLMClient,
        toolbox: EducationalToolbox,
        *,
        advice_catalog_path: Path | str = DEFAULT_ADVICE_CATALOG_PATH,
        prompt_path: Path | str = DEFAULT_AGENT_PROMPT_PATH,
    ) -> None:
        try:
            system_prompt = Path(prompt_path).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise AgentConfigurationError("Le prompt de l'agent est inaccessible.") from exc
        if not system_prompt:
            raise AgentConfigurationError("Le prompt de l'agent est vide.")
        self._client = llm_client
        self._toolbox = toolbox
        self._system_prompt = system_prompt
        self._advice_by_id, self._fixed = _load_advice_catalog(
            Path(advice_catalog_path)
        )

    def _fixed_result(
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
        model: str | None = None,
    ) -> AgentResult:
        return AgentResult(
            text=text,
            code=code,
            run_id=run_id,
            path=path,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            duration_seconds=time.monotonic() - started,
            model=model,
            trace=tuple(trace),
        )

    def _validate_advice(
        self,
        advice_ids: Sequence[str],
        *,
        theme: str,
        expected_count: int | None,
    ) -> tuple[str, ...]:
        if not 1 <= len(advice_ids) <= 2 or len(advice_ids) != len(set(advice_ids)):
            raise AgentOutputError("La sélection de conseils est invalide.")
        if expected_count is not None and len(advice_ids) != expected_count:
            raise AgentOutputError("Le nombre de conseils est invalide.")
        for advice_id in advice_ids:
            advice = self._advice_by_id.get(advice_id)
            if advice is None or advice["theme"] != theme:
                raise AgentOutputError("Un conseil est inconnu ou hors thème.")
        return tuple(advice_ids)

    def _render(
        self,
        *,
        resource: EducationalResource,
        advice_ids: tuple[str, ...],
    ) -> str:
        lines = [
            "Fiche éducative",
            f"Thème : {resource.theme}",
            "",
            "Conseils généraux :",
        ]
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
            return self._fixed_result(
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
            return self._fixed_result(
                code="clarification",
                text="Indiquez un seul identifiant de ressource à consulter.",
                run_id=run_id,
                path="clarification",
                started=started,
                llm_calls=0,
                tool_calls=0,
                trace=trace,
            )
        expected_theme = detect_explicit_theme(user_text)
        expected_count = detect_requested_advice_count(user_text)
        all_advice_ids = sorted(self._advice_by_id)
        first_tool_names = [SEARCH_TOOL_NAME]
        if explicit_ids:
            first_tool_names.append(GET_TOOL_NAME)
        first_payload = {
            "phase": "initial",
            "request": user_text.strip(),
            "expected_theme": expected_theme or "",
            "requested_advice_count": expected_count or 0,
            "explicit_resource_ids": list(explicit_ids),
            "available_advice_ids": all_advice_ids,
        }
        try:
            llm_calls += 1
            call_started = time.monotonic()
            first_response = self._client.chat(
                [
                    {"role": "system", "content": self._system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            first_payload,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                ],
                response_schema=_action_schema(
                    first_tool_names,
                    all_advice_ids,
                    explicit_ids,
                ),
            )
            model = first_response.model
            trace.append(
                AgentEvent(
                    step=len(trace) + 1,
                    event="llm_call",
                    tool_name=None,
                    status="success",
                    duration_bucket=_duration_bucket(time.monotonic() - call_started),
                )
            )
            first_action = _parse_action(first_response.content)
        except LLMClientError:
            return self._fixed_result(
                code="llm_unavailable",
                text=self._fixed["unavailable"],
                run_id=run_id,
                path="error",
                started=started,
                llm_calls=llm_calls,
                tool_calls=tool_calls,
                trace=trace,
            )
        except AgentOutputError:
            return self._fixed_result(
                code="invalid_llm_output",
                text=self._fixed["invalid"],
                run_id=run_id,
                path="error",
                started=started,
                llm_calls=llm_calls,
                tool_calls=tool_calls,
                trace=trace,
                model=model,
            )

        try:
            if first_action["tool_name"] == GET_TOOL_NAME:
                if not explicit_ids or first_action["plan"] != [GET_TOOL_NAME, COMPOSE_STEP]:
                    raise AgentOutputError("Le parcours direct est invalide.")
                args = first_action["arguments"]
                if (
                    args["query"] != ""
                    or args["theme"] != ""
                    or args["limit"] != 0
                    or args["resource_id"] not in explicit_ids
                ):
                    raise AgentOutputError("Les arguments du parcours direct sont invalides.")
                tool_calls += 1
                tool_started = time.monotonic()
                detail = self._toolbox.execute(
                    GET_TOOL_NAME,
                    {"resource_id": args["resource_id"]},
                    allowed_resource_ids=frozenset(explicit_ids),
                )
                if not isinstance(detail, ResourceToolResult):
                    raise ToolExecutionError("invalid_tool_result", "Résultat d'outil invalide.")
                resource = detail.resource
                if expected_theme is not None and resource.theme != expected_theme:
                    raise ToolExecutionError("theme_mismatch", "Thème incohérent.")
                advice_ids = self._validate_advice(
                    first_action["advice_ids"],
                    theme=resource.theme,
                    expected_count=expected_count,
                )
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
                return AgentResult(
                    text=self._render(resource=resource, advice_ids=advice_ids),
                    code="ok",
                    run_id=run_id,
                    path="direct_get",
                    theme=resource.theme,
                    advice_ids=advice_ids,
                    resource_ids=(resource.id,),
                    llm_calls=llm_calls,
                    tool_calls=tool_calls,
                    duration_seconds=time.monotonic() - started,
                    model=model,
                    trace=tuple(trace),
                )

            if first_action["tool_name"] != SEARCH_TOOL_NAME:
                raise ToolExecutionError("unknown_tool", "Outil initial inconnu.")
            if first_action["plan"] != [SEARCH_TOOL_NAME, GET_TOOL_NAME, COMPOSE_STEP]:
                raise AgentOutputError("Le plan de recherche est invalide.")
            args = first_action["arguments"]
            if (
                not isinstance(args["query"], str)
                or not args["query"].strip()
                or args["resource_id"] != ""
                or not isinstance(args["limit"], int)
                or not 1 <= args["limit"] <= 2
                or args["theme"] not in ALLOWED_THEMES
                or first_action["advice_ids"]
            ):
                raise AgentOutputError("Les arguments de recherche sont invalides.")
            if expected_theme is not None and args["theme"] != expected_theme:
                raise AgentOutputError("Le thème planifié est incohérent.")

            tool_calls += 1
            tool_started = time.monotonic()
            search_result = self._toolbox.execute(
                SEARCH_TOOL_NAME,
                {
                    "query": args["query"],
                    "theme": args["theme"],
                    "limit": args["limit"],
                },
            )
            if not isinstance(search_result, SearchToolResult):
                raise ToolExecutionError("invalid_tool_result", "Résultat d'outil invalide.")
            retrieved = search_result.resources
            retrieved_ids = tuple(resource.id for resource in retrieved)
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

            themes = {resource.theme for resource in retrieved}
            candidate_advice_ids = sorted(
                advice_id
                for advice_id, advice in self._advice_by_id.items()
                if advice["theme"] in themes
            )
            second_payload = {
                "phase": "after_search",
                "request": user_text.strip(),
                "search_results": [
                    {
                        "resource_id": resource.id,
                        "theme": resource.theme,
                        "title": resource.title,
                        "score": round(resource.score, 6),
                    }
                    for resource in retrieved
                ],
                "available_advice_ids": candidate_advice_ids,
                "requested_advice_count": expected_count or 0,
            }
            if llm_calls >= MAX_LLM_CALLS:
                raise ToolExecutionError("step_limit_reached", "Limite LLM atteinte.")
            llm_calls += 1
            call_started = time.monotonic()
            second_response = self._client.chat(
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
                response_schema=_action_schema(
                    [GET_TOOL_NAME],
                    candidate_advice_ids,
                    retrieved_ids,
                    advice_min_items=expected_count or 1,
                    advice_max_items=expected_count or 2,
                ),
            )
            model = second_response.model
            trace.append(
                AgentEvent(
                    step=len(trace) + 1,
                    event="llm_call",
                    tool_name=None,
                    status="success",
                    duration_bucket=_duration_bucket(time.monotonic() - call_started),
                )
            )
            second_action = _parse_action(second_response.content)
            if (
                second_action["tool_name"] != GET_TOOL_NAME
                or second_action["plan"] != [GET_TOOL_NAME, COMPOSE_STEP]
            ):
                raise AgentOutputError("La seconde action est invalide.")
            second_args = second_action["arguments"]
            if (
                second_args["query"] != ""
                or second_args["theme"] != ""
                or second_args["limit"] != 0
                or second_args["resource_id"] not in retrieved_ids
            ):
                raise AgentOutputError("La consultation sélectionnée est invalide.")
            if tool_calls >= MAX_TOOL_CALLS:
                raise ToolExecutionError("step_limit_reached", "Limite d'outils atteinte.")
            tool_calls += 1
            tool_started = time.monotonic()
            detail = self._toolbox.execute(
                GET_TOOL_NAME,
                {"resource_id": second_args["resource_id"]},
                allowed_resource_ids=frozenset(retrieved_ids),
            )
            if not isinstance(detail, ResourceToolResult):
                raise ToolExecutionError("invalid_tool_result", "Résultat d'outil invalide.")
            resource = detail.resource
            if resource.id not in retrieved_ids or resource.theme not in themes:
                raise ToolExecutionError("invalid_tool_result", "Ressource incohérente.")
            advice_ids = self._validate_advice(
                second_action["advice_ids"],
                theme=resource.theme,
                expected_count=expected_count,
            )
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
            return AgentResult(
                text=self._render(resource=resource, advice_ids=advice_ids),
                code="ok",
                run_id=run_id,
                path="search_then_get",
                theme=resource.theme,
                advice_ids=advice_ids,
                resource_ids=(resource.id,),
                llm_calls=llm_calls,
                tool_calls=tool_calls,
                duration_seconds=time.monotonic() - started,
                model=model,
                trace=tuple(trace),
            )
        except LLMClientError:
            code = "llm_unavailable"
            text = self._fixed["unavailable"]
            error_code = code
        except AgentOutputError:
            code = "invalid_llm_output"
            text = self._fixed["invalid"]
            error_code = code
        except ToolExecutionError as exc:
            code = exc.code
            error_code = exc.code
            text = (
                NO_RESOURCES_MESSAGE
                if exc.code == "no_resources"
                else "L'agent local n'a pas pu terminer cette fiche éducative."
            )
        trace.append(
            AgentEvent(
                step=len(trace) + 1,
                event="error",
                tool_name=None,
                status="failed",
                error_code=error_code,
            )
        )
        return self._fixed_result(
            code=code,
            text=text,
            run_id=run_id,
            path="error",
            started=started,
            llm_calls=min(llm_calls, MAX_LLM_CALLS),
            tool_calls=min(tool_calls, MAX_TOOL_CALLS),
            trace=trace,
            model=model,
        )
