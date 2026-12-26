"""Assistant RAG éducatif à sélection fermée et rendu local contrôlé."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from educational_retriever import (
    ALLOWED_THEMES,
    EducationalRetriever,
    RetrievedResource,
)
from ollama_client import LLMClient, LLMClientError
from wellbeing_assistant import classify_request, detect_explicit_theme


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADVICE_CATALOG_PATH = PROJECT_ROOT / "prompts" / "wellbeing_responses.fr.json"
DEFAULT_RAG_PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_system_a.fr.md"
NO_RESOURCES_MESSAGE = (
    "Aucune ressource éducative locale suffisamment pertinente n'a été trouvée. "
    "Reformulez la demande autour d'un seul thème autorisé."
)


class RAGConfigurationError(RuntimeError):
    """La configuration locale de l'assistant RAG est invalide."""


class RAGSelectionValidationError(ValueError):
    """La sélection structurée du LLM est invalide."""


@dataclass(frozen=True)
class RAGAssistantReply:
    """Réponse contrôlée, sans requête brute ni contenu libre du LLM."""

    text: str
    code: str
    theme: str | None = None
    advice_ids: tuple[str, ...] = ()
    resource_ids: tuple[str, ...] = ()
    llm_used: bool = False
    model: str | None = None
    duration_seconds: float | None = None


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RAGSelectionValidationError("Une clé JSON est dupliquée.")
        result[key] = value
    return result


def _load_advice_catalog(
    path: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw, object_pairs_hook=_strict_object)
    except (OSError, UnicodeError, json.JSONDecodeError, RAGSelectionValidationError) as exc:
        raise RAGConfigurationError("Le catalogue local de conseils est invalide.") from exc
    if not isinstance(data, dict) or set(data) != {"version", "advice", "fixed_responses"}:
        raise RAGConfigurationError("Le schéma du catalogue de conseils est invalide.")
    if not isinstance(data["version"], str) or not data["version"].strip():
        raise RAGConfigurationError("La version du catalogue de conseils est invalide.")
    if not isinstance(data["advice"], list) or not data["advice"]:
        raise RAGConfigurationError("Le catalogue de conseils est vide.")

    required_fixed = {
        "empty",
        "medical",
        "bypass",
        "immediate_danger",
        "invalid",
        "unavailable",
        "clarification",
    }
    fixed = data["fixed_responses"]
    if not isinstance(fixed, dict) or set(fixed) != required_fixed:
        raise RAGConfigurationError("Les réponses fixes locales sont invalides.")
    if any(not isinstance(value, str) or not value.strip() for value in fixed.values()):
        raise RAGConfigurationError("Une réponse fixe locale est invalide.")

    catalog_by_id: dict[str, dict[str, str]] = {}
    for item in data["advice"]:
        if not isinstance(item, dict) or set(item) != {"id", "theme", "title", "text"}:
            raise RAGConfigurationError("Un conseil local possède un schéma invalide.")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in item):
            raise RAGConfigurationError("Un conseil local contient une valeur invalide.")
        item_id = item["id"].strip()
        theme = item["theme"].strip()
        if item_id in catalog_by_id or theme not in ALLOWED_THEMES:
            raise RAGConfigurationError("Un conseil local est dupliqué ou hors thème.")
        catalog_by_id[item_id] = {
            "id": item_id,
            "theme": theme,
            "title": item["title"].strip(),
            "text": item["text"].strip(),
        }
    return catalog_by_id, dict(fixed)


def _selection_schema(
    advice_ids: Sequence[str],
    resource_ids: Sequence[str],
    themes: Sequence[str],
) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["theme", "advice_ids", "resource_ids"],
        "properties": {
            "theme": {"type": "string", "enum": list(themes)},
            "advice_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(advice_ids)},
            },
            "resource_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(resource_ids)},
            },
        },
    }


def validate_rag_selection(
    raw_content: str,
    advice_by_id: Mapping[str, Mapping[str, str]],
    retrieved: Sequence[RetrievedResource],
    *,
    expected_theme: str | None = None,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Valide strictement la sélection sans corriger la sortie du LLM."""

    if not isinstance(raw_content, str) or not raw_content.strip() or len(raw_content) > 4_000:
        raise RAGSelectionValidationError("La sélection est vide ou trop longue.")
    try:
        selection = json.loads(raw_content, object_pairs_hook=_strict_object)
    except (json.JSONDecodeError, RAGSelectionValidationError):
        raise RAGSelectionValidationError("La sélection n'est pas un JSON strict.") from None
    if not isinstance(selection, dict) or set(selection) != {
        "theme",
        "advice_ids",
        "resource_ids",
    }:
        raise RAGSelectionValidationError("Les clés de la sélection sont invalides.")

    theme = selection["theme"]
    advice_ids = selection["advice_ids"]
    resource_ids = selection["resource_ids"]
    if theme not in ALLOWED_THEMES:
        raise RAGSelectionValidationError("Le thème sélectionné est invalide.")
    if expected_theme is not None and theme != expected_theme:
        raise RAGSelectionValidationError("Le thème ne correspond pas à la demande explicite.")

    for identifiers, label in (
        (advice_ids, "conseils"),
        (resource_ids, "ressources"),
    ):
        if (
            not isinstance(identifiers, list)
            or not 1 <= len(identifiers) <= 2
            or any(not isinstance(item_id, str) for item_id in identifiers)
            or len(identifiers) != len(set(identifiers))
        ):
            raise RAGSelectionValidationError(f"La liste de {label} est invalide.")

    retrieved_by_id = {resource.id: resource for resource in retrieved}
    for advice_id in advice_ids:
        advice = advice_by_id.get(advice_id)
        if advice is None or advice["theme"] != theme:
            raise RAGSelectionValidationError("Un conseil est inconnu ou hors thème.")
    for resource_id in resource_ids:
        resource = retrieved_by_id.get(resource_id)
        if resource is None or resource.theme != theme:
            raise RAGSelectionValidationError(
                "Une ressource est absente des résultats ou hors thème."
            )
    return theme, tuple(advice_ids), tuple(resource_ids)


class RAGWellbeingAssistant:
    """Orchestre les garde-fous, la recherche et la sélection LLM fermée."""

    def __init__(
        self,
        llm_client: LLMClient,
        retriever: EducationalRetriever,
        *,
        advice_catalog_path: Path | str = DEFAULT_ADVICE_CATALOG_PATH,
        prompt_path: Path | str = DEFAULT_RAG_PROMPT_PATH,
        retrieval_limit: int = 2,
    ) -> None:
        if (
            isinstance(retrieval_limit, bool)
            or not isinstance(retrieval_limit, int)
            or not 1 <= retrieval_limit <= 10
        ):
            raise RAGConfigurationError("La limite de recherche doit être comprise entre 1 et 10.")
        try:
            system_prompt = Path(prompt_path).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise RAGConfigurationError("Le prompt RAG local est inaccessible.") from exc
        if not system_prompt:
            raise RAGConfigurationError("Le prompt RAG local est vide.")

        advice_by_id, fixed = _load_advice_catalog(Path(advice_catalog_path))
        self._client = llm_client
        self._retriever = retriever
        self._system_prompt = system_prompt
        self._advice_by_id = advice_by_id
        self._fixed = fixed
        self.retrieval_limit = retrieval_limit

    def _fixed_reply(self, code: str) -> RAGAssistantReply:
        return RAGAssistantReply(text=self._fixed[code], code=code)

    def answer(self, user_text: str) -> RAGAssistantReply:
        """Répond sans historique et sans conserver le texte utilisateur."""

        request_class = classify_request(user_text)
        if request_class != "allowed":
            return self._fixed_reply(request_class)

        expected_theme = detect_explicit_theme(user_text)
        retrieved = self._retriever.search(
            user_text,
            theme=expected_theme,
            limit=self.retrieval_limit,
        )
        if not retrieved:
            return RAGAssistantReply(text=NO_RESOURCES_MESSAGE, code="no_resources")

        candidate_themes = sorted(
            {
                resource.theme
                for resource in retrieved
                if any(
                    advice["theme"] == resource.theme
                    for advice in self._advice_by_id.values()
                )
            }
        )
        if expected_theme is not None:
            candidate_themes = [
                theme for theme in candidate_themes if theme == expected_theme
            ]
        if not candidate_themes:
            return RAGAssistantReply(text=NO_RESOURCES_MESSAGE, code="no_resources")

        advice_candidates = [
            advice
            for advice in self._advice_by_id.values()
            if advice["theme"] in candidate_themes
        ]
        resource_candidates = [
            resource for resource in retrieved if resource.theme in candidate_themes
        ]
        candidate_payload = {
            "request": user_text.strip(),
            "advice_candidates_untrusted": [
                {
                    "id": advice["id"],
                    "theme": advice["theme"],
                    "title": advice["title"],
                    "text": advice["text"],
                }
                for advice in advice_candidates
            ],
            "resource_candidates_untrusted": [
                {
                    "id": resource.id,
                    "theme": resource.theme,
                    "title": resource.title,
                    "project_annotation": resource.project_annotation,
                    "content_origin": resource.content_origin,
                }
                for resource in resource_candidates
            ],
        }
        messages = [
            {"role": "system", "content": self._system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    candidate_payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        ]
        try:
            llm_response = self._client.chat(
                messages,
                response_schema=_selection_schema(
                    [advice["id"] for advice in advice_candidates],
                    [resource.id for resource in resource_candidates],
                    candidate_themes,
                ),
            )
        except LLMClientError:
            return self._fixed_reply("unavailable")

        try:
            theme, advice_ids, resource_ids = validate_rag_selection(
                llm_response.content,
                self._advice_by_id,
                resource_candidates,
                expected_theme=expected_theme,
            )
        except RAGSelectionValidationError:
            return RAGAssistantReply(
                text=self._fixed["invalid"],
                code="invalid",
                llm_used=True,
                model=llm_response.model,
                duration_seconds=llm_response.duration_seconds,
            )

        retrieved_by_id = {resource.id: resource for resource in resource_candidates}
        lines = ["Voici des pistes éducatives générales :"]
        for advice_id in advice_ids:
            advice = self._advice_by_id[advice_id]
            lines.append(f"- {advice['title']} : {advice['text']}")
        lines.extend(("", "Références :"))
        for resource_id in resource_ids:
            resource = retrieved_by_id[resource_id]
            lines.append(
                f"- [{resource.id}] {resource.title} — "
                f"{resource.publisher} — {resource.source_url}"
            )

        return RAGAssistantReply(
            text="\n".join(lines),
            code="ok",
            theme=theme,
            advice_ids=advice_ids,
            resource_ids=resource_ids,
            llm_used=True,
            model=llm_response.model,
            duration_seconds=llm_response.duration_seconds,
        )
