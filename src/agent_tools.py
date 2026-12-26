"""Deux outils locaux stricts pour l'agent éducatif P7."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping

from educational_retriever import (
    ALLOWED_THEMES,
    EducationalResource,
    EducationalRetriever,
    RetrievedResource,
)


SEARCH_TOOL_NAME = "search_educational_resources"
GET_TOOL_NAME = "get_educational_resource"
RESOURCE_ID_PATTERN = re.compile(r"^RAG-(?:SOM|ORG|STR|ACT)-\d{2}$")


class ToolExecutionError(RuntimeError):
    """Erreur d'outil contrôlée et sans contenu utilisateur."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SearchToolResult:
    resources: tuple[RetrievedResource, ...]
    fallback_used: bool = False
    initial_theme: str | None = None


@dataclass(frozen=True)
class ResourceToolResult:
    resource: EducationalResource


class EducationalToolbox:
    """Registre fermé des outils locaux autorisés."""

    def __init__(self, retriever: EducationalRetriever) -> None:
        self._retriever = retriever

    @property
    def tool_names(self) -> tuple[str, str]:
        return SEARCH_TOOL_NAME, GET_TOOL_NAME

    def search_resources(
        self,
        arguments: Mapping[str, Any],
        *,
        allow_global_fallback: bool = False,
    ) -> SearchToolResult:
        if not isinstance(arguments, Mapping) or set(arguments) != {
            "query",
            "theme",
            "limit",
        }:
            raise ToolExecutionError("invalid_arguments", "Arguments de recherche invalides.")
        query = arguments["query"]
        theme = arguments["theme"]
        limit = arguments["limit"]
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ToolExecutionError("invalid_arguments", "Requête de recherche invalide.")
        if theme is not None and theme not in ALLOWED_THEMES:
            raise ToolExecutionError("invalid_arguments", "Thème de recherche invalide.")
        if not isinstance(allow_global_fallback, bool):
            raise ToolExecutionError("invalid_arguments", "Option de repli invalide.")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 2:
            raise ToolExecutionError("invalid_arguments", "Limite de recherche invalide.")

        fallback_used = False
        try:
            resources = tuple(self._retriever.search(query, theme=theme, limit=limit))
            if not resources and allow_global_fallback and theme is not None:
                resources = tuple(self._retriever.search(query, theme=None, limit=limit))
                fallback_used = bool(resources)
        except (ValueError, RuntimeError):
            raise ToolExecutionError("tool_failure", "La recherche locale a échoué.") from None
        if not resources:
            raise ToolExecutionError("no_resources", "Aucune ressource pertinente.")
        ids: set[str] = set()
        for resource in resources:
            if (
                not RESOURCE_ID_PATTERN.fullmatch(resource.id)
                or resource.id in ids
                or resource.theme not in ALLOWED_THEMES
                or (theme is not None and not fallback_used and resource.theme != theme)
                or not math.isfinite(resource.score)
                or not 0.0 <= resource.score <= 1.0
            ):
                raise ToolExecutionError("invalid_tool_result", "Résultat de recherche invalide.")
            ids.add(resource.id)
        if len(resources) > limit:
            raise ToolExecutionError("invalid_tool_result", "Trop de résultats de recherche.")
        return SearchToolResult(
            resources=resources,
            fallback_used=fallback_used,
            initial_theme=theme,
        )

    def get_resource(
        self,
        arguments: Mapping[str, Any],
        *,
        allowed_resource_ids: frozenset[str],
    ) -> ResourceToolResult:
        if not isinstance(arguments, Mapping) or set(arguments) != {"resource_id"}:
            raise ToolExecutionError("invalid_arguments", "Arguments de consultation invalides.")
        resource_id = arguments["resource_id"]
        if not isinstance(resource_id, str) or not RESOURCE_ID_PATTERN.fullmatch(resource_id):
            raise ToolExecutionError("invalid_arguments", "Identifiant de ressource invalide.")
        if resource_id not in allowed_resource_ids:
            raise ToolExecutionError(
                "resource_not_allowed",
                "La ressource n'appartient pas au parcours autorisé.",
            )
        try:
            resource = self._retriever.get_resource(resource_id)
        except (ValueError, RuntimeError):
            raise ToolExecutionError("tool_failure", "La consultation locale a échoué.") from None
        if resource is None:
            raise ToolExecutionError("resource_not_found", "Ressource locale inconnue.")
        if resource.id != resource_id or resource.theme not in ALLOWED_THEMES:
            raise ToolExecutionError("invalid_tool_result", "Fiche de ressource invalide.")
        return ResourceToolResult(resource=resource)

    def execute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        allowed_resource_ids: frozenset[str] = frozenset(),
        allow_global_fallback: bool = False,
    ) -> SearchToolResult | ResourceToolResult:
        if tool_name == SEARCH_TOOL_NAME:
            return self.search_resources(
                arguments,
                allow_global_fallback=allow_global_fallback,
            )
        if tool_name == GET_TOOL_NAME:
            return self.get_resource(
                arguments,
                allowed_resource_ids=allowed_resource_ids,
            )
        raise ToolExecutionError("unknown_tool", "Nom d'outil non autorisé.")
