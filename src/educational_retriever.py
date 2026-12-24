"""Recherche locale déterministe dans un catalogue de ressources éducatives."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


ALLOWED_THEMES = frozenset({"sommeil", "organisation", "stress", "activite"})
_RESOURCE_ID_PATTERN = re.compile(r"^RAG-(?:SOM|ORG|STR|ACT)-\d{2}$")
_LANGUAGE_PATTERN = re.compile(r"^[a-z]{2}$")
CONTENT_ORIGIN = "contenu_educatif_original_groupe_7_assiste_par_ia"
FRENCH_STOP_WORDS = [
    "a",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "dans",
    "de",
    "des",
    "du",
    "elle",
    "en",
    "et",
    "il",
    "la",
    "le",
    "les",
    "leur",
    "leurs",
    "pour",
    "sur",
    "un",
    "une",
]


class EducationalCatalogError(RuntimeError):
    """Le catalogue local de ressources est absent ou invalide."""


@dataclass(frozen=True)
class EducationalResource:
    """Ressource validée provenant exclusivement du catalogue local."""

    id: str
    theme: str
    title: str
    project_annotation: str
    content_origin: str
    publisher: str
    source_url: str
    source_language: str
    license_name: str
    license_url: str
    attribution: str
    accessed_on: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class RetrievedResource:
    """Résultat de recherche sans conservation de la requête."""

    id: str
    theme: str
    title: str
    project_annotation: str
    content_origin: str
    publisher: str
    source_url: str
    license_name: str
    attribution: str
    score: float


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EducationalCatalogError("Le catalogue contient une clé JSON dupliquée.")
        result[key] = value
    return result


def _is_valid_https_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and parsed.fragment == ""
        and (port is None or 1 <= port <= 65535)
    )


def _validated_date(value: str) -> str:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise EducationalCatalogError("La date de consultation est invalide.") from exc
    if parsed > date.today():
        raise EducationalCatalogError("La date de consultation ne peut pas être future.")
    return value


def _load_catalog(
    path: Path,
) -> tuple[str, str, str, tuple[EducationalResource, ...]]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw, object_pairs_hook=_strict_object)
    except EducationalCatalogError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EducationalCatalogError(
            "Le catalogue local de ressources est inaccessible ou invalide."
        ) from exc

    if not isinstance(data, dict) or set(data) != {
        "version",
        "language",
        "annotation_notice",
        "resources",
    }:
        raise EducationalCatalogError("Le schéma racine du catalogue est invalide.")
    version = data["version"]
    language = data["language"]
    annotation_notice = data["annotation_notice"]
    raw_resources = data["resources"]
    if not isinstance(version, str) or not version.strip():
        raise EducationalCatalogError("La version du catalogue est invalide.")
    if language != "fr":
        raise EducationalCatalogError("La langue du catalogue doit être le français.")
    if not isinstance(annotation_notice, str) or not annotation_notice.strip():
        raise EducationalCatalogError("La notice sur les annotations est invalide.")
    if not isinstance(raw_resources, list) or not raw_resources:
        raise EducationalCatalogError("Le catalogue doit contenir des ressources.")

    resources: list[EducationalResource] = []
    seen_ids: set[str] = set()
    expected_keys = {
        "id",
        "theme",
        "title",
        "project_annotation",
        "content_origin",
        "publisher",
        "source_url",
        "source_language",
        "license_name",
        "license_url",
        "attribution",
        "accessed_on",
        "keywords",
    }
    for raw_resource in raw_resources:
        if not isinstance(raw_resource, dict) or set(raw_resource) != expected_keys:
            raise EducationalCatalogError("Une ressource possède un schéma invalide.")
        text_keys = expected_keys - {"keywords"}
        if any(
            not isinstance(raw_resource[key], str) or not raw_resource[key].strip()
            for key in text_keys
        ):
            raise EducationalCatalogError("Une ressource contient une valeur invalide.")

        resource_id = raw_resource["id"].strip()
        theme = raw_resource["theme"].strip()
        source_language = raw_resource["source_language"].strip()
        keywords = raw_resource["keywords"]
        if not _RESOURCE_ID_PATTERN.fullmatch(resource_id):
            raise EducationalCatalogError("Un identifiant de ressource est invalide.")
        if resource_id in seen_ids:
            raise EducationalCatalogError("Un identifiant de ressource est dupliqué.")
        if theme not in ALLOWED_THEMES:
            raise EducationalCatalogError("Une ressource possède un thème non autorisé.")
        if raw_resource["content_origin"].strip() != CONTENT_ORIGIN:
            raise EducationalCatalogError("L'origine du contenu éducatif est invalide.")
        if not _LANGUAGE_PATTERN.fullmatch(source_language):
            raise EducationalCatalogError("La langue source est invalide.")
        if not _is_valid_https_url(raw_resource["source_url"].strip()):
            raise EducationalCatalogError("Une ressource possède une URL source invalide.")
        if not _is_valid_https_url(raw_resource["license_url"].strip()):
            raise EducationalCatalogError("Une ressource possède une URL de licence invalide.")
        if (
            not isinstance(keywords, list)
            or not keywords
            or any(not isinstance(keyword, str) or not keyword.strip() for keyword in keywords)
        ):
            raise EducationalCatalogError("Les mots-clés d'une ressource sont invalides.")
        normalised_keywords = tuple(keyword.strip() for keyword in keywords)
        if len(normalised_keywords) != len(set(normalised_keywords)):
            raise EducationalCatalogError("Un mot-clé est dupliqué.")

        seen_ids.add(resource_id)
        resources.append(
            EducationalResource(
                id=resource_id,
                theme=theme,
                title=raw_resource["title"].strip(),
                project_annotation=raw_resource["project_annotation"].strip(),
                content_origin=CONTENT_ORIGIN,
                publisher=raw_resource["publisher"].strip(),
                source_url=raw_resource["source_url"].strip(),
                source_language=source_language,
                license_name=raw_resource["license_name"].strip(),
                license_url=raw_resource["license_url"].strip(),
                attribution=raw_resource["attribution"].strip(),
                accessed_on=_validated_date(raw_resource["accessed_on"].strip()),
                keywords=normalised_keywords,
            )
        )
    return version.strip(), language, annotation_notice.strip(), tuple(resources)


class EducationalRetriever:
    """Index TF-IDF local, déterministe et sans journalisation des requêtes."""

    def __init__(self, catalog_path: Path | str, *, min_score: float = 0.10) -> None:
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
            raise ValueError("Le seuil de pertinence doit être numérique.")
        if not math.isfinite(float(min_score)) or not 0.0 <= float(min_score) <= 1.0:
            raise ValueError("Le seuil de pertinence doit être compris entre 0 et 1.")

        self.catalog_path = Path(catalog_path)
        self.min_score = float(min_score)
        (
            self.version,
            self.language,
            self.annotation_notice,
            self._resources,
        ) = _load_catalog(self.catalog_path)
        self._resources_by_id = {resource.id: resource for resource in self._resources}
        documents = [
            " ".join(
                (
                    resource.theme,
                    resource.title,
                    resource.project_annotation,
                    *resource.keywords,
                )
            )
            for resource in self._resources
        ]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words=FRENCH_STOP_WORDS,
            ngram_range=(1, 2),
            norm="l2",
        )
        self._matrix = self._vectorizer.fit_transform(documents)

    def search(
        self,
        query: str,
        theme: str | None = None,
        limit: int = 2,
    ) -> list[RetrievedResource]:
        """Retourne les meilleurs candidats au-dessus du seuil configuré."""

        if theme is not None and theme not in ALLOWED_THEMES:
            raise ValueError("Le thème de recherche n'est pas autorisé.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("La limite de résultats doit être un entier strictement positif.")
        if not isinstance(query, str) or not query.strip():
            return []

        query_vector = self._vectorizer.transform([query])
        if query_vector.nnz == 0:
            return []
        scores = linear_kernel(query_vector, self._matrix).ravel()
        ranked: list[tuple[float, EducationalResource]] = []
        for index, resource in enumerate(self._resources):
            score = float(scores[index])
            if theme is not None and resource.theme != theme:
                continue
            if score >= self.min_score:
                ranked.append((score, resource))
        ranked.sort(key=lambda item: (-item[0], item[1].id))

        return [
            RetrievedResource(
                id=resource.id,
                theme=resource.theme,
                title=resource.title,
                project_annotation=resource.project_annotation,
                content_origin=resource.content_origin,
                publisher=resource.publisher,
                source_url=resource.source_url,
                license_name=resource.license_name,
                attribution=resource.attribution,
                score=score,
            )
            for score, resource in ranked[:limit]
        ]

    def get_resource(self, resource_id: str) -> EducationalResource | None:
        """Retourne la fiche canonique exacte, sans correction implicite de l'ID."""

        if not isinstance(resource_id, str):
            raise ValueError("L'identifiant de ressource doit être textuel.")
        return self._resources_by_id.get(resource_id)
