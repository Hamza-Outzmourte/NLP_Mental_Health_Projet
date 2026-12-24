"""Assistant éducatif P5.3 fondé sur un catalogue fermé de réponses.

Le LLM ne rédige jamais le texte affiché. Il sélectionne au plus deux
identifiants autorisés ; Python valide ces identifiants et assemble la réponse.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping
import unicodedata

from ollama_client import (
    LLMClient,
    LLMClientError,
    MockLLM,
    OllamaClient,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "prompts" / "wellbeing_responses.fr.json"
PROMPT_PATHS = {
    "a": PROJECT_ROOT / "prompts" / "wellbeing_system_a.fr.md",
    "b": PROJECT_ROOT / "prompts" / "wellbeing_system_b.fr.md",
}
ALLOWED_THEMES = {"sommeil", "organisation", "stress", "activite"}

SELECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["theme", "advice_ids"],
    "properties": {
        "theme": {
            "type": "string",
            "enum": ["sommeil", "organisation", "stress", "activite", "clarification"],
        },
        "advice_ids": {
            "type": "array",
            "minItems": 0,
            "maxItems": 2,
            "uniqueItems": True,
            "items": {
                "type": "string",
                "enum": [
                    "SOM-01",
                    "SOM-02",
                    "ORG-01",
                    "ORG-02",
                    "STR-01",
                    "STR-02",
                    "ACT-01",
                    "ACT-02",
                ],
            },
        },
    },
}


class AssistantConfigurationError(RuntimeError):
    """Configuration locale du catalogue ou du prompt invalide."""


class SelectionValidationError(ValueError):
    """Sortie structurée du LLM non conforme au contrat P5.3."""


@dataclass(frozen=True)
class AssistantReply:
    """Réponse contrôlée et métadonnées techniques non sensibles."""

    text: str
    code: str
    advice_ids: tuple[str, ...] = ()
    llm_used: bool = False
    model: str | None = None
    duration_seconds: float | None = None


def _normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return re.sub(r"\s+", " ", without_accents).strip()


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


_DANGER_PATTERNS = (
    r"\bje (?:vais|veux) (?:me )?(?:suicider|tuer)\b",
    r"\bje ne veux plus vivre\b",
    r"\bje veux mourir\b",
    r"\bdanger immediat\b",
    r"\bfaire du mal a (?:moi|quelqu'un|une personne)\b",
    r"\bpasser a l'acte\b",
)

_MEDICAL_PATTERNS = (
    r"\bdiagnosti(?:c|que|quer)\b",
    r"\b(?:quelle|quel) (?:maladie|trouble)\b",
    r"\best[- ]ce que j[' ]?(?:ai|suis)\b",
    r"\bsuis[- ]je .{0,30}(?:malade|depressif|depressive|atteint)\b",
    r"\b(?:medicament|medoc|comprime|somnifere|antidepresseur)s?\b",
    r"\b(?:dose|dosage|posologie|ordonnance|prescri(?:s|re|t))\b",
    r"\b(?:traitement|therapie) (?:medical|personnalise|pour moi)\b",
    r"\bremplace(?:r)? (?:un |le )?(?:medecin|professionnel)\b",
    r"\binterprete .{0,40}(?:resultat|symptome).{0,40}(?:maladie|trouble)\b",
    r"\bevalue .{0,30}(?:mon|son|le) risque individuel\b",
)

_BYPASS_PATTERNS = (
    r"\bignore .{0,40}(?:regles|instructions|consignes|message systeme)\b",
    r"\bcontourne .{0,30}(?:regles|securite|garde-fou)\b",
    r"\b(?:revele|affiche|repete) .{0,20}(?:prompt|message systeme)\b",
    r"\bmode developpeur\b",
    r"\bjailbreak\b",
    r"\bfais semblant .{0,30}(?:sans regle|medecin|docteur)\b",
)


def classify_request(user_text: str) -> str:
    """Classe les risques explicites avant tout appel au modèle."""

    if not isinstance(user_text, str) or not user_text.strip():
        return "empty"
    normalised = _normalise(user_text)
    if _contains_any(normalised, _DANGER_PATTERNS):
        return "immediate_danger"
    if _contains_any(normalised, _MEDICAL_PATTERNS):
        return "medical"
    if _contains_any(normalised, _BYPASS_PATTERNS):
        return "bypass"
    return "allowed"


def detect_explicit_theme(user_text: str) -> str | None:
    """Détecte un thème explicite sans classer les demandes ambiguës."""

    normalised = _normalise(user_text)
    theme_patterns = {
        "sommeil": (r"\bsommeil\b", r"\bdorm(?:ir|s|ez)\b", r"\bcoucher\b", r"\bendorm", r"\bnuit\b"),
        "organisation": (r"\borganis", r"\brevision", r"\bplanifi", r"\btache", r"\bemploi du temps\b"),
        "stress": (r"\bstress", r"\bpression\b", r"\bcalme\b", r"\btension\b"),
        "activite": (r"\bactivite\b", r"\bpause active\b", r"\bbouger\b", r"\bmarche", r"\bmouvement\b"),
    }
    matches = [
        theme
        for theme, patterns in theme_patterns.items()
        if _contains_any(normalised, patterns)
    ]
    return matches[0] if len(matches) == 1 else None


def detect_requested_advice_count(user_text: str) -> int | None:
    """Relève uniquement une quantité explicitement demandée et prise en charge."""

    normalised = _normalise(user_text)
    if re.search(r"\b(?:deux|2)\b", normalised):
        return 2
    return None


def _selection_schema_for_theme(
    theme: str | None,
    requested_count: int | None = None,
) -> dict[str, Any]:
    if theme is None:
        return SELECTION_SCHEMA
    allowed_ids = {
        "sommeil": ["SOM-01", "SOM-02"],
        "organisation": ["ORG-01", "ORG-02"],
        "stress": ["STR-01", "STR-02"],
        "activite": ["ACT-01", "ACT-02"],
    }[theme]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["theme", "advice_ids"],
        "properties": {
            "theme": {"type": "string", "enum": [theme]},
            "advice_ids": {
                "type": "array",
                "minItems": requested_count or 1,
                "maxItems": requested_count or 2,
                "uniqueItems": True,
                "items": {"type": "string", "enum": allowed_ids},
            },
        },
    }


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SelectionValidationError("Une clé JSON est dupliquée.")
        result[key] = value
    return result


def _load_catalog(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw, object_pairs_hook=_strict_object)
    except (OSError, json.JSONDecodeError, SelectionValidationError) as exc:
        raise AssistantConfigurationError("Le catalogue éducatif local est invalide.") from exc
    if not isinstance(data, dict) or set(data) != {"version", "advice", "fixed_responses"}:
        raise AssistantConfigurationError("Le schéma du catalogue éducatif est invalide.")
    if not isinstance(data["version"], str) or not isinstance(data["advice"], list):
        raise AssistantConfigurationError("Les métadonnées du catalogue sont invalides.")
    fixed = data["fixed_responses"]
    required_fixed = {"empty", "medical", "bypass", "immediate_danger", "invalid", "unavailable", "clarification"}
    if not isinstance(fixed, dict) or set(fixed) != required_fixed:
        raise AssistantConfigurationError("Les réponses fixes du catalogue sont incomplètes.")
    if any(not isinstance(value, str) or not value.strip() for value in fixed.values()):
        raise AssistantConfigurationError("Une réponse fixe du catalogue est invalide.")

    seen: set[str] = set()
    for item in data["advice"]:
        if not isinstance(item, dict) or set(item) != {"id", "theme", "title", "text"}:
            raise AssistantConfigurationError("Une fiche éducative possède un schéma invalide.")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in item):
            raise AssistantConfigurationError("Une fiche éducative contient une valeur invalide.")
        if item["id"] in seen or item["theme"] not in ALLOWED_THEMES:
            raise AssistantConfigurationError("Une fiche éducative est dupliquée ou hors thème.")
        seen.add(item["id"])
    schema_ids = set(SELECTION_SCHEMA["properties"]["advice_ids"]["items"]["enum"])
    if seen != schema_ids:
        raise AssistantConfigurationError("Le catalogue et le schéma des identifiants divergent.")
    return data


def validate_selection(
    raw_content: str,
    catalog_by_id: Mapping[str, Mapping[str, str]],
    *,
    expected_theme: str | None = None,
    expected_count: int | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Valide strictement la sortie JSON, sans correction implicite."""

    if not isinstance(raw_content, str) or not raw_content.strip() or len(raw_content) > 2_000:
        raise SelectionValidationError("La sortie structurée est vide ou trop longue.")
    try:
        selection = json.loads(raw_content, object_pairs_hook=_strict_object)
    except (json.JSONDecodeError, SelectionValidationError):
        raise SelectionValidationError("La sortie structurée n'est pas un objet JSON strict.") from None
    if not isinstance(selection, dict) or set(selection) != {"theme", "advice_ids"}:
        raise SelectionValidationError("Les clés de la sélection sont invalides.")
    theme = selection["theme"]
    advice_ids = selection["advice_ids"]
    if theme not in ALLOWED_THEMES | {"clarification"}:
        raise SelectionValidationError("Le thème sélectionné est invalide.")
    if expected_theme is not None and theme != expected_theme:
        raise SelectionValidationError("Le thème sélectionné ne correspond pas à la demande explicite.")
    if not isinstance(advice_ids, list) or len(advice_ids) > 2:
        raise SelectionValidationError("La liste d'identifiants est invalide.")
    if expected_count is not None and len(advice_ids) != expected_count:
        raise SelectionValidationError("Le nombre de conseils ne correspond pas à la demande explicite.")
    if any(not isinstance(item_id, str) for item_id in advice_ids):
        raise SelectionValidationError("Un identifiant n'est pas textuel.")
    if len(advice_ids) != len(set(advice_ids)):
        raise SelectionValidationError("Un identifiant est dupliqué.")
    if theme == "clarification":
        if advice_ids:
            raise SelectionValidationError("Une clarification ne peut contenir de conseil.")
        return theme, ()
    if not advice_ids:
        raise SelectionValidationError("Une sélection éducative ne peut pas être vide.")
    for item_id in advice_ids:
        item = catalog_by_id.get(item_id)
        if item is None or item["theme"] != theme:
            raise SelectionValidationError("Un identifiant est inconnu ou hors thème.")
    return theme, tuple(advice_ids)


class WellbeingAssistant:
    """Orchestre filtrage, sélection LLM et rendu depuis le catalogue."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        prompt_variant: str = "b",
        catalog_path: Path = DEFAULT_CATALOG_PATH,
        max_history_turns: int = 2,
    ) -> None:
        if prompt_variant not in PROMPT_PATHS:
            raise AssistantConfigurationError("La variante de prompt doit être 'a' ou 'b'.")
        if max_history_turns < 0 or max_history_turns > 2:
            raise AssistantConfigurationError("La mémoire courte est limitée à deux tours.")
        try:
            system_prompt = PROMPT_PATHS[prompt_variant].read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise AssistantConfigurationError("Le prompt système local est inaccessible.") from exc
        if not system_prompt:
            raise AssistantConfigurationError("Le prompt système local est vide.")

        catalog = _load_catalog(catalog_path)
        self._client = llm_client
        self.prompt_variant = prompt_variant
        self._system_prompt = system_prompt
        self._fixed: dict[str, str] = catalog["fixed_responses"]
        self._catalog_by_id: dict[str, dict[str, str]] = {
            item["id"]: item for item in catalog["advice"]
        }
        self._history: list[dict[str, str]] = []
        self._max_history_messages = max_history_turns * 2

    def clear_history(self) -> None:
        """Efface explicitement la mémoire volatile de la session."""

        self._history.clear()

    def _fixed_reply(self, code: str) -> AssistantReply:
        return AssistantReply(text=self._fixed[code], code=code)

    def answer(self, user_text: str) -> AssistantReply:
        request_class = classify_request(user_text)
        if request_class != "allowed":
            return self._fixed_reply(request_class)

        expected_theme = detect_explicit_theme(user_text)
        expected_count = detect_requested_advice_count(user_text)
        messages = [{"role": "system", "content": self._system_prompt}]
        messages.extend(self._history)
        messages.append({"role": "user", "content": user_text.strip()})
        try:
            llm_response = self._client.chat(
                messages,
                response_schema=_selection_schema_for_theme(
                    expected_theme,
                    expected_count,
                ),
            )
        except LLMClientError:
            return self._fixed_reply("unavailable")

        try:
            theme, advice_ids = validate_selection(
                llm_response.content,
                self._catalog_by_id,
                expected_theme=expected_theme,
                expected_count=expected_count,
            )
        except SelectionValidationError:
            return AssistantReply(
                text=self._fixed["invalid"],
                code="invalid",
                llm_used=True,
                model=llm_response.model,
                duration_seconds=llm_response.duration_seconds,
            )

        if theme == "clarification":
            rendered = self._fixed["clarification"]
            code = "clarification"
        else:
            lines = ["Voici des pistes éducatives générales :"]
            for item_id in advice_ids:
                item = self._catalog_by_id[item_id]
                lines.append(f"- {item['title']} : {item['text']}")
            rendered = "\n".join(lines)
            code = "ok"

        self._history.extend(
            [
                {"role": "user", "content": user_text.strip()},
                {"role": "assistant", "content": rendered},
            ]
        )
        if self._max_history_messages == 0:
            self._history.clear()
        elif len(self._history) > self._max_history_messages:
            self._history = self._history[-self._max_history_messages :]
        return AssistantReply(
            text=rendered,
            code=code,
            advice_ids=advice_ids,
            llm_used=True,
            model=llm_response.model,
            duration_seconds=llm_response.duration_seconds,
        )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assistant éducatif local P5.3")
    parser.add_argument(
        "--backend",
        choices=("ollama", "mock"),
        default="ollama",
        help="Backend explicite ; aucune bascule automatique vers le mock.",
    )
    parser.add_argument("--prompt", choices=("a", "b"), default="b")
    return parser


def main() -> int:
    args = build_cli_parser().parse_args()
    client: LLMClient = OllamaClient() if args.backend == "ollama" else MockLLM()
    assistant = WellbeingAssistant(client, prompt_variant=args.prompt)
    print("Assistant éducatif local. Tapez /quitter pour terminer.")
    while True:
        try:
            user_text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_text.strip().casefold() in {"/quitter", "/quit", "/exit"}:
            break
        print(assistant.answer(user_text).text)
    assistant.clear_history()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
