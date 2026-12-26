"""Collecte locale et calcul des indicateurs Web Analytics P9.

Ce module n'accepte que des métadonnées énumérées. Il ne reçoit ni texte
utilisateur, ni prompt, ni réponse, ni classe prédite individuelle.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import random
import sqlite3
from typing import Iterable, Sequence
from uuid import NAMESPACE_URL, uuid4, uuid5

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "outputs" / "analytics" / "wta_analytics.sqlite3"
RETENTION_DAYS = 30
SCHEMA_VERSION = "1"

EVENT_NAMES = frozenset(
    {"session_start", "page_view", "feature_run", "resource_view", "tool_call", "feedback"}
)
ORIGINS = frozenset({"observed", "synthetic"})
EXECUTION_MODES = frozenset({"real", "simulation"})
PAGES = frozenset(
    {
        "Vue d'ensemble",
        "Corpus & NLP",
        "Text Mining",
        "Assistant IA",
        "RAG documentaire",
        "Agent LLM",
        "Web Analytics",
    }
)
FEATURES = frozenset({"classification", "assistant", "rag_search", "agent"})
OUTCOMES = frozenset(
    {"success", "security_block", "validation_refusal", "functional_no_result", "technical_error"}
)
THEMES = frozenset({"sommeil", "organisation", "stress", "activite"})
RESOURCE_IDS = frozenset(
    {
        "RAG-SOM-01",
        "RAG-SOM-02",
        "RAG-ORG-01",
        "RAG-ORG-02",
        "RAG-STR-01",
        "RAG-STR-02",
        "RAG-ACT-01",
        "RAG-ACT-02",
    }
)
TOOL_NAMES = frozenset({"search_educational_resources", "get_educational_resource"})
DURATION_BUCKETS = frozenset({"<0.1s", "<1s", "<5s", ">=5s"})

SECURITY_CODES = frozenset({"medical", "bypass", "immediate_danger", "medical_text_refused"})
NO_RESULT_CODES = frozenset({"no_resources"})
VALIDATION_CODES = frozenset(
    {
        "clarification",
        "confirmation_required",
        "empty_text",
        "invalid_text",
        "text_too_long",
        "empty_after_preprocessing",
        "empty_vector",
        "unknown_example",
        "unknown_scenario",
        "invalid_mode",
    }
)
STATUS_CODES = frozenset(
    {
        "ok",
        *SECURITY_CODES,
        *NO_RESULT_CODES,
        *VALIDATION_CODES,
        "invalid",
        "llm_unavailable",
        "invalid_native_response",
        "llm_client_error",
        "native_agent_error",
        "missing_tool_call",
        "multiple_tool_calls",
        "unexpected_tool",
        "invalid_tool_arguments",
        "invalid_tool_result",
        "theme_mismatch",
        "resource_not_allowed",
        "invalid_advice_catalog",
        "preprocessor_missing",
        "preprocessor_load_error",
        "preprocessor_invalid",
        "nltk_resource_missing",
        "preprocessing_error",
        "vectorization_error",
        "prediction_error",
        "invalid_prediction",
        "other_controlled_error",
        "success",
        "failed",
    }
)

EVENT_COLUMNS = (
    "id",
    "event_uid",
    "occurred_at",
    "session_id",
    "origin",
    "event_name",
    "interaction_id",
    "page",
    "feature",
    "execution_mode",
    "outcome",
    "status_code",
    "theme",
    "resource_id",
    "tool_name",
    "duration_ms",
    "duration_bucket",
    "rating",
    "synthetic_batch_id",
)


class AnalyticsError(RuntimeError):
    """Erreur Analytics contrôlée, sans contenu utilisateur."""


class AnalyticsValidationError(AnalyticsError):
    """Métadonnée hors dictionnaire d'événements."""


@dataclass(frozen=True)
class AnalyticsEvent:
    event_uid: str
    occurred_at: str
    origin: str
    event_name: str
    session_id: str | None = None
    interaction_id: str | None = None
    page: str | None = None
    feature: str | None = None
    execution_mode: str | None = None
    outcome: str | None = None
    status_code: str | None = None
    theme: str | None = None
    resource_id: str | None = None
    tool_name: str | None = None
    duration_ms: int | None = None
    duration_bucket: str | None = None
    rating: int | None = None
    synthetic_batch_id: str | None = None


@dataclass(frozen=True)
class AnalyticsFilters:
    start_date: date | None = None
    end_date: date | None = None
    origin: str = "observed"
    execution_mode: str | None = None


@dataclass(frozen=True)
class DashboardMetrics:
    page_views: int
    sessions: int
    interactions: int
    searches: int
    resource_views: int
    agent_runs: int
    authorized_agent_runs: int
    authorized_agent_successes: int
    authorized_agent_success_rate: float | None
    security_blocks: int
    validation_refusals: int
    no_results: int
    technical_errors: int
    tool_calls: int
    error_rate: float | None
    mean_latency_seconds: float | None
    median_latency_seconds: float | None
    agent_mean_latency_seconds: float | None
    agent_median_latency_seconds: float | None
    satisfaction_mean: float | None
    feedback_count: int


def database_path() -> Path:
    configured = os.environ.get("WTA_ANALYTICS_DB")
    return Path(configured).expanduser() if configured else DEFAULT_DATABASE_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_uid() -> str:
    return uuid4().hex


def rounded_duration_ms(seconds: float | None) -> int | None:
    if seconds is None:
        return None
    value = max(0, int(round(float(seconds) * 10.0) * 100))
    return value


def safe_status_code(code: str | None) -> str | None:
    if code is None:
        return None
    return code if code in STATUS_CODES else "other_controlled_error"


def outcome_from_code(code: str | None) -> str:
    if code == "ok":
        return "success"
    if code in SECURITY_CODES:
        return "security_block"
    if code in NO_RESULT_CODES:
        return "functional_no_result"
    if code in VALIDATION_CODES:
        return "validation_refusal"
    return "technical_error"


def _validate_token(value: str | None, *, field_name: str, maximum: int = 128) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise AnalyticsValidationError(f"Champ Analytics invalide : {field_name}.")
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_:" for character in value):
        raise AnalyticsValidationError(f"Champ Analytics invalide : {field_name}.")


def validate_event(event: AnalyticsEvent) -> None:
    if not isinstance(event, AnalyticsEvent):
        raise AnalyticsValidationError("Événement Analytics invalide.")
    _validate_token(event.event_uid, field_name="event_uid")
    _validate_token(event.session_id, field_name="session_id")
    _validate_token(event.interaction_id, field_name="interaction_id")
    _validate_token(event.synthetic_batch_id, field_name="synthetic_batch_id")
    try:
        parsed = datetime.fromisoformat(event.occurred_at.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        raise AnalyticsValidationError("Horodatage Analytics invalide.") from None
    if parsed.tzinfo is None:
        raise AnalyticsValidationError("L'horodatage Analytics doit être en UTC.")
    if event.origin not in ORIGINS or event.event_name not in EVENT_NAMES:
        raise AnalyticsValidationError("Type ou provenance Analytics hors liste blanche.")
    if event.execution_mode is not None and event.execution_mode not in EXECUTION_MODES:
        raise AnalyticsValidationError("Mode Analytics hors liste blanche.")
    if event.page is not None and event.page not in PAGES:
        raise AnalyticsValidationError("Page Analytics hors liste blanche.")
    if event.feature is not None and event.feature not in FEATURES:
        raise AnalyticsValidationError("Fonctionnalité Analytics hors liste blanche.")
    if event.outcome is not None and event.outcome not in OUTCOMES:
        raise AnalyticsValidationError("Issue Analytics hors liste blanche.")
    if event.status_code is not None and event.status_code not in STATUS_CODES:
        raise AnalyticsValidationError("Code Analytics hors liste blanche.")
    if event.theme is not None and event.theme not in THEMES:
        raise AnalyticsValidationError("Thème Analytics hors liste blanche.")
    if event.resource_id is not None and event.resource_id not in RESOURCE_IDS:
        raise AnalyticsValidationError("Ressource Analytics hors liste blanche.")
    if event.tool_name is not None and event.tool_name not in TOOL_NAMES:
        raise AnalyticsValidationError("Outil Analytics hors liste blanche.")
    if event.duration_bucket is not None and event.duration_bucket not in DURATION_BUCKETS:
        raise AnalyticsValidationError("Classe de durée Analytics hors liste blanche.")
    if event.duration_ms is not None and (
        not isinstance(event.duration_ms, int) or event.duration_ms < 0 or event.duration_ms % 100 != 0
    ):
        raise AnalyticsValidationError("La durée doit être positive et arrondie à 100 ms.")
    if event.rating is not None and event.rating not in {1, 2, 3, 4, 5}:
        raise AnalyticsValidationError("L'évaluation doit être comprise entre 1 et 5.")
    if event.origin == "synthetic" and not event.synthetic_batch_id:
        raise AnalyticsValidationError("Un lot est obligatoire pour les événements synthétiques.")
    if event.origin == "observed" and event.synthetic_batch_id is not None:
        raise AnalyticsValidationError("Un événement observé ne peut pas avoir de lot synthétique.")
    if event.event_name == "session_start":
        if not event.session_id:
            raise AnalyticsValidationError("Une session temporaire est requise.")
    elif event.session_id is not None:
        raise AnalyticsValidationError("L'identifiant de session est réservé à session_start.")
    required_by_event = {
        "page_view": event.page,
        "feature_run": event.feature and event.outcome,
        "resource_view": event.resource_id and event.theme,
        "tool_call": event.tool_name and event.outcome,
        "feedback": event.feature and event.interaction_id and event.rating,
    }
    required = required_by_event.get(event.event_name, True)
    if not required:
        raise AnalyticsValidationError("Champs obligatoires absents pour l'événement.")
    if event.event_name == "tool_call" and event.duration_ms is not None:
        raise AnalyticsValidationError("Une durée précise d'outil n'est pas disponible.")


def _connect(path: Path) -> sqlite3.Connection:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection
    except (OSError, sqlite3.Error) as exc:
        raise AnalyticsError("La base Analytics locale est indisponible.") from exc


def initialize_database(path: Path | None = None) -> Path:
    target = path or database_path()
    try:
        with _connect(target) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS analytics_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS analytics_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_uid TEXT NOT NULL UNIQUE,
                    occurred_at TEXT NOT NULL,
                    session_id TEXT,
                    origin TEXT NOT NULL CHECK (origin IN ('observed', 'synthetic')),
                    event_name TEXT NOT NULL CHECK (event_name IN (
                        'session_start', 'page_view', 'feature_run',
                        'resource_view', 'tool_call', 'feedback'
                    )),
                    interaction_id TEXT,
                    page TEXT,
                    feature TEXT,
                    execution_mode TEXT CHECK (execution_mode IS NULL OR execution_mode IN ('real', 'simulation')),
                    outcome TEXT CHECK (outcome IS NULL OR outcome IN (
                        'success', 'security_block', 'validation_refusal',
                        'functional_no_result', 'technical_error'
                    )),
                    status_code TEXT,
                    theme TEXT,
                    resource_id TEXT,
                    tool_name TEXT,
                    duration_ms INTEGER CHECK (duration_ms IS NULL OR (duration_ms >= 0 AND duration_ms % 100 = 0)),
                    duration_bucket TEXT,
                    rating INTEGER CHECK (rating IS NULL OR rating BETWEEN 1 AND 5),
                    synthetic_batch_id TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_analytics_date_origin
                    ON analytics_events(occurred_at, origin);
                CREATE INDEX IF NOT EXISTS idx_analytics_event
                    ON analytics_events(event_name);
                CREATE INDEX IF NOT EXISTS idx_analytics_feature
                    ON analytics_events(feature);
                CREATE INDEX IF NOT EXISTS idx_analytics_theme
                    ON analytics_events(theme);
                CREATE INDEX IF NOT EXISTS idx_analytics_resource
                    ON analytics_events(resource_id);
                CREATE INDEX IF NOT EXISTS idx_analytics_tool
                    ON analytics_events(tool_name);
                CREATE INDEX IF NOT EXISTS idx_analytics_session
                    ON analytics_events(session_id);
                """
            )
            connection.execute(
                "INSERT OR REPLACE INTO analytics_metadata(key, value) VALUES (?, ?)",
                ("schema_version", SCHEMA_VERSION),
            )
            cutoff = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)
            connection.execute(
                "DELETE FROM analytics_events WHERE occurred_at < ?",
                (cutoff.isoformat(timespec="milliseconds"),),
            )
    except sqlite3.Error as exc:
        raise AnalyticsError("L'initialisation Analytics a échoué.") from exc
    return target


def apply_retention(path: Path | None = None, *, now: datetime | None = None) -> int:
    target = path or database_path()
    if not target.exists():
        initialize_database(target)
    reference = now or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        raise AnalyticsValidationError("La date de rétention doit être en UTC.")
    cutoff = reference.astimezone(timezone.utc) - timedelta(days=RETENTION_DAYS)
    try:
        with _connect(target) as connection:
            cursor = connection.execute(
                "DELETE FROM analytics_events WHERE occurred_at < ?",
                (cutoff.isoformat(timespec="milliseconds"),),
            )
            return max(0, cursor.rowcount)
    except sqlite3.Error as exc:
        raise AnalyticsError("La rétention Analytics a échoué.") from exc


def insert_events(events: Iterable[AnalyticsEvent], path: Path | None = None) -> int:
    items = tuple(events)
    for event in items:
        validate_event(event)
    if not items:
        return 0
    target = initialize_database(path)
    columns = tuple(field.name for field in fields(AnalyticsEvent))
    placeholders = ", ".join("?" for _ in columns)
    statement = (
        f"INSERT OR IGNORE INTO analytics_events ({', '.join(columns)}) "
        f"VALUES ({placeholders})"
    )
    values = [tuple(getattr(event, column) for column in columns) for event in items]
    try:
        with _connect(target) as connection:
            before = connection.total_changes
            connection.executemany(statement, values)
            return connection.total_changes - before
    except sqlite3.Error as exc:
        raise AnalyticsError("L'écriture Analytics a échoué.") from exc


def insert_event(event: AnalyticsEvent, path: Path | None = None) -> bool:
    return insert_events((event,), path) == 1


def safe_record_event(event: AnalyticsEvent, path: Path | None = None) -> bool:
    """Écrit sans jamais interrompre la fonctionnalité métier appelante."""

    try:
        return insert_event(event, path)
    except (AnalyticsError, AnalyticsValidationError, OSError, sqlite3.Error):
        return False


def load_events(filters: AnalyticsFilters, path: Path | None = None) -> pd.DataFrame:
    if filters.origin not in ORIGINS:
        raise AnalyticsValidationError("Provenance de filtre invalide.")
    if filters.execution_mode is not None and filters.execution_mode not in EXECUTION_MODES:
        raise AnalyticsValidationError("Mode de filtre invalide.")
    target = initialize_database(path)
    clauses = ["origin = ?"]
    parameters: list[object] = [filters.origin]
    if filters.start_date is not None:
        clauses.append("occurred_at >= ?")
        parameters.append(datetime.combine(filters.start_date, datetime.min.time(), tzinfo=timezone.utc).isoformat())
    if filters.end_date is not None:
        clauses.append("occurred_at < ?")
        parameters.append(
            datetime.combine(filters.end_date + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc).isoformat()
        )
    if filters.execution_mode is not None:
        clauses.append("execution_mode = ?")
        parameters.append(filters.execution_mode)
    statement = f"SELECT {', '.join(EVENT_COLUMNS)} FROM analytics_events WHERE {' AND '.join(clauses)} ORDER BY occurred_at"
    try:
        with _connect(target) as connection:
            frame = pd.read_sql_query(statement, connection, params=parameters)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        raise AnalyticsError("La lecture Analytics a échoué.") from exc
    if not frame.empty:
        frame["occurred_at"] = pd.to_datetime(frame["occurred_at"], utc=True)
    return frame


def _count(frame: pd.DataFrame, mask: pd.Series) -> int:
    return int(mask.sum()) if not frame.empty else 0


def _percentage(numerator: int, denominator: int) -> float | None:
    return numerator / denominator * 100.0 if denominator else None


def compute_metrics(frame: pd.DataFrame) -> DashboardMetrics:
    if frame.empty:
        return DashboardMetrics(
            page_views=0,
            sessions=0,
            interactions=0,
            searches=0,
            resource_views=0,
            agent_runs=0,
            authorized_agent_runs=0,
            authorized_agent_successes=0,
            authorized_agent_success_rate=None,
            security_blocks=0,
            validation_refusals=0,
            no_results=0,
            technical_errors=0,
            tool_calls=0,
            error_rate=None,
            mean_latency_seconds=None,
            median_latency_seconds=None,
            agent_mean_latency_seconds=None,
            agent_median_latency_seconds=None,
            satisfaction_mean=None,
            feedback_count=0,
        )

    event_name = frame["event_name"]
    feature_runs = frame[event_name == "feature_run"]
    agent_runs = feature_runs[feature_runs["feature"] == "agent"]
    authorized = agent_runs[
        agent_runs["outcome"].isin({"success", "functional_no_result", "technical_error"})
    ]
    authorized_successes = int((authorized["outcome"] == "success").sum())
    technical_errors = int((feature_runs["outcome"] == "technical_error").sum())

    latency = feature_runs[
        feature_runs["duration_ms"].notna()
        & feature_runs["outcome"].isin({"success", "functional_no_result", "security_block"})
    ]["duration_ms"].astype(float) / 1000.0
    agent_latency = agent_runs[
        agent_runs["duration_ms"].notna()
        & agent_runs["outcome"].isin({"success", "functional_no_result"})
    ]["duration_ms"].astype(float) / 1000.0
    ratings = frame.loc[event_name == "feedback", "rating"].dropna().astype(float)

    return DashboardMetrics(
        page_views=_count(frame, event_name == "page_view"),
        sessions=int(frame.loc[event_name == "session_start", "session_id"].nunique()),
        interactions=len(feature_runs),
        searches=int((feature_runs["feature"] == "rag_search").sum()),
        resource_views=_count(frame, event_name == "resource_view"),
        agent_runs=len(agent_runs),
        authorized_agent_runs=len(authorized),
        authorized_agent_successes=authorized_successes,
        authorized_agent_success_rate=_percentage(authorized_successes, len(authorized)),
        security_blocks=int((agent_runs["outcome"] == "security_block").sum()),
        validation_refusals=int((agent_runs["outcome"] == "validation_refusal").sum()),
        no_results=int((agent_runs["outcome"] == "functional_no_result").sum()),
        technical_errors=technical_errors,
        tool_calls=_count(frame, event_name == "tool_call"),
        error_rate=_percentage(technical_errors, len(feature_runs)),
        mean_latency_seconds=float(latency.mean()) if not latency.empty else None,
        median_latency_seconds=float(latency.median()) if not latency.empty else None,
        agent_mean_latency_seconds=float(agent_latency.mean()) if not agent_latency.empty else None,
        agent_median_latency_seconds=float(agent_latency.median()) if not agent_latency.empty else None,
        satisfaction_mean=float(ratings.mean()) if not ratings.empty else None,
        feedback_count=len(ratings),
    )


def daily_counts(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["Date", "Pages vues", "Interactions"])
    work = frame.copy()
    work["Date"] = work["occurred_at"].dt.date
    pages = work[work["event_name"] == "page_view"].groupby("Date").size()
    interactions = work[work["event_name"] == "feature_run"].groupby("Date").size()
    dates = sorted(set(pages.index).union(interactions.index))
    return pd.DataFrame(
        {
            "Date": dates,
            "Pages vues": [int(pages.get(day, 0)) for day in dates],
            "Interactions": [int(interactions.get(day, 0)) for day in dates],
        }
    )


def _synthetic_event(
    *,
    batch_id: str,
    sequence: int,
    occurred_at: datetime,
    event_name: str,
    execution_mode: str,
    **kwargs: object,
) -> AnalyticsEvent:
    return AnalyticsEvent(
        event_uid=uuid5(NAMESPACE_URL, f"wta:{batch_id}:{sequence}").hex,
        occurred_at=occurred_at.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
        origin="synthetic",
        event_name=event_name,
        execution_mode=execution_mode,
        synthetic_batch_id=batch_id,
        **kwargs,
    )


def generate_synthetic_events(
    path: Path | None = None,
    *,
    days: int = 14,
    seed: int = 7,
    batch_id: str | None = None,
    anchor_date: date | None = None,
) -> tuple[str, int, int]:
    if days < 1 or days > RETENTION_DAYS:
        raise AnalyticsValidationError("Le nombre de jours synthétiques est invalide.")
    anchor = anchor_date or datetime.now(timezone.utc).date()
    lot = batch_id or f"p9-demo-{anchor.isoformat()}-v1"
    _validate_token(lot, field_name="batch_id")
    generator = random.Random(seed)
    events: list[AnalyticsEvent] = []
    sequence = 0
    pages = tuple(sorted(PAGES))
    features = ("classification", "assistant", "rag_search", "agent")
    feature_weights = (18, 22, 34, 26)
    themes = tuple(sorted(THEMES))
    resources_by_theme = {
        "sommeil": ("RAG-SOM-01", "RAG-SOM-02"),
        "organisation": ("RAG-ORG-01", "RAG-ORG-02"),
        "stress": ("RAG-STR-01", "RAG-STR-02"),
        "activite": ("RAG-ACT-01", "RAG-ACT-02"),
    }

    for offset in range(days):
        day = anchor - timedelta(days=days - 1 - offset)
        daily_sessions = 7 + (offset % 5) + generator.randint(0, 3)
        for session_index in range(daily_sessions):
            hour = 8 + (session_index * 11 + offset * 3) % 13
            minute = generator.randrange(0, 60)
            base_time = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc).replace(
                hour=hour, minute=minute
            )
            mode = "real" if generator.random() < 0.82 else "simulation"
            session_id = uuid5(NAMESPACE_URL, f"wta:{lot}:session:{offset}:{session_index}").hex
            sequence += 1
            events.append(
                _synthetic_event(
                    batch_id=lot,
                    sequence=sequence,
                    occurred_at=base_time,
                    event_name="session_start",
                    execution_mode=mode,
                    session_id=session_id,
                )
            )
            visited = generator.sample(pages, k=generator.randint(2, 4))
            for view_index, page in enumerate(visited):
                sequence += 1
                events.append(
                    _synthetic_event(
                        batch_id=lot,
                        sequence=sequence,
                        occurred_at=base_time + timedelta(minutes=view_index * 2),
                        event_name="page_view",
                        execution_mode=mode,
                        page=page,
                    )
                )

            for run_index in range(generator.randint(1, 3)):
                feature = generator.choices(features, weights=feature_weights, k=1)[0]
                interaction_id = uuid5(
                    NAMESPACE_URL, f"wta:{lot}:interaction:{offset}:{session_index}:{run_index}"
                ).hex
                draw = generator.random()
                if feature == "agent":
                    if draw < 0.76:
                        outcome, status = "success", "ok"
                    elif draw < 0.84:
                        outcome, status = "security_block", generator.choice(tuple(SECURITY_CODES - {"medical_text_refused"}))
                    elif draw < 0.90:
                        outcome, status = "functional_no_result", "no_resources"
                    elif draw < 0.95:
                        outcome, status = "validation_refusal", "clarification"
                    else:
                        outcome, status = "technical_error", "llm_client_error"
                elif feature == "rag_search":
                    if draw < 0.84:
                        outcome, status = "success", "ok"
                    elif draw < 0.94:
                        outcome, status = "functional_no_result", "no_resources"
                    else:
                        outcome, status = "technical_error", "invalid"
                elif feature == "assistant":
                    if draw < 0.86:
                        outcome, status = "success", "ok"
                    elif draw < 0.92:
                        outcome, status = "security_block", "medical"
                    elif draw < 0.97:
                        outcome, status = "validation_refusal", "empty_text"
                    else:
                        outcome, status = "technical_error", "invalid"
                else:
                    if draw < 0.91:
                        outcome, status = "success", "ok"
                    elif draw < 0.98:
                        outcome, status = "validation_refusal", "confirmation_required"
                    else:
                        outcome, status = "technical_error", "prediction_error"

                theme = generator.choice(themes) if feature in {"rag_search", "agent"} and outcome in {"success", "functional_no_result"} else None
                if feature == "classification":
                    duration = generator.uniform(0.15, 0.8)
                elif feature == "assistant":
                    duration = generator.uniform(1.2, 5.8)
                elif feature == "rag_search":
                    duration = generator.uniform(0.4, 8.5) if outcome != "functional_no_result" else generator.uniform(0.1, 0.5)
                else:
                    duration = generator.uniform(2.5, 11.5) if outcome == "success" else generator.uniform(0.05, 3.0)
                run_time = base_time + timedelta(minutes=8 + run_index * 5)
                sequence += 1
                events.append(
                    _synthetic_event(
                        batch_id=lot,
                        sequence=sequence,
                        occurred_at=run_time,
                        event_name="feature_run",
                        execution_mode=mode,
                        interaction_id=interaction_id,
                        feature=feature,
                        outcome=outcome,
                        status_code=status,
                        theme=theme,
                        duration_ms=rounded_duration_ms(duration),
                    )
                )

                selected_resource: str | None = None
                if feature == "agent" and outcome == "success" and theme:
                    selected_resource = generator.choice(resources_by_theme[theme])
                    tool_path = (
                        ("get_educational_resource",)
                        if generator.random() < 0.38
                        else ("search_educational_resources", "get_educational_resource")
                    )
                    for tool_index, tool_name in enumerate(tool_path):
                        sequence += 1
                        events.append(
                            _synthetic_event(
                                batch_id=lot,
                                sequence=sequence,
                                occurred_at=run_time + timedelta(seconds=tool_index + 1),
                                event_name="tool_call",
                                execution_mode=mode,
                                interaction_id=interaction_id,
                                tool_name=tool_name,
                                outcome="success",
                                status_code="success",
                                duration_bucket=generator.choice(("<0.1s", "<1s")),
                            )
                        )
                elif feature == "rag_search" and outcome == "success" and theme:
                    selected_resource = generator.choice(resources_by_theme[theme])

                if selected_resource and generator.random() < 0.58:
                    sequence += 1
                    events.append(
                        _synthetic_event(
                            batch_id=lot,
                            sequence=sequence,
                            occurred_at=run_time + timedelta(minutes=1),
                            event_name="resource_view",
                            execution_mode=mode,
                            interaction_id=interaction_id,
                            resource_id=selected_resource,
                            theme=theme,
                        )
                    )

                if feature in {"assistant", "rag_search", "agent"} and outcome == "success" and generator.random() < 0.62:
                    rating = generator.choices((1, 2, 3, 4, 5), weights=(2, 5, 15, 38, 40), k=1)[0]
                    sequence += 1
                    events.append(
                        _synthetic_event(
                            batch_id=lot,
                            sequence=sequence,
                            occurred_at=run_time + timedelta(minutes=2),
                            event_name="feedback",
                            execution_mode=mode,
                            interaction_id=interaction_id,
                            feature=feature,
                            rating=rating,
                        )
                    )

    inserted = insert_events(events, path)
    return lot, inserted, len(events)
