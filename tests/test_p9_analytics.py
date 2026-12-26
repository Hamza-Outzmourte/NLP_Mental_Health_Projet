"""Tests unitaires de la collecte SQLite et des KPI P9."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from src.p9_analytics import (
    AnalyticsEvent,
    AnalyticsFilters,
    AnalyticsValidationError,
    compute_metrics,
    generate_synthetic_events,
    initialize_database,
    insert_event,
    load_events,
    rounded_duration_ms,
    safe_record_event,
    utc_now,
    validate_event,
    apply_retention,
)


class TestP9Analytics(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.database = Path(self.temporary.name) / "analytics.sqlite3"
        self.now = datetime.now(timezone.utc).replace(microsecond=0)

    def event(self, uid: str, event_name: str, **kwargs) -> AnalyticsEvent:
        return AnalyticsEvent(
            event_uid=uid,
            occurred_at=kwargs.pop("occurred_at", self.now.isoformat()),
            origin=kwargs.pop("origin", "observed"),
            event_name=event_name,
            execution_mode=kwargs.pop("execution_mode", "real"),
            **kwargs,
        )

    def test_schema_minimise_et_exclut_les_champs_interdits(self):
        initialize_database(self.database)
        with sqlite3.connect(self.database) as connection:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(analytics_events)")
            }
        forbidden = {
            "text",
            "query",
            "prompt",
            "response",
            "ip",
            "user_agent",
            "embedding",
            "predicted_class",
        }
        self.assertTrue(forbidden.isdisjoint(columns))
        self.assertIn("session_id", columns)
        self.assertIn("synthetic_batch_id", columns)

    def test_listes_blanches_et_session_minimisee(self):
        with self.assertRaises(AnalyticsValidationError):
            validate_event(self.event("bad-page", "page_view", page="Page inconnue"))
        with self.assertRaises(AnalyticsValidationError):
            validate_event(
                self.event(
                    "bad-resource",
                    "resource_view",
                    resource_id="RAG-INCONNUE",
                    theme="sommeil",
                )
            )
        with self.assertRaises(AnalyticsValidationError):
            validate_event(
                self.event(
                    "linked-session",
                    "feature_run",
                    session_id="session-persistante",
                    feature="assistant",
                    outcome="success",
                )
            )
        with self.assertRaises(AnalyticsValidationError):
            validate_event(
                self.event(
                    "tool-duration",
                    "tool_call",
                    interaction_id="interaction",
                    tool_name="get_educational_resource",
                    outcome="success",
                    duration_ms=100,
                )
            )

    def test_deduplication_par_identifiant_evenement(self):
        event = self.event("page-unique", "page_view", page="Vue d'ensemble")
        self.assertTrue(insert_event(event, self.database))
        self.assertFalse(insert_event(event, self.database))
        frame = load_events(AnalyticsFilters(origin="observed"), self.database)
        self.assertEqual(len(frame), 1)

    def test_retention_supprime_reellement_les_evenements_de_plus_de_30_jours(self):
        old = self.event(
            "old-page",
            "page_view",
            page="Vue d'ensemble",
            occurred_at=(self.now - timedelta(days=31)).isoformat(),
        )
        recent = self.event("recent-page", "page_view", page="Web Analytics")
        initialize_database(self.database)
        with sqlite3.connect(self.database) as connection:
            connection.executemany(
                """INSERT INTO analytics_events
                   (event_uid, occurred_at, origin, event_name, page, execution_mode)
                   VALUES (?, ?, 'observed', 'page_view', ?, 'real')""",
                [
                    (old.event_uid, old.occurred_at, old.page),
                    (recent.event_uid, recent.occurred_at, recent.page),
                ],
            )
        deleted = apply_retention(self.database, now=self.now)
        frame = load_events(AnalyticsFilters(origin="observed"), self.database)
        self.assertEqual(deleted, 1)
        self.assertEqual(list(frame["event_uid"]), ["recent-page"])

    def test_kpi_et_denominataire_des_taches_autorisees(self):
        events = [
            self.event("session", "session_start", session_id="temporary-session"),
            self.event("page-1", "page_view", page="Agent LLM"),
            self.event("page-2", "page_view", page="Web Analytics"),
            self.event(
                "agent-ok",
                "feature_run",
                interaction_id="agent-ok-i",
                feature="agent",
                outcome="success",
                status_code="ok",
                theme="sommeil",
                duration_ms=2000,
            ),
            self.event(
                "agent-block",
                "feature_run",
                interaction_id="agent-block-i",
                feature="agent",
                outcome="security_block",
                status_code="medical",
                duration_ms=100,
            ),
            self.event(
                "agent-none",
                "feature_run",
                interaction_id="agent-none-i",
                feature="agent",
                outcome="functional_no_result",
                status_code="no_resources",
                theme="stress",
                duration_ms=1000,
            ),
            self.event(
                "agent-error",
                "feature_run",
                interaction_id="agent-error-i",
                feature="agent",
                outcome="technical_error",
                status_code="llm_client_error",
                duration_ms=3000,
            ),
            self.event(
                "agent-refusal",
                "feature_run",
                interaction_id="agent-refusal-i",
                feature="agent",
                outcome="validation_refusal",
                status_code="clarification",
                duration_ms=100,
            ),
            self.event(
                "rag-ok",
                "feature_run",
                interaction_id="rag-ok-i",
                feature="rag_search",
                outcome="success",
                status_code="ok",
                theme="sommeil",
                duration_ms=4000,
            ),
            self.event(
                "tool-search",
                "tool_call",
                interaction_id="agent-ok-i",
                tool_name="search_educational_resources",
                outcome="success",
                status_code="success",
                duration_bucket="<1s",
            ),
            self.event(
                "tool-get",
                "tool_call",
                interaction_id="agent-ok-i",
                tool_name="get_educational_resource",
                outcome="success",
                status_code="success",
                duration_bucket="<0.1s",
            ),
            self.event(
                "resource",
                "resource_view",
                interaction_id="agent-ok-i",
                resource_id="RAG-SOM-01",
                theme="sommeil",
            ),
            self.event(
                "feedback",
                "feedback",
                interaction_id="agent-ok-i",
                feature="agent",
                rating=4,
            ),
        ]
        for event in events:
            insert_event(event, self.database)
        metrics = compute_metrics(load_events(AnalyticsFilters(origin="observed"), self.database))
        self.assertEqual(metrics.page_views, 2)
        self.assertEqual(metrics.sessions, 1)
        self.assertEqual(metrics.interactions, 6)
        self.assertEqual(metrics.searches, 1)
        self.assertEqual(metrics.resource_views, 1)
        self.assertEqual(metrics.agent_runs, 5)
        self.assertEqual(metrics.authorized_agent_runs, 3)
        self.assertEqual(metrics.authorized_agent_successes, 1)
        self.assertAlmostEqual(metrics.authorized_agent_success_rate or 0, 100 / 3)
        self.assertEqual(metrics.security_blocks, 1)
        self.assertEqual(metrics.validation_refusals, 1)
        self.assertEqual(metrics.no_results, 1)
        self.assertEqual(metrics.technical_errors, 1)
        self.assertEqual(metrics.tool_calls, 2)
        self.assertAlmostEqual(metrics.error_rate or 0, 100 / 6)
        self.assertAlmostEqual(metrics.mean_latency_seconds or 0, 1.775)
        self.assertAlmostEqual(metrics.agent_median_latency_seconds or 0, 1.5)
        self.assertEqual(metrics.satisfaction_mean, 4.0)

    def test_satisfaction_absente_reste_non_definie(self):
        empty = pd.DataFrame()
        metrics = compute_metrics(empty)
        self.assertIsNone(metrics.satisfaction_mean)
        self.assertIsNone(metrics.authorized_agent_success_rate)
        self.assertIsNone(metrics.error_rate)

    def test_filtres_separent_provenance_et_mode(self):
        insert_event(
            self.event("observed-real", "page_view", page="Vue d'ensemble"),
            self.database,
        )
        insert_event(
            self.event(
                "synthetic-simulation",
                "page_view",
                page="Vue d'ensemble",
                origin="synthetic",
                execution_mode="simulation",
                synthetic_batch_id="test-batch",
            ),
            self.database,
        )
        observed = load_events(AnalyticsFilters(origin="observed"), self.database)
        synthetic = load_events(
            AnalyticsFilters(origin="synthetic", execution_mode="simulation"),
            self.database,
        )
        self.assertEqual(list(observed["event_uid"]), ["observed-real"])
        self.assertEqual(list(synthetic["event_uid"]), ["synthetic-simulation"])

    def test_generateur_14_jours_est_riche_deterministe_et_idempotent(self):
        batch, inserted, generated = generate_synthetic_events(
            self.database,
            days=14,
            seed=7,
            batch_id="p9-test-batch",
            anchor_date=self.now.date(),
        )
        second_batch, second_inserted, second_generated = generate_synthetic_events(
            self.database,
            days=14,
            seed=7,
            batch_id="p9-test-batch",
            anchor_date=self.now.date(),
        )
        frame = load_events(AnalyticsFilters(origin="synthetic"), self.database)
        self.assertEqual(batch, second_batch)
        self.assertGreater(inserted, 500)
        self.assertEqual(inserted, generated)
        self.assertEqual(second_inserted, 0)
        self.assertEqual(second_generated, generated)
        self.assertEqual(frame["occurred_at"].dt.date.nunique(), 14)
        self.assertEqual(set(frame["theme"].dropna()), {"sommeil", "organisation", "stress", "activite"})
        self.assertEqual(
            set(frame["tool_name"].dropna()),
            {"search_educational_resources", "get_educational_resource"},
        )
        self.assertGreaterEqual(frame["rating"].dropna().nunique(), 3)
        self.assertEqual(set(frame["origin"]), {"synthetic"})

    def test_echec_sqlite_reste_non_bloquant(self):
        event = self.event("safe", "page_view", page="Vue d'ensemble")
        self.assertFalse(safe_record_event(event, Path(self.temporary.name)))

    def test_arrondi_de_duree_a_100_ms(self):
        self.assertEqual(rounded_duration_ms(1.26), 1300)
        self.assertEqual(rounded_duration_ms(0.01), 0)
        self.assertIsNone(rounded_duration_ms(None))


if __name__ == "__main__":
    unittest.main()
