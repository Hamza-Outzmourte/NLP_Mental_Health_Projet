"""Tests Streamlit de l'instrumentation et du dashboard P9."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

from streamlit.testing.v1 import AppTest

from src.p9_analytics import AnalyticsFilters, generate_synthetic_events, load_events


ROOT = Path(__file__).resolve().parents[1]


def button_by_label(app, label):
    return next(button for button in app.button if button.label == label)


def radio_by_label(app, label):
    return next(radio for radio in app.radio if radio.label == label)


def selectbox_by_label(app, label):
    return next(selectbox for selectbox in app.selectbox if selectbox.label == label)


class TestP9StreamlitApp(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.database = Path(self.temporary.name) / "analytics.sqlite3"
        self.environment = mock.patch.dict(
            os.environ,
            {
                "WTA_ANALYTICS_DB": str(self.database),
                "WTA_DEVELOPMENT_MODE": "simulation",
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def events(self):
        return load_events(AnalyticsFilters(origin="observed"), self.database)

    def test_dashboard_remplace_le_placeholder_et_gere_absence_de_donnees_metier(self):
        radio_by_label(self.app, "Navigation").set_value("Web Analytics").run()
        self.assertEqual(len(self.app.exception), 0)
        markdown = [item.value for item in self.app.markdown]
        self.assertTrue(any("P9 · Collecte, indicateurs et visualisation" in value for value in markdown))
        self.assertFalse(any("collecte désactivée" in item.value for item in self.app.info))
        self.assertTrue(any("aucune interaction fonctionnelle" in item.value for item in self.app.info))
        self.assertGreaterEqual(len(self.app.metric), 10)

    def test_dashboard_synthetique_est_calcule_et_filtrable_par_mode(self):
        generate_synthetic_events(
            self.database,
            days=14,
            seed=7,
            batch_id="p9-dashboard-test",
        )
        radio_by_label(self.app, "Navigation").set_value("Web Analytics").run()
        selectbox_by_label(self.app, "Provenance").set_value("Données synthétiques").run()
        self.assertEqual(len(self.app.exception), 0)
        metric_values = {item.label: item.value for item in self.app.metric}
        self.assertEqual(metric_values["Interactions"], "284")
        self.assertEqual(metric_values["Recherches RAG"], "114")
        self.assertEqual(metric_values["Lancements"], "65")
        self.assertEqual(metric_values["Appels d'outils"], "82")
        selectbox_by_label(self.app, "Mode d'exécution").set_value("Ollama réel").run()
        filtered = {item.label: item.value for item in self.app.metric}
        self.assertGreater(int(filtered["Interactions"]), 0)
        self.assertLess(int(filtered["Interactions"]), 284)

    def test_rerun_ne_double_pas_la_page_courante(self):
        initial = self.events()
        self.assertEqual(int((initial["event_name"] == "session_start").sum()), 1)
        self.assertEqual(int((initial["event_name"] == "page_view").sum()), 1)
        self.app.run()
        after_rerun = self.events()
        self.assertEqual(int((after_rerun["event_name"] == "session_start").sum()), 1)
        self.assertEqual(int((after_rerun["event_name"] == "page_view").sum()), 1)
        radio_by_label(self.app, "Navigation").set_value("RAG documentaire").run()
        after_navigation = self.events()
        self.assertEqual(int((after_navigation["event_name"] == "page_view").sum()), 2)

    def test_recherche_consultation_et_evaluation_sont_collectees(self):
        radio_by_label(self.app, "Navigation").set_value("RAG documentaire").run()
        self.app.text_area[0].set_value(
            "Donne deux habitudes éducatives pour préparer le coucher avec une routine de sommeil."
        )
        button_by_label(self.app, "Rechercher").click().run()
        self.assertEqual(len(self.app.exception), 0)
        consultation = next(
            button for button in self.app.button if button.label == "Consulter la ressource"
        )
        consultation.click().run()
        radio_by_label(self.app, "Évaluez cette interaction").set_value(5)
        button_by_label(self.app, "Enregistrer l'évaluation").click().run()
        frame = self.events()
        rag_runs = frame[(frame["event_name"] == "feature_run") & (frame["feature"] == "rag_search")]
        self.assertEqual(len(rag_runs), 1)
        self.assertEqual(rag_runs.iloc[0]["outcome"], "success")
        self.assertEqual(rag_runs.iloc[0]["theme"], "sommeil")
        self.assertEqual(int((frame["event_name"] == "resource_view").sum()), 1)
        feedback = frame[frame["event_name"] == "feedback"]
        self.assertEqual(len(feedback), 1)
        self.assertEqual(int(feedback.iloc[0]["rating"]), 5)
        with sqlite3.connect(self.database) as connection:
            persisted = " ".join(
                " ".join(str(value) for value in row if value is not None)
                for row in connection.execute("SELECT * FROM analytics_events")
            )
        self.assertNotIn("Donne deux habitudes éducatives", persisted)
        self.assertNotIn("routine de sommeil", persisted)

    def test_agent_collecte_deux_outils_sans_duree_precise(self):
        radio_by_label(self.app, "Navigation").set_value("Agent LLM").run()
        self.app.text_area[0].set_value(
            "Donne deux habitudes éducatives pour préparer le coucher avec une routine calme."
        )
        button_by_label(self.app, "Exécuter la tâche").click().run()
        self.assertEqual(len(self.app.exception), 0)
        frame = self.events()
        agent_runs = frame[(frame["event_name"] == "feature_run") & (frame["feature"] == "agent")]
        tools = frame[frame["event_name"] == "tool_call"]
        self.assertEqual(len(agent_runs), 1)
        self.assertEqual(agent_runs.iloc[0]["outcome"], "success")
        self.assertEqual(len(tools), 2)
        self.assertEqual(
            set(tools["tool_name"]),
            {"search_educational_resources", "get_educational_resource"},
        )
        self.assertTrue(tools["duration_ms"].isna().all())
        self.assertTrue(tools["duration_bucket"].notna().all())

    def test_panne_sqlite_ne_bloque_pas_assistant(self):
        with mock.patch.dict(
            os.environ,
            {
                "WTA_ANALYTICS_DB": self.temporary.name,
                "WTA_DEVELOPMENT_MODE": "simulation",
            },
        ):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            radio_by_label(app, "Navigation").set_value("Assistant IA").run()
            app.text_input[0].set_value("Je veux organiser mes révisions.")
            button_by_label(app, "Envoyer").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertGreaterEqual(len(app.chat_message), 2)


if __name__ == "__main__":
    unittest.main()
