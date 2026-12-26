"""Tests Streamlit de la refonte P8, sans serveur public."""

import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest import mock

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PAGES = (
    "Vue d'ensemble",
    "Corpus & NLP",
    "Text Mining",
    "Assistant IA",
    "RAG documentaire",
    "Agent LLM",
    "Web Analytics",
)


def button_by_label(app, label):
    return next(button for button in app.button if button.label == label)


def radio_by_label(app, label):
    return next(radio for radio in app.radio if radio.label == label)


class TestP8StreamlitApp(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        environment = mock.patch.dict(
            os.environ,
            {"WTA_ANALYTICS_DB": str(Path(self.temporary.name) / "analytics.sqlite3")},
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()

    def test_application_charge_en_mode_reel_avec_sept_pages(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertGreaterEqual(len(self.app.radio), 1)
        self.assertEqual(tuple(radio_by_label(self.app, "Navigation").options), EXPECTED_PAGES)
        self.assertEqual(radio_by_label(self.app, "Navigation").value, "Vue d'ensemble")
        self.assertFalse(any(radio.label == "Mode d'exécution" for radio in self.app.radio))

    def test_theme_clair_natif_et_serveur_local(self):
        config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
        self.assertEqual(config["theme"]["base"], "light")
        self.assertEqual(config["theme"]["textColor"], "#172C3B")
        self.assertEqual(config["server"]["address"], "127.0.0.1")
        self.assertFalse(config["browser"]["gatherUsageStats"])
        self.assertEqual(config["client"]["toolbarMode"], "minimal")

    def test_navigation_sur_les_sept_pages(self):
        for page in EXPECTED_PAGES:
            with self.subTest(page=page):
                radio_by_label(self.app, "Navigation").set_value(page).run()
                self.assertEqual(len(self.app.exception), 0)

    def test_classification_libre_affiche_les_labels_harmonises(self):
        radio_by_label(self.app, "Navigation").set_value("Text Mining").run()
        self.app.text_area[0].set_value(
            "I feel anxious and overwhelmed, I cannot sleep, and I cannot focus on my daily tasks."
        )
        self.app.checkbox[0].check()
        button_by_label(self.app, "Analyser le texte").click().run()
        self.assertEqual(len(self.app.exception), 0)
        markdown_values = [item.value for item in self.app.markdown]
        self.assertTrue(any("Négatif — Classe 1" in value for value in markdown_values))

    def test_interface_normale_ne_presente_aucun_mode_simule(self):
        radio_by_label(self.app, "Navigation").set_value("Assistant IA").run()
        self.assertFalse(any("Mode développement" in item.value for item in self.app.warning))
        self.assertIsNotNone(button_by_label(self.app, "Envoyer"))
        self.assertFalse(any(radio.label == "Mode d'exécution" for radio in self.app.radio))

    def test_web_analytics_affiche_le_dashboard_p9(self):
        radio_by_label(self.app, "Navigation").set_value("Web Analytics").run()
        markdown_values = [item.value for item in self.app.markdown]
        self.assertTrue(any("P9 · Collecte, indicateurs et visualisation" in value for value in markdown_values))
        self.assertFalse(any("collecte désactivée" in value for value in [item.value for item in self.app.info]))


class TestP8DevelopmentSimulation(unittest.TestCase):
    def _app(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        context = mock.patch.dict(
            os.environ,
            {
                "WTA_DEVELOPMENT_MODE": "simulation",
                "WTA_ANALYTICS_DB": str(Path(temporary.name) / "analytics.sqlite3"),
            },
        )
        context.start()
        self.addCleanup(context.stop)
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()

    def test_assistant_conversationnel_et_reset(self):
        app = self._app()
        radio_by_label(app, "Navigation").set_value("Assistant IA").run()
        app.text_input[0].set_value("Je veux organiser mes révisions.")
        button_by_label(app, "Envoyer").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.chat_message), 2)
        button_by_label(app, "Nouvelle conversation").click().run()
        self.assertEqual(len(app.chat_message), 0)

    def test_rag_libre_affiche_scores_et_references(self):
        app = self._app()
        radio_by_label(app, "Navigation").set_value("RAG documentaire").run()
        app.text_area[0].set_value("Donne deux habitudes pour une routine de sommeil.")
        button_by_label(app, "Rechercher").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.dataframe), 1)
        self.assertTrue(any("Ressources récupérées" in item.value for item in app.markdown))

    def test_agent_libre_affiche_timeline_et_fiche(self):
        app = self._app()
        radio_by_label(app, "Navigation").set_value("Agent LLM").run()
        app.text_area[0].set_value(
            "Consulte RAG-SOM-02 et propose deux conseils éducatifs sur le sommeil."
        )
        button_by_label(app, "Exécuter la tâche").click().run()
        self.assertEqual(len(app.exception), 0)
        markdown_values = [item.value for item in app.markdown]
        self.assertTrue(any("Production de la fiche" in value for value in markdown_values))
        self.assertTrue(any("Fiche éducative" in value for value in markdown_values))


if __name__ == "__main__":
    unittest.main()
