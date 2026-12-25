"""Tests Streamlit et confidentialité de la section P10 agrégée."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def radio_by_label(app, label):
    return next(radio for radio in app.radio if radio.label == label)


class TestP10StreamlitApp(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        environment = mock.patch.dict(
            os.environ,
            {
                "WTA_ANALYTICS_DB": str(Path(self.temporary.name) / "analytics.sqlite3"),
                "WTA_DEVELOPMENT_MODE": "simulation",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def test_onglet_p10_charge_uniquement_les_agregats(self):
        radio_by_label(self.app, "Navigation").set_value("Text Mining").run()
        self.assertEqual(len(self.app.exception), 0)
        markdown = [item.value for item in self.app.markdown]
        self.assertTrue(any("Comparaison Text Mining et LLM" in value for value in markdown))
        metric_labels = {item.label for item in self.app.metric}
        metric_values = {item.label: item.value for item in self.app.metric}
        self.assertIn("Accuracy classique", metric_labels)
        self.assertIn("Accuracy Qwen", metric_labels)
        self.assertIn("Sorties Qwen valides", metric_labels)
        self.assertEqual(metric_values["Stratification (Positifs / Négatifs)"], "51 / 49")
        self.assertEqual(metric_values["McNemar exact"], "4,88 × 10⁻⁴")
        self.assertFalse(any("Lancer" in button.label and "Qwen" in button.label for button in self.app.button))

    def test_rapports_suivis_ne_contiennent_ni_texte_ni_identifiant(self):
        paths = (
            ROOT / "outputs" / "reports" / "p10_comparison_summary.csv",
            ROOT / "outputs" / "reports" / "p10_class_metrics.csv",
            ROOT / "outputs" / "reports" / "p10_status_summary.csv",
            ROOT / "outputs" / "reports" / "p10_confusion_matrices.csv",
            ROOT / "outputs" / "reports" / "p10_paired_comparison.csv",
        )
        for path in paths:
            with self.subTest(path=path.name):
                frame = pd.read_csv(path)
                lowered = {column.casefold() for column in frame.columns}
                self.assertFalse(any("text" in column for column in lowered))
                self.assertNotIn("id_origine", lowered)
                self.assertFalse(any("prompt" in column for column in lowered))

    def test_resultats_historiques_et_communs_restent_separes(self):
        summary = pd.read_csv(ROOT / "outputs" / "reports" / "p10_comparison_summary.csv")
        historical = summary[summary["scope"] == "historical_test_5594"]
        common = summary[summary["scope"] == "common_sample_100"]
        self.assertEqual(len(historical), 1)
        self.assertEqual(int(historical.iloc[0]["n_reference"]), 5594)
        self.assertEqual(len(common), 2)
        self.assertEqual(set(common["n_reference"].astype(int)), {100})


if __name__ == "__main__":
    unittest.main()
