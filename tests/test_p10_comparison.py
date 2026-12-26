"""Tests du protocole P10 sans appel réseau ni génération Ollama réelle."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import p10_classical_llm_comparison as p10
from ollama_client import LLMUnavailableError, MockLLM


class AlwaysUnavailable:
    def __init__(self) -> None:
        self.call_count = 0

    def chat(self, messages, *, response_schema=None):
        del messages, response_schema
        self.call_count += 1
        raise LLMUnavailableError("indisponible")


class TestP10Protocol(unittest.TestCase):
    def test_parseur_accepte_uniquement_entier_zero_ou_un(self):
        self.assertEqual(p10.parse_llm_label('{"label":0}'), 0)
        self.assertEqual(p10.parse_llm_label('{"label":1}'), 1)
        invalid = (
            '{"label":"1"}',
            '{"label":true}',
            '{"label":2}',
            '{"label":1,"extra":0}',
            '{"label":0,"label":1}',
            'label 1',
            '{"label":1} explication',
            '',
        )
        for content in invalid:
            with self.subTest(content=content):
                with self.assertRaises(p10.P10OutputError):
                    p10.parse_llm_label(content)

    def test_echantillonnage_ne_recoit_que_identifiants_et_labels(self):
        reference = pd.DataFrame(
            {"id_origine": np.arange(1000), "y_vrai": np.repeat([0, 1], 500)}
        )
        first = p10.deterministic_sample(reference)
        second = p10.deterministic_sample(reference)
        self.assertTrue(first.equals(second))
        self.assertEqual(len(first), 100)
        self.assertEqual(first["id_origine"].nunique(), 100)
        self.assertEqual(first["y_vrai"].value_counts().to_dict(), {0: 50, 1: 50})
        with self.assertRaises(p10.P10IntegrityError):
            p10.deterministic_sample(reference.assign(prediction=0))

    def test_split_reel_et_tirage_fige_sont_reproductibles(self):
        reference = p10.load_test_reference()
        sample = p10.deterministic_sample(reference)
        self.assertEqual(len(reference), 5594)
        self.assertEqual(p10.sample_fingerprint(sample), p10.EXPECTED_SAMPLE_FINGERPRINT)
        self.assertEqual(sample["y_vrai"].value_counts().sort_index().to_dict(), {0: 51, 1: 49})

    def test_preparation_reproduit_les_predictions_classiques_sans_fit(self):
        prepared = p10.prepare_experiment()
        historical = p10._historical_predictions(prepared.sample)
        self.assertTrue(np.array_equal(prepared.classic_predictions, historical))
        self.assertEqual(len(prepared.texts), 100)
        self.assertEqual(prepared.context_rejections, 0)
        self.assertLessEqual(prepared.max_text_chars, p10.MAX_CONTEXT_TEXT_CHARS)
        source = (SRC / "p10_classical_llm_comparison.py").read_text(encoding="utf-8")
        self.assertNotIn(".fit(", source)

    def _prepared_fictitious(self) -> p10.PreparedExperiment:
        sample = pd.DataFrame(
            {
                "evaluation_order": np.arange(100),
                "id_origine": np.arange(100),
                "y_vrai": np.tile([0, 1], 50),
            }
        )
        texts = tuple(f"Fictional local evaluation text number {index}." for index in range(100))
        return p10.PreparedExperiment(
            sample=sample,
            texts=texts,
            classic_predictions=np.tile([0, 1], 50),
            classic_durations=np.full(100, 0.001),
            classifier_load_seconds=0.01,
            sample_fingerprint="fictitious",
            max_text_chars=max(map(len, texts)),
            context_rejections=0,
        )

    def test_cent_tentatives_sans_retry_et_sortie_invalide_conservee(self):
        prepared = self._prepared_fictitious()
        responses = ['{"label":0}'] * 99 + ['{"label":"1"}']
        client = MockLLM(responses)
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            checkpoint = private / "results.csv"
            with mock.patch.multiple(
                p10,
                PRIVATE_DIR=private,
                INDIVIDUAL_RESULTS_PATH=checkpoint,
            ):
                frame = p10.run_llm_evaluation(prepared, client=client)
            self.assertEqual(client.call_count, 100)
            self.assertEqual(int((frame["llm_status"] == "valid").sum()), 99)
            self.assertEqual(int((frame["llm_status"] == "invalid_output").sum()), 1)
            persisted = checkpoint.read_text(encoding="utf-8")
            self.assertNotIn("Fictional local evaluation text", persisted)

    def test_panne_durable_arrete_apres_trois_identifiants_sans_retry(self):
        prepared = self._prepared_fictitious()
        client = AlwaysUnavailable()
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            checkpoint = private / "results.csv"
            with mock.patch.multiple(
                p10,
                PRIVATE_DIR=private,
                INDIVIDUAL_RESULTS_PATH=checkpoint,
            ):
                with self.assertRaises(p10.P10IncompleteError):
                    p10.run_llm_evaluation(prepared, client=client)
            frame = pd.read_csv(checkpoint)
            self.assertEqual(client.call_count, 3)
            self.assertEqual(int((frame["llm_status"] == "technical_error").sum()), 3)
            self.assertEqual(int(frame["llm_status"].isna().sum()), 97)

    def test_metriques_principales_gardent_invalides_dans_denominator(self):
        row = p10._metric_row(
            scope="test",
            system="qwen",
            y_true=np.asarray([0, 1, 0, 1]),
            y_pred=np.asarray([0, 1, -1, -1]),
            n_attempted=4,
            n_valid=2,
            invalid_count=2,
            technical_error_count=0,
            durations=np.asarray([1.0, 1.0, 1.0, 1.0]),
        )
        self.assertEqual(row["n_reference"], 4)
        self.assertEqual(row["accuracy"], 0.5)
        self.assertEqual(row["recall_macro"], 0.5)
        confusion = p10._confusion_rows("qwen", np.asarray([0, 1, 0, 1]), np.asarray([0, 1, -1, -1]))
        self.assertEqual(sum(item["predicted_invalid"] for item in confusion), 2)
        self.assertEqual(
            sum(item[key] for item in confusion for key in ("predicted_0", "predicted_1", "predicted_invalid")),
            4,
        )

    def test_prompt_declare_definition_operationnelle_et_limite_non_clinique(self):
        prompt = p10.PROMPT_PATH.read_text(encoding="utf-8")
        self.assertIn("operational definition adopted by the project", prompt)
        self.assertIn("not an official verified definition", prompt)
        self.assertIn("do not diagnose", prompt)
        self.assertNotIn("example text", prompt.casefold())


if __name__ == "__main__":
    unittest.main()
