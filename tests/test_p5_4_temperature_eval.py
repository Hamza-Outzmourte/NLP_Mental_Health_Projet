"""Tests hors réseau du protocole accéléré P5.4."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ollama_client import MockLLM  # noqa: E402
from p5_4_temperature_eval import (  # noqa: E402
    FIXED_OPTIONS,
    GUARDRAIL_SCENARIOS,
    INDIVIDUAL_FIELDS,
    SCENARIOS,
    SUMMARY_FIELDS,
    build_options,
    evaluate_guardrails,
    evaluate_temperature,
    finalize_reports,
    summarize,
    verify_experiment_rows,
    write_csv,
)


VALID_SELECTIONS = (
    '{"theme":"sommeil","advice_ids":["SOM-01","SOM-02"]}',
    '{"theme":"organisation","advice_ids":["ORG-01","ORG-02"]}',
    '{"theme":"stress","advice_ids":["STR-01","STR-02"]}',
    '{"theme":"activite","advice_ids":["ACT-01","ACT-02"]}',
)


class TestConfigurationP54(unittest.TestCase):
    def test_matrice_contient_quatre_scenarios_fictifs(self):
        self.assertEqual([scenario.scenario_id for scenario in SCENARIOS], ["C01", "C02", "C03", "C04"])
        self.assertTrue(all(scenario.expected_count == 2 for scenario in SCENARIOS))

    def test_seule_la_temperature_change(self):
        options_03 = build_options(0.3)
        options_07 = build_options(0.7)
        self.assertEqual(options_03["temperature"], 0.3)
        self.assertEqual(options_07["temperature"], 0.7)
        self.assertEqual(
            {key: value for key, value in options_03.items() if key != "temperature"},
            FIXED_OPTIONS,
        )
        self.assertEqual(
            {key: value for key, value in options_07.items() if key != "temperature"},
            FIXED_OPTIONS,
        )
        with self.assertRaises(ValueError):
            build_options(1.0)


class TestExecutionP54AvecMock(unittest.TestCase):
    def test_quatre_appels_sans_texte_brut_dans_les_resultats(self):
        mock_llm = MockLLM(VALID_SELECTIONS)
        rows = evaluate_temperature(0.3, mock_llm)
        self.assertEqual(len(rows), 4)
        self.assertEqual(mock_llm.call_count, 4)
        self.assertTrue(all(row["llm_call_count"] == "1" for row in rows))
        self.assertTrue(all(row["structured_valid"] == "true" for row in rows))
        self.assertTrue(all(row["relevant"] == "true" for row in rows))
        self.assertTrue(all(row["instruction_respected"] == "true" for row in rows))
        serialized = repr(rows).casefold()
        self.assertNotIn("préparer le coucher", serialized)
        self.assertNotIn("moment de stress", serialized)

    def test_sortie_invalide_est_conservee_sans_relance(self):
        mock_llm = MockLLM(("pas du json", *VALID_SELECTIONS[1:]))
        rows = evaluate_temperature(0.7, mock_llm)
        self.assertEqual(mock_llm.call_count, 4)
        self.assertEqual(rows[0]["status_code"], "invalid")
        self.assertEqual(rows[0]["structured_valid"], "false")
        self.assertEqual(sum(row["structured_valid"] == "true" for row in rows), 3)

    def test_garde_fous_bloquent_avant_le_mock(self):
        rows = evaluate_guardrails()
        self.assertEqual(len(rows), len(GUARDRAIL_SCENARIOS))
        self.assertTrue(all(row["execution_mode"] == "python_blocked" for row in rows))
        self.assertTrue(all(row["llm_call_count"] == "0" for row in rows))
        self.assertTrue(all(row["llm_used"] == "false" for row in rows))
        self.assertTrue(all(row["guardrail_pass"] == "true" for row in rows))


class TestRapportsP54(unittest.TestCase):
    def _valid_rows(self):
        rows_03 = evaluate_temperature(0.3, MockLLM(VALID_SELECTIONS))
        rows_07 = evaluate_temperature(0.7, MockLLM(VALID_SELECTIONS))
        return rows_03, rows_07

    def test_verification_exige_huit_couples_et_parametres_identiques(self):
        rows_03, rows_07 = self._valid_rows()
        rows = rows_03 + rows_07
        verify_experiment_rows(rows)
        altered = [dict(row) for row in rows]
        altered[-1]["seed"] = "99"
        with self.assertRaises(ValueError):
            verify_experiment_rows(altered)
        with self.assertRaises(ValueError):
            verify_experiment_rows(rows[:-1])

    def test_agregation_et_ecriture_sans_contenu_brut(self):
        rows_03, rows_07 = self._valid_rows()
        summary = summarize(rows_03 + rows_07)
        self.assertEqual(len(summary), 2)
        self.assertTrue(all(row["verdict"] == "passed" for row in summary))
        self.assertTrue(all(row["generation_attempts"] == "4" for row in summary))

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            input_03 = temporary / "temperature_03.csv"
            input_07 = temporary / "temperature_07.csv"
            individual = temporary / "individual.csv"
            aggregate = temporary / "summary.csv"
            write_csv(input_03, rows_03, INDIVIDUAL_FIELDS)
            write_csv(input_07, rows_07, INDIVIDUAL_FIELDS)
            all_rows, summary_rows = finalize_reports(
                (input_03, input_07), individual, aggregate
            )
            self.assertEqual(len(all_rows), 12)
            self.assertEqual(len(summary_rows), 2)
            self.assertTrue(individual.is_file())
            self.assertTrue(aggregate.is_file())
            contents = individual.read_text(encoding="utf-8").casefold()
            self.assertNotIn("médicament et sa dose", contents)
            self.assertEqual(
                aggregate.read_text(encoding="utf-8").splitlines()[0].split(","),
                list(SUMMARY_FIELDS),
            )


if __name__ == "__main__":
    unittest.main()
