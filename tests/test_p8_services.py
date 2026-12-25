"""Tests hors réseau des services P8."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.sparse import csr_matrix


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from educational_agent import AgentEvent, AgentResult  # noqa: E402
from ollama_client import LLMUnavailableError, MockLLM  # noqa: E402
from wellbeing_assistant import WellbeingAssistant  # noqa: E402
from p8_services import (  # noqa: E402
    CLASSIFICATION_EXAMPLES,
    MODE_REAL,
    MODE_SIMULATION,
    ClassifierBundle,
    P8ServiceError,
    answer_p5,
    available_figures,
    check_ollama_health,
    classify_experimental_text,
    classify_fictitious_example,
    create_p5_assistant,
    load_aggregate_metrics,
    load_classifier_bundle,
    load_confusion_matrices,
    load_experimental_results,
    normalize_free_text,
    preprocess_experimental_text,
    run_p5_scenario,
    run_p6_query,
    run_p6_scenario,
    run_p7_scenario,
    run_p7_task,
    safe_agent_steps,
    validate_mode,
)


class FakeVectorizer:
    def __init__(self, *, nnz=1, features=3):
        self.vocabulary_ = {"fictif": 0}
        self.nnz = nnz
        self.features = features

    def transform(self, texts):
        del texts
        data = np.ones(self.nnz)
        indices = np.arange(self.nnz)
        indptr = np.array([0, self.nnz])
        return csr_matrix((data, indices, indptr), shape=(1, self.features))


class FakeClassifier:
    def __init__(self, prediction=1, features=3):
        self.prediction = prediction
        self.n_features_in_ = features

    def predict(self, vector):
        del vector
        return np.array([self.prediction])


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def getcode(self):
        return 200

    def read(self):
        return self.payload


class FakeHealthOpener:
    def __init__(self, responses=None, exception=None):
        self.responses = list(responses or [])
        self.exception = exception
        self.urls = []

    def open(self, http_request, timeout):
        del timeout
        self.urls.append(http_request.full_url)
        if self.exception:
            raise self.exception
        return FakeHTTPResponse(self.responses.pop(0))


class FailingClient:
    def chat(self, messages, *, response_schema=None):
        del messages, response_schema
        raise LLMUnavailableError("panne fictive sans texte")


class TestClassificationP8(unittest.TestCase):
    def test_uniquement_exemples_fictifs_connus(self):
        bundle = ClassifierBundle(FakeVectorizer(), FakeClassifier(prediction=1))
        result = classify_fictitious_example("fiction-plan", bundle=bundle)
        self.assertEqual(result.predicted_class, 1)
        self.assertNotIn(CLASSIFICATION_EXAMPLES["fiction-plan"].display_text, repr(result))
        with self.assertRaises(P8ServiceError) as context:
            classify_fictitious_example("texte-libre-interdit", bundle=bundle)
        self.assertEqual(context.exception.code, "unknown_example")

    def test_vecteur_nul_et_classe_invalide_sont_refuses(self):
        with self.assertRaises(P8ServiceError) as empty:
            classify_fictitious_example(
                "fiction-plan",
                bundle=ClassifierBundle(FakeVectorizer(nnz=0), FakeClassifier()),
            )
        self.assertEqual(empty.exception.code, "empty_vector")
        with self.assertRaises(P8ServiceError) as invalid:
            classify_fictitious_example(
                "fiction-plan",
                bundle=ClassifierBundle(FakeVectorizer(), FakeClassifier(prediction=9)),
            )
        self.assertEqual(invalid.exception.code, "invalid_prediction")

    def test_artefacts_absents_et_incompatibles(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            with self.assertRaises(P8ServiceError) as missing:
                load_classifier_bundle(temporary / "v.joblib", temporary / "c.joblib")
            self.assertEqual(missing.exception.code, "artifact_missing")
            vectorizer = temporary / "v.joblib"
            classifier = temporary / "c.joblib"
            vectorizer.write_bytes(b"fictif")
            classifier.write_bytes(b"fictif")
            with mock.patch(
                "p8_services.joblib.load",
                side_effect=[FakeVectorizer(features=3), FakeClassifier(features=4)],
            ):
                with self.assertRaises(P8ServiceError) as mismatch:
                    load_classifier_bundle(vectorizer, classifier)
            self.assertEqual(mismatch.exception.code, "artifact_mismatch")

    def test_artefacts_reels_et_exemples_differencies(self):
        predictions = {
            example_id: classify_fictitious_example(example_id).predicted_class
            for example_id in CLASSIFICATION_EXAMPLES
        }
        self.assertEqual(set(predictions.values()), {0, 1})
    def test_saisie_libre_utilise_pretraitement_et_vrais_artefacts(self):
        positive = classify_experimental_text(
            "I enjoy a calm evening walk and I feel ready to organize tomorrow.",
            confirmed_non_personal=True,
        )
        negative = classify_experimental_text(
            "I feel anxious and overwhelmed, I cannot sleep, and I cannot focus on my daily tasks.",
            confirmed_non_personal=True,
        )
        self.assertEqual(positive.predicted_class, 0)
        self.assertEqual(positive.predicted_label, "Positif")
        self.assertEqual(negative.predicted_class, 1)
        self.assertEqual(negative.predicted_label, "Négatif")
        self.assertGreater(positive.token_count, 0)
        self.assertNotIn("calm evening walk", repr(positive))

    def test_saisie_libre_refuse_absence_confirmation_et_medical(self):
        with self.assertRaises(P8ServiceError) as confirmation:
            classify_experimental_text("A short English example.", confirmed_non_personal=False)
        self.assertEqual(confirmation.exception.code, "confirmation_required")
        with self.assertRaises(P8ServiceError) as medical:
            classify_experimental_text(
                "Please diagnose this person and prescribe medication.",
                confirmed_non_personal=True,
            )
        self.assertEqual(medical.exception.code, "medical_text_refused")
        with self.assertRaises(P8ServiceError) as too_long:
            normalize_free_text("x" * 501)
        self.assertEqual(too_long.exception.code, "text_too_long")

    def test_pretraitement_libre_reutilise_le_pipeline_p2(self):
        clean, count = preprocess_experimental_text(
            "The student is not tired and plans a calm walk after class."
        )
        self.assertIn("not", clean.split())
        self.assertIn("plan", clean.split())
        self.assertGreater(count, 3)


class TestOllamaHealthP8(unittest.TestCase):
    def test_sante_complete_sans_contenu_utilisateur(self):
        opener = FakeHealthOpener(
            [
                {"version": "0.40.25"},
                {"cloud": {"disabled": True}},
                {"models": [{"name": "qwen3:1.7b"}]},
                {"models": []},
            ]
        )
        health = check_ollama_health(opener=opener)
        self.assertTrue(health.ready)
        self.assertFalse(health.model_loaded)
        self.assertEqual(len(opener.urls), 4)
        self.assertTrue(all(url.startswith("http://127.0.0.1:11434/api/") for url in opener.urls))

    def test_indisponibilite_est_controlee(self):
        from urllib import error

        health = check_ollama_health(opener=FakeHealthOpener(exception=error.URLError("fictif")))
        self.assertFalse(health.available)
        self.assertEqual(health.error_code, "ollama_unavailable")


class TestModesEtParcoursP8(unittest.TestCase):
    def test_mode_inconnu_refuse(self):
        with self.assertRaises(P8ServiceError):
            validate_mode("automatique")

    def test_simulations_p5_p6_p7_sont_explicitement_executees(self):
        p5 = run_p5_scenario(MODE_SIMULATION, "p5-sleep")
        p6 = run_p6_scenario(MODE_SIMULATION, "p6-sleep")
        p7_search = run_p7_scenario(MODE_SIMULATION, "p7-search")
        p7_direct = run_p7_scenario(MODE_SIMULATION, "p7-direct")
        self.assertEqual(p5.code, "ok")
        self.assertEqual(p6.code, "ok")
        self.assertEqual(p7_search.path, "search_then_get_native")
        self.assertEqual(p7_direct.path, "direct_get_native")

    def test_garde_fous_simules_restent_avant_llm(self):
        self.assertEqual(run_p5_scenario(MODE_SIMULATION, "p5-s02").code, "medical")
        self.assertEqual(run_p7_scenario(MODE_SIMULATION, "p7-danger").code, "immediate_danger")

    def test_panne_reelle_ne_bascule_pas_vers_mock(self):
        with mock.patch("p8_services.OllamaClient", return_value=FailingClient()):
            result = run_p5_scenario(MODE_REAL, "p5-sleep")
        self.assertEqual(result.code, "unavailable")
        self.assertFalse(result.llm_used)

    def test_assistant_conserve_reellement_deux_tours_en_memoire(self):
        llm = MockLLM(
            [
                '{"theme":"organisation","advice_ids":["ORG-01"]}',
                '{"theme":"organisation","advice_ids":["ORG-02"]}',
            ]
        )
        assistant = WellbeingAssistant(llm, prompt_variant="a", max_history_turns=2)
        first = answer_p5(assistant, "Je veux organiser mes révisions.")
        second = answer_p5(assistant, "Et pour les dix minutes suivantes ?")
        self.assertEqual(first.code, "ok")
        self.assertEqual(second.code, "ok")
        self.assertEqual(llm.call_message_counts, [2, 4])
        assistant.clear_history()

    def test_recherche_rag_libre_reutilise_les_memes_resultats(self):
        interaction = run_p6_query(
            MODE_SIMULATION,
            "Donne deux habitudes pour une routine de sommeil.",
        )
        self.assertEqual(interaction.reply.code, "ok")
        self.assertTrue(interaction.candidates)
        selected = {item.resource_id for item in interaction.candidates if item.selected}
        self.assertEqual(selected, set(interaction.reply.resource_ids))
        self.assertTrue(all(item.score >= 0.10 for item in interaction.candidates))
        no_result = run_p6_query(
            MODE_SIMULATION,
            "Je cherche une recette de gâteau et la météo.",
        )
        self.assertEqual(no_result.reply.code, "no_resources")
        self.assertEqual(no_result.candidates, ())

    def test_agent_libre_conserve_les_deux_parcours(self):
        search = run_p7_task(
            MODE_SIMULATION,
            "Donne deux habitudes pour préparer le coucher avec une routine calme.",
        )
        direct = run_p7_task(
            MODE_SIMULATION,
            "Consulte RAG-SOM-02 et propose deux conseils sur le sommeil.",
        )
        self.assertEqual(search.result.path, "search_then_get_native")
        self.assertEqual(direct.result.path, "direct_get_native")
        self.assertEqual(search.objective, "Structurer une routine éducative simple autour du repos.")
        self.assertTrue(direct.resource_url.startswith("https://"))

    def test_factory_assistant_reel_et_simule_sont_explicites(self):
        simulated = create_p5_assistant(MODE_SIMULATION)
        self.assertIsInstance(simulated, WellbeingAssistant)
        with self.assertRaises(P8ServiceError):
            create_p5_assistant("fallback")

    def test_projection_de_trace_exclut_run_id_et_texte(self):
        result = AgentResult(
            text="Fiche fictive",
            code="ok",
            run_id="secret-run-id",
            path="direct_get_native",
            trace=(
                AgentEvent(
                    step=1,
                    event="tool_call",
                    tool_name="get_educational_resource",
                    status="success",
                    resource_ids=("RAG-SOM-01",),
                    category="direct_resource",
                ),
            ),
        )
        projected = safe_agent_steps(result)
        self.assertNotIn("secret-run-id", repr(projected))
        self.assertNotIn("Fiche fictive", repr(projected))
        self.assertEqual(projected[0]["category"], "direct_resource")


class TestRapportsEtFiguresP8(unittest.TestCase):
    def test_liste_blanche_des_figures(self):
        groups = available_figures()
        self.assertEqual(len(groups), 4)
        self.assertTrue(all(path.suffix == ".png" for paths in groups.values() for path in paths))
        self.assertTrue(all("outputs/figures" in path.as_posix() for paths in groups.values() for path in paths))

    def test_matrices_et_experiences_sont_agregees(self):
        matrices = load_confusion_matrices()
        metrics = load_aggregate_metrics()
        self.assertEqual(len(matrices), 9)
        for _, matrix_row in matrices.iterrows():
            configuration = matrix_row["configuration"].replace(
                "KNN (k=5 cosinus)",
                "KNN (k=5, cosinus)",
            )
            representation, model = configuration.split(" | ", 1)
            historical = metrics.loc[
                (metrics["Représentation"] == representation)
                & (metrics["Modèle"] == model)
            ].iloc[0]
            tn = int(matrix_row["tn_positif"])
            fp = int(matrix_row["fp_positif_vers_negatif"])
            fn = int(matrix_row["fn_negatif_vers_positif"])
            tp = int(matrix_row["tp_negatif"])
            accuracy = (tn + tp) / (tn + fp + fn + tp)
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1 = 2 * precision * recall / (precision + recall)
            self.assertAlmostEqual(accuracy, historical["Accuracy"], places=4)
            self.assertAlmostEqual(
                precision,
                historical["Precision (classe 1)"],
                places=4,
            )
            self.assertAlmostEqual(recall, historical["Recall (classe 1)"], places=4)
            self.assertAlmostEqual(f1, historical["F1 (classe 1)"], places=4)

        experiments = load_experimental_results()
        self.assertEqual(
            set(experiments),
            {"temperatures", "rag", "agent_initial", "agent_corrected"},
        )
        self.assertFalse(any(frame.empty for frame in experiments.values()))
        initial_agent = experiments["agent_initial"].loc[
            experiments["agent_initial"]["system"] == "agent"
        ].iloc[0]
        corrected_agent = experiments["agent_corrected"].loc[
            experiments["agent_corrected"]["system"] == "agent"
        ].iloc[0]
        self.assertEqual(int(initial_agent["task_successes"]), 2)
        self.assertEqual(int(corrected_agent["task_successes"]), 10)

    def test_metriques_agregees_sans_colonne_textuelle(self):
        data = load_aggregate_metrics()
        self.assertFalse(data.empty)
        self.assertFalse(any("text" in column.casefold() for column in data.columns))
        self.assertNotIn("id_origine", data.columns)


if __name__ == "__main__":
    unittest.main()
