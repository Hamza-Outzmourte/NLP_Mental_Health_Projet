"""Tests P7 des deux outils locaux, sans appel réseau."""

from pathlib import Path
import sys
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_tools import (  # noqa: E402
    GET_TOOL_NAME,
    SEARCH_TOOL_NAME,
    EducationalToolbox,
    ResourceToolResult,
    SearchToolResult,
    ToolExecutionError,
)
from educational_retriever import EducationalRetriever, RetrievedResource  # noqa: E402


class TestEducationalToolbox(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = EducationalRetriever(
            ROOT / "rag" / "educational_resources.fr.json",
            min_score=0.10,
        )
        self.toolbox = EducationalToolbox(self.retriever)

    def test_recherche_valide_et_resultat_minimise(self):
        result = self.toolbox.execute(
            SEARCH_TOOL_NAME,
            {
                "query": "routine calme avant le coucher",
                "theme": "sommeil",
                "limit": 2,
            },
        )
        self.assertIsInstance(result, SearchToolResult)
        self.assertTrue(result.resources)
        self.assertTrue(all(resource.theme == "sommeil" for resource in result.resources))
        self.assertLessEqual(len(result.resources), 2)

    def test_consultation_exige_un_identifiant_autorise(self):
        result = self.toolbox.execute(
            GET_TOOL_NAME,
            {"resource_id": "RAG-SOM-01"},
            allowed_resource_ids=frozenset({"RAG-SOM-01"}),
        )
        self.assertIsInstance(result, ResourceToolResult)
        self.assertEqual(result.resource.id, "RAG-SOM-01")
        with self.assertRaises(ToolExecutionError) as context:
            self.toolbox.execute(
                GET_TOOL_NAME,
                {"resource_id": "RAG-SOM-02"},
                allowed_resource_ids=frozenset({"RAG-SOM-01"}),
            )
        self.assertEqual(context.exception.code, "resource_not_allowed")

    def test_noms_et_arguments_invalides_sont_refuses(self):
        cases = (
            ("outil_invente", {}, "unknown_tool"),
            (
                SEARCH_TOOL_NAME,
                {"query": "sommeil", "theme": "sommeil", "limit": 2, "extra": True},
                "invalid_arguments",
            ),
            (
                SEARCH_TOOL_NAME,
                {"query": "sommeil", "theme": "sommeil", "limit": 3},
                "invalid_arguments",
            ),
            (
                GET_TOOL_NAME,
                {"resource_id": "rag-som-01"},
                "invalid_arguments",
            ),
        )
        for name, arguments, expected_code in cases:
            with self.subTest(name=name, arguments=arguments):
                with self.assertRaises(ToolExecutionError) as context:
                    self.toolbox.execute(name, arguments)
                self.assertEqual(context.exception.code, expected_code)

    def test_absence_et_panne_de_recherche_sont_controlees(self):
        with self.assertRaises(ToolExecutionError) as no_result:
            self.toolbox.search_resources(
                {"query": "recette météorologique inconnue", "theme": None, "limit": 2}
            )
        self.assertEqual(no_result.exception.code, "no_resources")

        with mock.patch.object(self.retriever, "search", side_effect=RuntimeError("fictif")):
            with self.assertRaises(ToolExecutionError) as failure:
                self.toolbox.search_resources(
                    {"query": "routine sommeil", "theme": "sommeil", "limit": 2}
                )
        self.assertEqual(failure.exception.code, "tool_failure")

    def test_repli_global_reste_dans_le_meme_outil(self):
        arguments = {
            "query": "routine de sommeil avant le coucher",
            "theme": "stress",
            "limit": 2,
        }
        with self.assertRaises(ToolExecutionError) as without_fallback:
            self.toolbox.search_resources(arguments)
        self.assertEqual(without_fallback.exception.code, "no_resources")
        result = self.toolbox.search_resources(
            arguments,
            allow_global_fallback=True,
        )
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.initial_theme, "stress")
        self.assertTrue(result.resources)
        self.assertTrue(all(resource.theme == "sommeil" for resource in result.resources))

    def test_resultat_de_recherche_invalide_est_refuse(self):
        invalid = RetrievedResource(
            id="RAG-SOM-01",
            theme="sommeil",
            title="Fictif",
            project_annotation="Annotation fictive",
            content_origin="contenu_educatif_original_groupe_7_assiste_par_ia",
            publisher="Fictif",
            source_url="https://example.invalid/fictif",
            license_name="Fictive",
            attribution="Fictive",
            score=float("nan"),
        )
        with mock.patch.object(self.retriever, "search", return_value=[invalid]):
            with self.assertRaises(ToolExecutionError) as context:
                self.toolbox.search_resources(
                    {"query": "routine sommeil", "theme": "sommeil", "limit": 2}
                )
        self.assertEqual(context.exception.code, "invalid_tool_result")

    def test_requete_non_conservee(self):
        secret = "REQUETE-OUTIL-FICTIVE-7812"
        self.toolbox.search_resources(
            {"query": f"routine sommeil {secret}", "theme": "sommeil", "limit": 1}
        )
        self.assertNotIn(secret, repr(vars(self.toolbox)))
        self.assertNotIn(secret, repr(vars(self.retriever)))


if __name__ == "__main__":
    unittest.main()
