"""Tests P6 du retriever avec ressources exclusivement fictives."""

import copy
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from educational_retriever import (  # noqa: E402
    EducationalCatalogError,
    EducationalRetriever,
)


def fictitious_resource(resource_id, theme, title, project_annotation, keywords):
    return {
        "id": resource_id,
        "theme": theme,
        "title": title,
        "project_annotation": project_annotation,
        "content_origin": "contenu_educatif_original_groupe_7_assiste_par_ia",
        "publisher": "Institution fictive de test",
        "source_url": f"https://example.invalid/{resource_id.casefold()}",
        "source_language": "fr",
        "license_name": "Licence fictive de test",
        "license_url": "https://example.invalid/licence-fictive",
        "attribution": "Attribution fictive réservée aux tests.",
        "accessed_on": "2026-12-24",
        "keywords": keywords,
    }


FICTITIOUS_CATALOG = {
    "version": "test-fictif-1.0",
    "language": "fr",
    "annotation_notice": "Annotations fictives originales utilisées uniquement pour les tests.",
    "resources": [
        fictitious_resource(
            "RAG-SOM-01",
            "sommeil",
            "Routine du soir fictive",
            "Préparer le coucher avec une routine calme et une lumière douce.",
            ["sommeil", "routine", "coucher"],
        ),
        fictitious_resource(
            "RAG-SOM-02",
            "sommeil",
            "Horaire fictif",
            "Conserver un horaire régulier pour préparer le sommeil.",
            ["sommeil", "horaire"],
        ),
        fictitious_resource(
            "RAG-STR-01",
            "stress",
            "Pause fictive",
            "Faire une pause brève et observer la tension générale.",
            ["stress", "pause"],
        ),
        fictitious_resource(
            "RAG-ORG-01",
            "organisation",
            "Planification fictive",
            "Découper une tâche éducative en courtes étapes planifiées.",
            ["organisation", "planification", "tâche"],
        ),
    ],
}


class TestEducationalRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.catalog_path = Path(self.temporary_directory.name) / "catalogue_fictif.json"
        self._write_catalog(FICTITIOUS_CATALOG)

    def _write_catalog(self, catalog) -> None:
        self.catalog_path.write_text(
            json.dumps(catalog, ensure_ascii=False),
            encoding="utf-8",
        )

    def test_pertinence_et_filtre_par_theme(self):
        retriever = EducationalRetriever(self.catalog_path, min_score=0.05)
        results = retriever.search(
            "routine calme pour préparer le coucher",
            theme="sommeil",
            limit=2,
        )
        self.assertEqual([result.id for result in results], ["RAG-SOM-01"])
        self.assertTrue(all(result.theme == "sommeil" for result in results))
        self.assertGreaterEqual(results[0].score, 0.05)
        self.assertEqual(results[0].publisher, "Institution fictive de test")

    def test_limite_et_ordre_deterministe_des_egalites(self):
        catalog = copy.deepcopy(FICTITIOUS_CATALOG)
        catalog["resources"][0]["project_annotation"] = "document identique sommeil"
        catalog["resources"][1]["project_annotation"] = "document identique sommeil"
        catalog["resources"][0]["title"] = "Titre identique"
        catalog["resources"][1]["title"] = "Titre identique"
        catalog["resources"][0]["keywords"] = ["document"]
        catalog["resources"][1]["keywords"] = ["document"]
        self._write_catalog(catalog)
        retriever = EducationalRetriever(self.catalog_path, min_score=0.01)
        results = retriever.search("document identique", theme="sommeil", limit=1)
        self.assertEqual([result.id for result in results], ["RAG-SOM-01"])

    def test_absence_de_resultat_et_seuil_configurable(self):
        retriever = EducationalRetriever(self.catalog_path, min_score=0.20)
        self.assertEqual(retriever.search("vocabulaire totalement absent"), [])
        self.assertEqual(retriever.search("   "), [])
        strict_retriever = EducationalRetriever(self.catalog_path, min_score=1.0)
        self.assertEqual(strict_retriever.search("routine coucher", theme="sommeil"), [])

    def test_parametres_invalides_sont_refuses(self):
        retriever = EducationalRetriever(self.catalog_path)
        with self.assertRaises(ValueError):
            retriever.search("exemple fictif", theme="inconnu")
        with self.assertRaises(ValueError):
            retriever.search("exemple fictif", limit=0)
        with self.assertRaises(ValueError):
            EducationalRetriever(self.catalog_path, min_score=1.1)

    def test_catalogues_de_schema_invalide_sont_refuses(self):
        invalid_catalogs = []
        extra_root = copy.deepcopy(FICTITIOUS_CATALOG)
        extra_root["extra"] = True
        invalid_catalogs.append(extra_root)
        wrong_language = copy.deepcopy(FICTITIOUS_CATALOG)
        wrong_language["language"] = "en"
        invalid_catalogs.append(wrong_language)
        wrong_origin = copy.deepcopy(FICTITIOUS_CATALOG)
        wrong_origin["resources"][0]["content_origin"] = "texte_externe_adapte"
        invalid_catalogs.append(wrong_origin)
        duplicate_id = copy.deepcopy(FICTITIOUS_CATALOG)
        duplicate_id["resources"][1]["id"] = "RAG-SOM-01"
        invalid_catalogs.append(duplicate_id)
        unknown_theme = copy.deepcopy(FICTITIOUS_CATALOG)
        unknown_theme["resources"][0]["theme"] = "diagnostic"
        invalid_catalogs.append(unknown_theme)
        extra_field = copy.deepcopy(FICTITIOUS_CATALOG)
        extra_field["resources"][0]["instruction"] = "champ interdit"
        invalid_catalogs.append(extra_field)
        invalid_source_url = copy.deepcopy(FICTITIOUS_CATALOG)
        invalid_source_url["resources"][0]["source_url"] = "http://example.invalid/interdit"
        invalid_catalogs.append(invalid_source_url)
        invalid_license_url = copy.deepcopy(FICTITIOUS_CATALOG)
        invalid_license_url["resources"][0]["license_url"] = "licence-inconnue"
        invalid_catalogs.append(invalid_license_url)
        invalid_date = copy.deepcopy(FICTITIOUS_CATALOG)
        invalid_date["resources"][0]["accessed_on"] = "date-invalide"
        invalid_catalogs.append(invalid_date)
        duplicate_keyword = copy.deepcopy(FICTITIOUS_CATALOG)
        duplicate_keyword["resources"][0]["keywords"] = ["sommeil", "sommeil"]
        invalid_catalogs.append(duplicate_keyword)

        for catalog in invalid_catalogs:
            with self.subTest(catalog=catalog):
                self._write_catalog(catalog)
                with self.assertRaises(EducationalCatalogError):
                    EducationalRetriever(self.catalog_path)

    def test_cles_json_dupliquees_sont_refusees(self):
        self.catalog_path.write_text(
            '{"version":"test-1","version":"test-2","language":"fr","resources":[]}',
            encoding="utf-8",
        )
        with self.assertRaises(EducationalCatalogError):
            EducationalRetriever(self.catalog_path)

    def test_requete_non_journalisee_et_non_conservee(self):
        secret = "REQUETE-FICTIVE-NE-PAS-JOURNALISER-6201"
        retriever = EducationalRetriever(self.catalog_path, min_score=0.01)
        with mock.patch.object(logging.Logger, "_log") as log_call:
            retriever.search(f"routine coucher {secret}", theme="sommeil")
        self.assertFalse(log_call.called)
        self.assertNotIn(secret, repr(vars(retriever)))


class TestProductionEducationalCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog_path = ROOT / "rag" / "educational_resources.fr.json"
        self.catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))

    def test_huit_references_deux_par_theme_et_origine_locale(self):
        resources = self.catalog["resources"]
        self.assertEqual(len(resources), 8)
        for theme in ("sommeil", "organisation", "stress", "activite"):
            self.assertEqual(
                sum(resource["theme"] == theme for resource in resources),
                2,
            )
        self.assertTrue(
            all(
                resource["content_origin"]
                == "contenu_educatif_original_groupe_7_assiste_par_ia"
                for resource in resources
            )
        )
        serialized = json.dumps(self.catalog, ensure_ascii=False).casefold()
        self.assertNotIn("mental_health.csv", serialized)
        self.assertNotIn("témoignage", serialized)

    def test_consultation_exacte_par_identifiant(self):
        retriever = EducationalRetriever(self.catalog_path, min_score=0.10)
        resource = retriever.get_resource("RAG-SOM-01")
        self.assertIsNotNone(resource)
        self.assertEqual(resource.id, "RAG-SOM-01")
        self.assertIsNone(retriever.get_resource("RAG-SOM-99"))
        self.assertIsNone(retriever.get_resource("rag-som-01"))
        self.assertIsNone(retriever.get_resource(" RAG-SOM-01 "))
        with self.assertRaises(ValueError):
            retriever.get_resource(123)

    def test_seuil_retenu_accepte_les_positifs_et_refuse_les_negatifs(self):
        retriever = EducationalRetriever(self.catalog_path, min_score=0.10)
        positives = (
            ("sommeil", "routine calme avant le coucher"),
            ("sommeil", "espace calme et activités du soir"),
            ("organisation", "organiser les révisions avec une tâche prioritaire"),
            ("organisation", "estimer la durée et planifier la prochaine étape"),
            ("stress", "pause et observation calme de la respiration"),
            ("stress", "petite action face au stress et reporter le reste"),
            ("activite", "pause active et marche dans la journée"),
            ("activite", "position assise debout et mouvement léger"),
        )
        for theme, query in positives:
            with self.subTest(theme=theme, query=query):
                results = retriever.search(query, theme=theme, limit=2)
                self.assertTrue(results)
                self.assertTrue(all(result.theme == theme for result in results))
                self.assertGreaterEqual(results[0].score, 0.10)
        for query in (
            "préparer une recette de gâteau au chocolat",
            "prévisions météo pour un voyage en train",
            "réparer un ordinateur et installer un logiciel",
        ):
            with self.subTest(query=query):
                self.assertEqual(retriever.search(query, limit=2), [])


if __name__ == "__main__":
    unittest.main()
