"""Tests d'intégration statiques et de prérequis du pipeline à huit étapes."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

RACINE = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("pipeline_main", RACINE / "main.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class TestArchitecturePipeline(unittest.TestCase):
    def test_huit_etapes_dans_ordre(self):
        scripts = [script for _, script in MODULE.ETAPES]
        self.assertEqual(scripts, [
            "01_eda_dataset.py", "02_preprocessing.py", "03_vectorization.py",
            "04_classification_eval.py", "05_results_analysis.py", "06_text_similarity.py",
            "07_kmeans_clustering.py", "08_cah_clustering.py",
        ])

    def test_p3_accepte_dataset_brut_si_pretraite_absent(self):
        with tempfile.TemporaryDirectory() as dossier:
            racine = Path(dossier)
            (racine / "src").mkdir(); (racine / "data").mkdir(); (racine / "outputs/models").mkdir(parents=True)
            (racine / "src/06_text_similarity.py").write_text("", encoding="utf-8")
            (racine / "data/mental_health.csv").write_text("text,label\n", encoding="utf-8")
            artefacts = [racine / "outputs/models" / nom for nom in (
                "tfidf_vectorizer.joblib", "word2vec.model", "split_ids.joblib"
            )]
            for chemin in artefacts: chemin.write_bytes(b"test")
            with patch.multiple(MODULE, RACINE=racine, CHEMIN_PRETRAITE=racine / "outputs/data_preprocessed.csv",
                                DOSSIER_MODELES=racine / "outputs/models", ARTEFACTS_REPRESENTATIONS=artefacts):
                self.assertEqual(MODULE.prerequis_manquants(6), [])

    def test_p3_signale_les_prerequis_manquants(self):
        with tempfile.TemporaryDirectory() as dossier:
            racine = Path(dossier); (racine / "src").mkdir()
            (racine / "src/06_text_similarity.py").write_text("", encoding="utf-8")
            artefacts = [racine / "outputs/models" / nom for nom in (
                "tfidf_vectorizer.joblib", "word2vec.model", "split_ids.joblib"
            )]
            with patch.multiple(MODULE, RACINE=racine, CHEMIN_PRETRAITE=racine / "outputs/data_preprocessed.csv",
                                DOSSIER_MODELES=racine / "outputs/models", ARTEFACTS_REPRESENTATIONS=artefacts):
                messages = MODULE.prerequis_manquants(6)
            self.assertTrue(any("artefact absent" in message for message in messages))
            self.assertTrue(any("corpus indisponible" in message for message in messages))

    def test_etape_huit_exige_les_modules_p3_precedents(self):
        with tempfile.TemporaryDirectory() as dossier:
            racine = Path(dossier); (racine / "src").mkdir(); (racine / "outputs/models").mkdir(parents=True)
            (racine / "src/08_cah_clustering.py").write_text("", encoding="utf-8")
            (racine / "outputs/data_preprocessed.csv").parent.mkdir(exist_ok=True)
            (racine / "outputs/data_preprocessed.csv").write_text("id_origine,text_clean,label\n", encoding="utf-8")
            artefacts = [racine / "outputs/models" / nom for nom in (
                "tfidf_vectorizer.joblib", "word2vec.model", "split_ids.joblib"
            )]
            for chemin in artefacts: chemin.write_bytes(b"test")
            with patch.multiple(MODULE, RACINE=racine, CHEMIN_PRETRAITE=racine / "outputs/data_preprocessed.csv",
                                DOSSIER_MODELES=racine / "outputs/models", ARTEFACTS_REPRESENTATIONS=artefacts):
                messages = MODULE.prerequis_manquants(8)
            dependances = [message for message in messages if "script dépendant absent" in message]
            self.assertEqual(len(dependances), 2)

    def test_tests_unitaires_non_appeles_par_les_main_p3(self):
        for nom in ("06_text_similarity.py", "07_kmeans_clustering.py", "08_cah_clustering.py"):
            arbre = ast.parse((RACINE / "src" / nom).read_text(encoding="utf-8"))
            fonction_main = next(n for n in arbre.body if isinstance(n, ast.FunctionDef) and n.name == "main")
            appels = {
                n.func.id for n in ast.walk(fonction_main)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            }
            self.assertNotIn("executer_tests_unitaires", appels, nom)


class TestNotebookEtDocumentation(unittest.TestCase):
    def test_notebook_sans_sorties_et_avec_p3(self):
        notebook = json.loads((RACINE / "pipeline.ipynb").read_text(encoding="utf-8"))
        texte = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        for titre in ("Étape 6 : Similarité textuelle", "Étape 7 : Classification non supervisée K-means",
                      "Étape 8 : Classification ascendante hiérarchique"):
            self.assertIn(titre, texte)
        self.assertEqual(sum(len(cell.get("outputs", [])) for cell in notebook["cells"]), 0)
        self.assertTrue(all(cell.get("execution_count") is None for cell in notebook["cells"] if cell["cell_type"] == "code"))
        self.assertNotIn("text_original", texte)

    def test_notebook_ne_lance_pas_les_tests(self):
        notebook = json.loads((RACINE / "pipeline.ipynb").read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertNotIn("unittest discover", code)
        self.assertNotIn("executer_tests_unitaires", code)

    def test_readme_documente_huit_etapes_et_tests(self):
        texte = (RACINE / "README.md").read_text(encoding="utf-8")
        self.assertIn("pipeline à huit étapes", texte)
        self.assertIn("--depuis 6", texte)
        self.assertIn('test_*.py', texte)


if __name__ == "__main__":
    unittest.main()
