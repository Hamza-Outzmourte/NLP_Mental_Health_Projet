"""Tests unitaires P3.3 sur données synthétiques uniquement."""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

RACINE = Path(__file__).resolve().parent.parent
SRC = RACINE / "src"
sys.path.insert(0, str(SRC))
SPEC = importlib.util.spec_from_file_location("cah_p33", SRC / "08_cah_clustering.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def sha256(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


class TestMemoireEtEchantillon(unittest.TestCase):
    def test_estimation_vecteur_condense(self):
        n, memoire = MODULE.verifier_taille_cah(2000)
        self.assertEqual(n, 1_999_000)
        self.assertAlmostEqual(memoire, n * 8 / 1024**2)
        self.assertLess(memoire, 16)

    def test_limite_memoire(self):
        with self.assertRaises(ValueError):
            MODULE.verifier_taille_cah(MODULE.MAX_DOCUMENTS_CAH + 1)
        with self.assertRaises(ValueError):
            MODULE.verifier_taille_cah(2)

    def test_echantillon_commun_reproductible_sans_labels(self):
        km = MODULE.module_kmeans()
        indices = np.arange(3000)
        a = km.echantillon_sans_labels(indices, 2000, seed=42)
        b = km.echantillon_sans_labels(indices, 2000, seed=42)
        np.testing.assert_array_equal(a, b)
        self.assertNotIn("label", inspect.signature(km.echantillon_sans_labels).parameters)


class TestArbresEtCoupes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, _ = make_blobs(n_samples=90, centers=3, n_features=5, cluster_std=0.35, random_state=42)
        cls.x = x.astype(np.float32)

    def test_quatre_linkages_et_distance_euclidienne(self):
        for methode in MODULE.LINKAGES:
            arbre, distances, correlation, _ = MODULE.construire_arbre(self.x, methode)
            self.assertEqual(arbre.shape, (len(self.x) - 1, 4))
            np.testing.assert_allclose(distances, pdist(self.x, metric="euclidean"))
            self.assertTrue(np.isfinite(correlation))
            self.assertGreaterEqual(correlation, -1)
            self.assertLessEqual(correlation, 1)

    def test_nombre_effectif_verifie(self):
        arbre = linkage(pdist(self.x), method="ward")
        labels, infos = MODULE.extraire_partition(arbre, 3)
        self.assertEqual(infos["Clusters effectifs"], len(np.unique(labels)))
        self.assertEqual(infos["Clusters effectifs"], 3)
        self.assertTrue(infos["Nombre exact"])

    def test_egalites_de_fusion_documentees(self):
        x = np.zeros((8, 2), dtype=float)
        arbre = linkage(pdist(x), method="single")
        labels, infos = MODULE.extraire_partition(arbre, 4)
        self.assertTrue(infos["Égalité"])
        self.assertLessEqual(infos["Clusters effectifs"], 4)
        self.assertEqual(len(labels), 8)

    def test_arbre_reutilise_pour_plusieurs_k(self):
        resultat = MODULE.evaluer_arbre(self.x, "synthétique", "average", k_valeurs=(2, 3, 4))
        self.assertEqual(set(resultat.partitions), {2, 3, 4})
        self.assertEqual(len(resultat.metriques), 3)
        for k, labels in resultat.partitions.items():
            self.assertEqual(len(labels), len(self.x))
            self.assertEqual(len(np.unique(labels)), int(resultat.metriques.loc[resultat.metriques["k demandé"] == k, "Clusters effectifs"].iloc[0]))

    def test_metriques_valides(self):
        resultat = MODULE.evaluer_arbre(self.x, "synthétique", "complete", k_valeurs=(2, 3, 4))
        self.assertTrue(resultat.metriques["Silhouette"].between(-1, 1).all())
        self.assertTrue((resultat.metriques["Davies-Bouldin"] >= 0).all())
        self.assertTrue((resultat.metriques["Calinski-Harabasz"] >= 0).all())
        self.assertTrue((resultat.metriques["Cluster minimum"] > 0).all())


class TestSelection(unittest.TestCase):
    def _ligne(self, linkage_nom, k, silhouette, coph, minimum, degeneree=False, exact=True):
        return {
            "Représentation": "X", "Linkage": linkage_nom, "k demandé": k,
            "Clusters effectifs": k if exact else k - 1, "Nombre exact": exact,
            "Silhouette": silhouette, "Corrélation cophénétique": coph,
            "Cluster minimum (%)": minimum, "Cluster minimum": int(minimum * 10),
            "Partition dégénérée": degeneree,
        }

    def test_partitions_degenerees_exclues(self):
        table = pd.DataFrame([
            self._ligne("single", 2, 0.9, 0.9, 0.5, degeneree=True),
            self._ligne("ward", 3, 0.5, 0.8, 20),
        ])
        choix = MODULE.selectionner_configuration(table)
        self.assertEqual(choix["Linkage"], "ward")
        self.assertEqual(choix["k demandé"], 3)

    def test_silhouette_puis_cophenetique(self):
        table = pd.DataFrame([
            self._ligne("ward", 2, 0.500, 0.80, 20),
            self._ligne("average", 3, 0.504, 0.90, 15),
            self._ligne("single", 4, 0.470, 0.99, 10),
        ])
        choix = MODULE.selectionner_configuration(table, tolerance=0.005)
        self.assertEqual(choix["Linkage"], "average")
        choix_strict = MODULE.selectionner_configuration(table, tolerance=0.001)
        self.assertEqual(choix_strict["k demandé"], 3)

    def test_selection_ne_prend_aucun_label(self):
        self.assertNotIn("label", inspect.signature(MODULE.selectionner_configuration).parameters)
        self.assertNotIn("label", inspect.signature(MODULE.evaluer_arbre).parameters)

    def test_aucune_partition_eligible(self):
        table = pd.DataFrame([self._ligne("single", 2, 0.9, 0.9, 0.1, degeneree=True)])
        with self.assertRaises(ValueError):
            MODULE.selectionner_configuration(table)


class TestComparaisonEtConfidentialite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, y = make_blobs(n_samples=120, centers=3, n_features=4, cluster_std=0.4, random_state=42)
        cls.x = x.astype(np.float32)
        cls.y = y
        arbre = linkage(pdist(cls.x), method="ward")
        cls.labels_cah, _ = MODULE.extraire_partition(arbre, 3)

    def test_comparaison_kmeans_cah_memes_donnees(self):
        ligne = pd.Series({"Linkage": "ward", "k demandé": 3, "Temps arbre (s)": 0.1, "Temps partition (s)": 0.01})
        resultat = MODULE.comparer_cah_kmeans(self.x, self.y, "X", "k=3", ligne, self.labels_cah, 3)
        self.assertEqual(resultat["CAH k"], 3)
        self.assertEqual(resultat["K-means k"], 3)
        self.assertTrue(-1 <= resultat["ARI CAH/K-means"] <= 1)
        self.assertTrue(-1 <= resultat["CAH silhouette"] <= 1)
        self.assertTrue(-1 <= resultat["K-means silhouette"] <= 1)

    def test_ari_invariant_aux_numeros(self):
        permutes = np.array([2, 0, 1])[self.labels_cah]
        self.assertAlmostEqual(adjusted_rand_score(self.y, self.labels_cah), adjusted_rand_score(self.y, permutes))

    def test_masquage_petites_cellules(self):
        clusters = np.array([0] * 10 + [1] * 10)
        labels = np.array([0] * 9 + [1] + [0] * 5 + [1] * 5)
        brute, publique = MODULE.distribution_confidentielle(clusters, labels)
        self.assertEqual(brute.loc[0, "Label 1"], 1)
        self.assertEqual(publique.loc[0, "Label 1"], "<5")
        self.assertEqual(publique.loc[0, "Label 0"], "masqué")
        self.assertEqual(publique.loc[0, "Total"], "masqué")
        self.assertEqual(publique.loc[0, "Label 1 (%)"], "masqué")

    def test_suppression_complementaire_empeche_soustraction(self):
        clusters = np.array([0] * 12 + [1] * 12)
        labels = np.array([0] * 10 + [1] * 2 + [0] * 6 + [1] * 6)
        _, publique = MODULE.distribution_confidentielle(clusters, labels)
        # Ligne sensible : aucune valeur additive permettant de déduire le « 2 » n'est visible.
        self.assertEqual(publique.loc[0, "Label 1"], "<5")
        self.assertEqual(publique.loc[0, "Label 0"], "masqué")
        self.assertEqual(publique.loc[0, "Total"], "masqué")
        self.assertEqual(publique.loc[0, "Label 1 (%)"], "masqué")
        # Ligne non sensible : les agrégats restent disponibles.
        self.assertEqual(publique.loc[1, "Label 0"], 6)
        self.assertEqual(publique.loc[1, "Label 1"], 6)
        self.assertEqual(publique.loc[1, "Total"], 12)
        self.assertEqual(publique.loc[1, "Label 1 (%)"], "50.00")

    def test_source_sans_export_individuel_ni_modele(self):
        source = (SRC / "08_cah_clustering.py").read_text(encoding="utf-8")
        for motif in ["joblib.dump", ".save(", "text_original", "id_origine", "to_csv("]:
            self.assertNotIn(motif, source)
        self.assertIn("no_labels=True", source)

    def test_integrite_des_artefacts(self):
        sim = MODULE.module_similarite()
        chemins = sorted(p for p in MODULE.DOSSIER_MODELES.iterdir() if p.is_file())
        avant = [sha256(p) for p in chemins]
        sim.charger_artefacts()
        apres = [sha256(p) for p in chemins]
        self.assertEqual(avant, apres)
        self.assertGreaterEqual(len(chemins), 3)


if __name__ == "__main__":
    unittest.main()
