"""Tests unitaires P3.2 sur données synthétiques uniquement."""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

RACINE = Path(__file__).resolve().parent.parent
SRC = RACINE / "src"
sys.path.insert(0, str(SRC))
SPEC = importlib.util.spec_from_file_location("kmeans_p32", SRC / "07_kmeans_clustering.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def sha256(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


class TestNormalisationEtReduction(unittest.TestCase):
    def test_normalisation_et_vecteur_nul(self):
        x = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        normalise, valides = MODULE.normaliser_vecteurs(x)
        np.testing.assert_array_equal(valides, [True, False, True])
        np.testing.assert_allclose(np.linalg.norm(normalise[valides], axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(normalise[1], [0.0, 0.0])

    def test_svd_ajuste_train_et_transforme_test(self):
        appels = []

        class FauxSVD:
            def __init__(self, n_components, n_iter, random_state):
                self.n_components = n_components

            def fit_transform(self, x):
                appels.append(("fit_train", x.shape))
                return np.asarray(x)[:, :self.n_components]

            def transform(self, x):
                appels.append(("transform_test", x.shape))
                return np.asarray(x)[:, :self.n_components]

        train = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 2.0], [2.0, 0.0, 1.0]])
        test = np.array([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        tr, te, val_tr, val_te, _ = MODULE.reduire_tfidf(train, test, n_components=2, fabrique_svd=FauxSVD)
        self.assertEqual(appels, [("fit_train", (3, 3)), ("transform_test", (2, 3))])
        self.assertEqual(tr.shape, (3, 2))
        self.assertEqual(te.shape, (2, 2))
        self.assertTrue(val_tr.all())
        np.testing.assert_array_equal(val_te, [True, False])


class TestEchantillonnageSansLabels(unittest.TestCase):
    def test_reproductible_et_independant_des_labels(self):
        indices = np.arange(100)
        a = MODULE.echantillon_sans_labels(indices, 20, seed=42)
        b = MODULE.echantillon_sans_labels(indices, 20, seed=42)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(np.unique(a)), 20)
        self.assertNotIn("label", inspect.signature(MODULE.echantillon_sans_labels).parameters)

    def test_taille_invalide(self):
        with self.assertRaises(ValueError):
            MODULE.echantillon_sans_labels(np.arange(5), 6)
        with self.assertRaises(ValueError):
            MODULE.echantillon_sans_labels(np.arange(5), 0)

    def test_positions_dans_valides(self):
        valides = np.array([1, 3, 5, 7])
        positions = MODULE.positions_dans_valides(valides, np.array([7, 1, 5]))
        np.testing.assert_array_equal(positions, [3, 0, 2])
        with self.assertRaises(ValueError):
            MODULE.positions_dans_valides(valides, np.array([2]))


class TestGrilleKMeans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, _ = make_blobs(n_samples=180, centers=3, n_features=5, cluster_std=0.45, random_state=42)
        cls.x, cls.valides = MODULE.normaliser_vecteurs(x)
        cls.echantillon = np.arange(120)

    def test_reproductibilite_et_tailles(self):
        a = MODULE.evaluer_grille_k(
            self.x, self.valides, self.echantillon, k_valeurs=(2, 3), graines=(42, 43), n_init=5
        )
        b = MODULE.evaluer_grille_k(
            self.x, self.valides, self.echantillon, k_valeurs=(2, 3), graines=(42, 43), n_init=5
        )
        colonnes = [c for c in a.metriques.columns if c != "Durée (s)"]
        pd.testing.assert_frame_equal(a.metriques[colonnes], b.metriques[colonnes])
        for k in (2, 3):
            np.testing.assert_array_equal(a.affectations[k], b.affectations[k])
            self.assertEqual(len(a.affectations[k]), int(self.valides.sum()))
            self.assertEqual(np.bincount(a.affectations[k], minlength=k).sum(), int(self.valides.sum()))

    def test_metriques_valides_et_stabilite(self):
        resultat = MODULE.evaluer_grille_k(
            self.x, self.valides, self.echantillon, k_valeurs=(2, 3), graines=(42, 43, 44), n_init=5
        )
        self.assertTrue(resultat.metriques["Silhouette train"].between(-1, 1).all())
        self.assertTrue((resultat.metriques["Davies-Bouldin"] >= 0).all())
        self.assertTrue((resultat.metriques["Calinski-Harabasz"] >= 0).all())
        self.assertTrue(resultat.metriques["Stabilité ARI moyenne"].between(-1, 1).all())
        self.assertTrue((resultat.metriques["Cluster minimum"] > 0).all())

    def test_aucun_label_accepte_par_selection(self):
        self.assertNotIn("label", inspect.signature(MODULE.evaluer_grille_k).parameters)
        self.assertNotIn("label", inspect.signature(MODULE.selectionner_k).parameters)

    def test_selection_silhouette_stabilite_parcimonie(self):
        table = pd.DataFrame([
            {"k": 2, "Silhouette train": 0.500, "Stabilité ARI moyenne": 0.95, "Cluster minimum (%)": 20},
            {"k": 3, "Silhouette train": 0.504, "Stabilité ARI moyenne": 0.90, "Cluster minimum (%)": 15},
            {"k": 4, "Silhouette train": 0.480, "Stabilité ARI moyenne": 1.00, "Cluster minimum (%)": 10},
        ])
        self.assertEqual(MODULE.selectionner_k(table, tolerance=0.005), 2)
        self.assertEqual(MODULE.selectionner_k(table, tolerance=0.001), 3)

    def test_stabilite_identique_vaut_un(self):
        a = np.array([0, 0, 1, 1])
        moyenne, minimum = MODULE.stabilite_ari([a, a.copy(), a.copy()])
        self.assertAlmostEqual(moyenne, 1.0)
        self.assertAlmostEqual(minimum, 1.0)


class TestEvaluationExterne(unittest.TestCase):
    def test_evaluation_et_distribution(self):
        x_train, y_train = make_blobs(n_samples=120, centers=2, n_features=4, random_state=42)
        x_test, y_test = make_blobs(n_samples=50, centers=2, n_features=4, random_state=43)
        x_train, val_train = MODULE.normaliser_vecteurs(x_train)
        x_test, val_test = MODULE.normaliser_vecteurs(x_test)
        modele = KMeans(n_clusters=2, n_init=5, random_state=42).fit(x_train[val_train])
        metriques, table, affectations, indices = MODULE.evaluer_sur_test(
            modele, x_test, val_test, y_test, np.arange(40)
        )
        self.assertEqual(metriques["Documents test valides"], 50)
        self.assertEqual(table["Total"].sum(), 50)
        self.assertEqual(len(affectations), len(indices))
        self.assertTrue(-1 <= metriques["ARI externe"] <= 1)
        self.assertTrue(0 <= metriques["NMI externe"] <= 1)
        self.assertTrue(-1 <= metriques["Silhouette test"] <= 1)

    def test_ari_nmi_invariants_a_la_permutation(self):
        vrai = np.array([0, 0, 1, 1, 0, 1])
        clusters = np.array([0, 0, 1, 1, 0, 1])
        permutes = 1 - clusters
        self.assertAlmostEqual(adjusted_rand_score(vrai, clusters), adjusted_rand_score(vrai, permutes))
        self.assertAlmostEqual(
            normalized_mutual_info_score(vrai, clusters),
            normalized_mutual_info_score(vrai, permutes),
        )


class TestTermesEtConfidentialite(unittest.TestCase):
    def test_filtre_termes(self):
        self.assertTrue(MODULE.terme_autorise("music"))
        self.assertFalse(MODULE.terme_autorise("httpname"))
        self.assertFalse(MODULE.terme_autorise("ab"))
        self.assertFalse(MODULE.terme_autorise("name_123"))

    def test_termes_tfidf_respectent_min_df(self):
        x = sparse.csr_matrix([
            [1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 0, 0],
        ], dtype=float)
        termes = np.array(["common", "rare", "topic"])
        table = MODULE.termes_tfidf_par_cluster(
            x, termes, np.arange(4), np.array([0, 0, 1, 1]), min_df=2, top_n=3
        )
        texte = " ".join(table["Termes agrégés (df ≥ 20)"])
        self.assertIn("common", texte)
        self.assertNotIn("rare", texte)
        self.assertNotIn("topic", texte)

    def test_source_ne_sauvegarde_aucun_nouveau_modele(self):
        source = (SRC / "07_kmeans_clustering.py").read_text(encoding="utf-8")
        self.assertNotIn("joblib.dump", source)
        self.assertNotIn(".save(", source)
        self.assertNotIn("text_original", source)
        self.assertNotIn("id_origine", source)

    def test_integrite_des_artefacts_locaux(self):
        chemins = sorted(p for p in MODULE.DOSSIER_MODELES.iterdir() if p.is_file())
        avant = [sha256(p) for p in chemins]
        similarite = MODULE.module_similarite()
        similarite.charger_artefacts()
        apres = [sha256(p) for p in chemins]
        self.assertEqual(avant, apres)
        self.assertGreaterEqual(len(chemins), 3)


if __name__ == "__main__":
    unittest.main()
