"""Tests unitaires de P3.1, uniquement sur données contrôlées ou fictives."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

RACINE = Path(__file__).resolve().parent.parent
SRC = RACINE / "src"
sys.path.insert(0, str(SRC))
SPEC = importlib.util.spec_from_file_location("text_similarity_p31", SRC / "06_text_similarity.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def sha256(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


class TestCosinusControle(unittest.TestCase):
    def test_identique_orthogonal_oppose(self):
        x = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        matrice, valides = MODULE.matrice_cosinus_securisee(x)
        self.assertTrue(valides.all())
        self.assertAlmostEqual(matrice[0, 0], 1.0)
        self.assertAlmostEqual(matrice[0, 1], 0.0)
        self.assertAlmostEqual(matrice[0, 2], -1.0)

    def test_symetrie_et_bornes(self):
        x = np.array([[1.0, 2.0], [3.0, -4.0], [0.5, 0.25]])
        matrice, _ = MODULE.matrice_cosinus_securisee(x)
        np.testing.assert_allclose(matrice, matrice.T, atol=1e-12)
        self.assertTrue(np.nanmin(matrice) >= -1.0)
        self.assertTrue(np.nanmax(matrice) <= 1.0)

    def test_vecteur_nul_signale_non_calculable(self):
        x = np.array([[1.0, 0.0], [0.0, 0.0]])
        matrice, valides = MODULE.matrice_cosinus_securisee(x)
        np.testing.assert_array_equal(valides, [True, False])
        self.assertTrue(np.isnan(matrice[1]).all())
        self.assertTrue(np.isnan(matrice[:, 1]).all())

    def test_equivalence_dense_creux(self):
        dense = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [2.0, 0.0, 1.0]])
        creux = sparse.csr_matrix(dense)
        sim_dense, valid_dense = MODULE.matrice_cosinus_securisee(dense)
        sim_creux, valid_creux = MODULE.matrice_cosinus_securisee(creux)
        np.testing.assert_array_equal(valid_dense, valid_creux)
        np.testing.assert_allclose(sim_dense, sim_creux, atol=1e-12)


class TestTopKParBlocs(unittest.TestCase):
    def setUp(self):
        self.references = np.array([
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
            [-1.0, 0.0],
        ])
        self.requetes = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    def test_equivalence_direct_et_par_blocs(self):
        resultat = MODULE.calculer_topk_par_blocs(self.requetes, self.references, top_k=3, taille_bloc=1)
        direct = cosine_similarity(self.requetes, self.references)
        for i in range(len(self.requetes)):
            ordre = np.lexsort((np.arange(len(self.references)), -direct[i]))[:3]
            np.testing.assert_array_equal(resultat.indices[i], ordre)
            np.testing.assert_allclose(resultat.scores[i], direct[i, ordre], atol=1e-12)

    def test_dense_et_creux_donnent_les_memes_voisins(self):
        dense = MODULE.calculer_topk_par_blocs(self.requetes, self.references, top_k=3, taille_bloc=2)
        creux = MODULE.calculer_topk_par_blocs(
            sparse.csr_matrix(self.requetes), sparse.csr_matrix(self.references), top_k=3, taille_bloc=2
        )
        np.testing.assert_array_equal(dense.indices, creux.indices)
        np.testing.assert_allclose(dense.scores, creux.scores, atol=1e-12)

    def test_egalites_departagees_par_indice(self):
        refs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        req = np.array([[1.0, 0.0]])
        resultat = MODULE.calculer_topk_par_blocs(req, refs, top_k=2)
        np.testing.assert_array_equal(resultat.indices[0], [0, 1])

    def test_topk_superieur_aux_references_valides(self):
        refs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        req = np.array([[1.0, 1.0]])
        resultat = MODULE.calculer_topk_par_blocs(req, refs, top_k=10)
        self.assertEqual(resultat.k_effectif, 2)
        self.assertEqual(resultat.indices.shape, (1, 2))

    def test_banque_sans_reference_valide(self):
        refs = np.zeros((3, 2))
        req = np.array([[1.0, 0.0], [0.0, 0.0]])
        resultat = MODULE.calculer_topk_par_blocs(req, refs, top_k=5)
        self.assertEqual(resultat.k_effectif, 0)
        self.assertEqual(resultat.indices.shape, (2, 0))
        self.assertFalse(resultat.references_valides.any())

    def test_requete_nulle_sans_score(self):
        refs = np.eye(2)
        req = np.array([[0.0, 0.0], [1.0, 0.0]])
        resultat = MODULE.calculer_topk_par_blocs(req, refs, top_k=1)
        self.assertTrue(np.isnan(resultat.scores[0, 0]))
        self.assertEqual(resultat.indices[0, 0], -1)
        self.assertTrue(np.isfinite(resultat.scores[1, 0]))


class TestEchantillonnageEtControles(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "id_origine": np.arange(100),
            "label": np.repeat([0, 1], 50),
            "text_clean": [f"fiction token {i}" for i in range(100)],
        })

    def test_echantillonnage_reproductible_et_stratifie(self):
        a = MODULE.echantillonner_stratifie(self.df, 20, seed=42)
        b = MODULE.echantillonner_stratifie(self.df, 20, seed=42)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a["label"].value_counts().to_dict(), {0: 10, 1: 10})

    def test_taille_invalide_refusee(self):
        with self.assertRaises(ValueError):
            MODULE.echantillonner_stratifie(self.df, 101)
        with self.assertRaises(ValueError):
            MODULE.verifier_tailles(0, 10)
        with self.assertRaises(ValueError):
            MODULE.verifier_tailles(MODULE.MAX_REFERENCES + 1, 10)

    def test_split_valide_et_disjoint(self):
        train = pd.DataFrame({"id_origine": [1, 2], "label": [0, 1]})
        test = pd.DataFrame({"id_origine": [3], "label": [0]})
        MODULE.verifier_split(train, test, {"train": [1, 2], "test": [3]})

    def test_split_incoherent_refuse(self):
        train = pd.DataFrame({"id_origine": [1, 2], "label": [0, 1]})
        test = pd.DataFrame({"id_origine": [3], "label": [0]})
        with self.assertRaises(ValueError):
            MODULE.verifier_split(train, test, {"train": [2, 1], "test": [3]})

    def test_sous_ensemble_commun(self):
        q, r = MODULE.sous_ensemble_commun(
            np.array([True, True, False]), np.array([True, False, True]),
            np.array([True, False]), np.array([True, True]),
        )
        np.testing.assert_array_equal(q, [True, False, False])
        np.testing.assert_array_equal(r, [True, False])


class TestAgregats(unittest.TestCase):
    def _resultat(self):
        return MODULE.ResultatVoisins(
            indices=np.array([[0, 1], [1, 2], [-1, -1]]),
            scores=np.array([[0.9, 0.8], [0.7, 0.6], [np.nan, np.nan]]),
            requetes_valides=np.array([True, True, False]),
            references_valides=np.array([True, True, True]),
            k_effectif=2,
        )

    def test_agregats_reproductibles_et_reference_simple(self):
        labels_q = np.array([0, 1, 1])
        labels_r = np.array([0, 1, 1])
        a = MODULE.calculer_agregats(self._resultat(), labels_q, labels_r)
        b = MODULE.calculer_agregats(self._resultat(), labels_q, labels_r)
        self.assertEqual(a, b)
        self.assertEqual(a["requêtes utilisées"], 2)
        self.assertEqual(a["comparaisons de labels"], 4)
        self.assertAlmostEqual(a["top-1 moyen"], 0.8)
        self.assertAlmostEqual(a["même label top-1 (%)"], 100.0)
        self.assertAlmostEqual(a["référence aléatoire (%)"], 50.0)

    def test_agregats_banque_invalide(self):
        resultat = MODULE.ResultatVoisins(
            indices=np.empty((2, 0), dtype=int), scores=np.empty((2, 0)),
            requetes_valides=np.array([True, False]), references_valides=np.array([False, False]),
            k_effectif=0,
        )
        valeurs = MODULE.calculer_agregats(resultat, np.array([0, 1]), np.array([0, 1]))
        self.assertEqual(valeurs["requêtes utilisées"], 0)
        self.assertTrue(np.isnan(valeurs["top-1 moyen"]))

    def test_accord_voisinage_defini(self):
        a = self._resultat()
        b = MODULE.ResultatVoisins(
            indices=np.array([[0, 2], [2, 1], [-1, -1]]),
            scores=np.array([[0.95, 0.5], [0.8, 0.7], [np.nan, np.nan]]),
            requetes_valides=a.requetes_valides,
            references_valides=a.references_valides,
            k_effectif=2,
        )
        accord = MODULE.accord_voisinage(a, b)
        self.assertEqual(accord["requêtes communes"], 2)
        self.assertAlmostEqual(accord["accord top-1 (%)"], 50.0)
        self.assertAlmostEqual(accord["Jaccard@k moyen"], 2 / 3)


class TestArtefactsEtConfidentialite(unittest.TestCase):
    def test_chargement_ne_modifie_pas_les_artefacts(self):
        chemins = sorted(p for p in MODULE.DOSSIER_MODELES.iterdir() if p.is_file())
        self.assertGreaterEqual(len(chemins), len(MODULE.ARTEFACTS_REQUIS))
        avant = [sha256(p) for p in chemins]
        tfidf, w2v, split_ids, _ = MODULE.charger_artefacts()
        apres = [sha256(p) for p in chemins]
        self.assertEqual(avant, apres)
        self.assertTrue(hasattr(tfidf, "transform"))
        self.assertEqual(w2v.vector_size, 100)
        self.assertEqual(set(split_ids), {"train", "test"})

    def test_tfidf_reste_creux_et_aucun_apprentissage(self):
        tfidf, _, _, _ = MODULE.charger_artefacts()
        matrice = tfidf.transform(["calm walk plan", "qzxvplm brontaf"])
        self.assertTrue(sparse.issparse(matrice))
        source = (SRC / "06_text_similarity.py").read_text(encoding="utf-8")
        self.assertNotIn(".fit(", source)
        self.assertNotIn(".fit_transform(", source)

    def test_exemples_fictifs_non_personnels_et_non_medicaux(self):
        textes = " ".join(texte.lower() for _, texte in MODULE.EXEMPLES_FICTIFS)
        for terme in ["diagnosis", "therapy", "medication", "suicide", "depression", "anxiety"]:
            self.assertNotIn(terme, textes)


if __name__ == "__main__":
    unittest.main()
