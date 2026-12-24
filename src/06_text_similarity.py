"""Tâche 7 : similarité cosinus de documents avec TF-IDF et Word2Vec.

Le script réutilise exclusivement les artefacts entraînés par `03_vectorization.py` :
`tfidf_vectorizer.joblib`, `word2vec.model` et `split_ids.joblib`. Il n'ajuste aucun
modèle et ne publie ni texte réel, ni identifiant, ni liste de voisins du corpus.

Entrées : outputs/data_preprocessed.csv, outputs/models/*
Sorties : outputs/reports/06_similarite_textuelle.md
          outputs/figures/06_matrice_similarite_fictive.png
          outputs/figures/06_distribution_similarites.png
          outputs/figures/06_comparaison_tfidf_word2vec.png
"""
from __future__ import annotations

import hashlib
import importlib
import io
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from utils import (
    CHEMIN_PRETRAITE,
    DOSSIER_MODELES,
    GARDE_FOU_ETHIQUE,
    RACINE,
    SEED,
    assurer_ressources_nltk,
    charger_corpus_pretraite,
    creer_dossiers,
    ecrire_rapport,
    matrice_word2vec,
    obtenir_logger,
    sauvegarder_figure,
    separer_train_test,
    tableau_markdown,
    tokens_depuis_chaine,
)

log = obtenir_logger("06_similarite")

NB_REFERENCES = 2_000
NB_REQUETES = 500
TOP_K = 5
TAILLE_BLOC = 64
TOLERANCE_NORME = 1e-12
MAX_REFERENCES = 5_000
MAX_REQUETES = 2_000
MAX_PAIRES = 5_000_000

ARTEFACTS_REQUIS = {
    "tfidf": "tfidf_vectorizer.joblib",
    "word2vec": "word2vec.model",
    "split": "split_ids.joblib",
}

# Exemples non personnels, non médicaux et entièrement fictifs.
EXEMPLES_FICTIFS = [
    ("A", "The student plans a quiet walk in the park after class."),
    ("B", "After class, the student plans a calm walk through the park."),
    ("C", "A learner schedules a peaceful outdoor stroll when lessons end."),
    ("D", "A small robot sorts blue blocks on a factory table."),
    ("E", "The student does not plan a quiet walk in the park after class."),
    ("F", ""),
    ("G", "qzxvplm brontaf glimbrax"),
]

PAIRES_FICTIVES = [
    ("Proximité lexicale", "A", "B"),
    ("Paraphrase", "A", "C"),
    ("Sans rapport", "A", "D"),
    ("Effet de la négation", "A", "E"),
    ("Texte vide", "A", "F"),
    ("Hors vocabulaire", "A", "G"),
]


@dataclass(frozen=True)
class ResultatVoisins:
    """Top-k local : aucune donnée textuelle ni aucun identifiant n'est conservé."""

    indices: np.ndarray
    scores: np.ndarray
    requetes_valides: np.ndarray
    references_valides: np.ndarray
    k_effectif: int


def empreinte_sha256(chemin: Path) -> str:
    """Calcule l'empreinte d'un artefact local."""
    hachage = hashlib.sha256()
    with chemin.open("rb") as flux:
        for bloc in iter(lambda: flux.read(1024 * 1024), b""):
            hachage.update(bloc)
    return hachage.hexdigest()


def verifier_tailles(nb_references: int, nb_requetes: int) -> None:
    """Refuse les tailles invalides ou susceptibles d'allouer une grande matrice."""
    if nb_references <= 0 or nb_requetes <= 0:
        raise ValueError("Les tailles d'échantillon doivent être strictement positives.")
    if nb_references > MAX_REFERENCES or nb_requetes > MAX_REQUETES:
        raise ValueError(
            f"Tailles excessives : maximum {MAX_REFERENCES} références et {MAX_REQUETES} requêtes."
        )
    if nb_references * nb_requetes > MAX_PAIRES:
        raise ValueError(f"Nombre de paires excessif : maximum {MAX_PAIRES:,}.")


def echantillonner_stratifie(df: pd.DataFrame, taille: int, seed: int = SEED) -> pd.DataFrame:
    """Retourne un échantillon stratifié, ordonné de façon déterministe."""
    if "label" not in df.columns:
        raise ValueError("La colonne 'label' est requise pour l'échantillonnage stratifié.")
    if taille <= 0 or taille > len(df):
        raise ValueError(f"Taille {taille} invalide pour un ensemble de {len(df)} lignes.")
    if taille == len(df):
        return df.copy().reset_index(drop=True)
    indices, _ = train_test_split(
        np.arange(len(df)),
        train_size=taille,
        stratify=df["label"].to_numpy(),
        random_state=seed,
    )
    return df.iloc[indices].reset_index(drop=True)


def masque_vecteurs_valides(matrice, tolerance: float = TOLERANCE_NORME) -> np.ndarray:
    """Détecte les lignes de norme L2 non nulle, creuses ou denses."""
    if matrice.ndim != 2:
        raise ValueError("Une matrice à deux dimensions est attendue.")
    if sparse.issparse(matrice):
        normes_carrees = np.asarray(matrice.multiply(matrice).sum(axis=1)).ravel()
    else:
        tableau = np.asarray(matrice)
        normes_carrees = np.einsum("ij,ij->i", tableau, tableau)
    return normes_carrees > tolerance**2


def matrice_cosinus_securisee(matrice) -> tuple[np.ndarray, np.ndarray]:
    """Calcule une matrice carrée, avec NaN pour toute ligne de vecteur nul."""
    valides = masque_vecteurs_valides(matrice)
    resultat = np.full((matrice.shape[0], matrice.shape[0]), np.nan, dtype=np.float64)
    indices = np.flatnonzero(valides)
    if len(indices):
        sous_matrice = matrice[indices]
        valeurs = cosine_similarity(sous_matrice, sous_matrice)
        resultat[np.ix_(indices, indices)] = np.clip(valeurs, -1.0, 1.0)
    return resultat, valides


def calculer_topk_par_blocs(
    requetes,
    references,
    top_k: int = TOP_K,
    taille_bloc: int = TAILLE_BLOC,
) -> ResultatVoisins:
    """Calcule les top-k cosinus sans matérialiser toutes les paires à la fois.

    En cas d'égalité exacte, le plus petit indice de référence est choisi en premier.
    Un vecteur nul ne reçoit aucun score valide.
    """
    if requetes.ndim != 2 or references.ndim != 2:
        raise ValueError("Les requêtes et références doivent être des matrices 2D.")
    if requetes.shape[1] != references.shape[1]:
        raise ValueError("Les requêtes et références doivent avoir la même dimension.")
    if top_k <= 0 or taille_bloc <= 0:
        raise ValueError("top_k et taille_bloc doivent être strictement positifs.")

    valides_q = masque_vecteurs_valides(requetes)
    valides_r = masque_vecteurs_valides(references)
    indices_r = np.flatnonzero(valides_r)
    k_effectif = min(top_k, len(indices_r))
    indices = np.full((requetes.shape[0], k_effectif), -1, dtype=np.int64)
    scores = np.full((requetes.shape[0], k_effectif), np.nan, dtype=np.float64)

    if k_effectif == 0 or not valides_q.any():
        return ResultatVoisins(indices, scores, valides_q, valides_r, k_effectif)

    references_valides = references[indices_r]
    for debut in range(0, requetes.shape[0], taille_bloc):
        fin = min(debut + taille_bloc, requetes.shape[0])
        indices_bloc = np.arange(debut, fin)
        indices_q = indices_bloc[valides_q[debut:fin]]
        if len(indices_q) == 0:
            continue
        similarites = cosine_similarity(requetes[indices_q], references_valides)
        similarites = np.clip(similarites, -1.0, 1.0)
        for ligne, indice_q in enumerate(indices_q):
            # lexsort utilise la dernière clé comme clé primaire : score décroissant,
            # puis indice original croissant pour départager les égalités.
            ordre = np.lexsort((indices_r, -similarites[ligne]))[:k_effectif]
            indices[indice_q] = indices_r[ordre]
            scores[indice_q] = similarites[ligne, ordre]

    return ResultatVoisins(indices, scores, valides_q, valides_r, k_effectif)


def sous_ensemble_commun(
    valides_q_a: np.ndarray,
    valides_q_b: np.ndarray,
    valides_r_a: np.ndarray,
    valides_r_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Retourne les masques des requêtes et références valides dans les deux espaces."""
    if valides_q_a.shape != valides_q_b.shape or valides_r_a.shape != valides_r_b.shape:
        raise ValueError("Les masques comparés doivent avoir les mêmes formes.")
    return valides_q_a & valides_q_b, valides_r_a & valides_r_b


def calculer_agregats(
    resultat: ResultatVoisins,
    labels_requetes: np.ndarray,
    labels_references: np.ndarray,
) -> dict[str, float | int]:
    """Agrège les scores et l'accord de label sans exposer de voisin individuel."""
    if len(labels_requetes) != len(resultat.requetes_valides):
        raise ValueError("Nombre de labels de requêtes incohérent.")
    if len(labels_references) != len(resultat.references_valides):
        raise ValueError("Nombre de labels de références incohérent.")

    lignes = np.flatnonzero(
        resultat.requetes_valides
        & (np.isfinite(resultat.scores[:, 0]) if resultat.k_effectif else False)
    )
    nb_requetes_utilisees = len(lignes)
    nb_refs_valides = int(resultat.references_valides.sum())
    base = {
        "requêtes totales": len(labels_requetes),
        "requêtes valides": int(resultat.requetes_valides.sum()),
        "références totales": len(labels_references),
        "références valides": nb_refs_valides,
        "k effectif": resultat.k_effectif,
        "requêtes utilisées": nb_requetes_utilisees,
        "comparaisons de labels": 0,
    }
    if nb_requetes_utilisees == 0 or resultat.k_effectif == 0:
        return {
            **base,
            "top-1 moyen": np.nan,
            "top-1 médian": np.nan,
            "top-1 P05": np.nan,
            "top-1 P95": np.nan,
            "moyenne top-k": np.nan,
            "même label top-1 (%)": np.nan,
            "même label top-k (%)": np.nan,
            "référence aléatoire (%)": np.nan,
        }

    scores = resultat.scores[lignes]
    indices = resultat.indices[lignes]
    top1 = scores[:, 0]
    labels_q = labels_requetes[lignes]
    labels_voisins = labels_references[indices]
    meme_label = labels_voisins == labels_q[:, None]

    labels_refs_valides = labels_references[resultat.references_valides]
    classes, comptes = np.unique(labels_refs_valides, return_counts=True)
    frequences = {classe: compte / len(labels_refs_valides) for classe, compte in zip(classes, comptes)}
    reference_aleatoire = float(np.mean([frequences.get(label, 0.0) for label in labels_q]))

    return {
        **base,
        "comparaisons de labels": int(meme_label.size),
        "top-1 moyen": float(np.mean(top1)),
        "top-1 médian": float(np.median(top1)),
        "top-1 P05": float(np.quantile(top1, 0.05)),
        "top-1 P95": float(np.quantile(top1, 0.95)),
        "moyenne top-k": float(np.mean(scores)),
        "même label top-1 (%)": float(100 * np.mean(meme_label[:, 0])),
        "même label top-k (%)": float(100 * np.mean(meme_label)),
        "référence aléatoire (%)": float(100 * reference_aleatoire),
    }


def accord_voisinage(resultat_a: ResultatVoisins, resultat_b: ResultatVoisins) -> dict[str, float | int]:
    """Compare deux voisinages définis sur les mêmes requêtes et références.

    L'accord top-1 est la part de requêtes dont le premier indice est identique.
    Jaccard@k est la moyenne de |A∩B|/|A∪B| entre les ensembles de k voisins.
    """
    if resultat_a.indices.shape != resultat_b.indices.shape:
        raise ValueError("Les deux résultats doivent avoir les mêmes formes.")
    lignes = np.flatnonzero(
        np.isfinite(resultat_a.scores[:, 0]) & np.isfinite(resultat_b.scores[:, 0])
    ) if resultat_a.k_effectif and resultat_b.k_effectif else np.array([], dtype=int)
    if len(lignes) == 0:
        return {"requêtes communes": 0, "accord top-1 (%)": np.nan, "Jaccard@k moyen": np.nan}
    accord_top1 = np.mean(resultat_a.indices[lignes, 0] == resultat_b.indices[lignes, 0])
    jaccards = []
    for ligne in lignes:
        a = set(resultat_a.indices[ligne].tolist())
        b = set(resultat_b.indices[ligne].tolist())
        union = a | b
        jaccards.append(len(a & b) / len(union) if union else np.nan)
    return {
        "requêtes communes": len(lignes),
        "accord top-1 (%)": float(100 * accord_top1),
        "Jaccard@k moyen": float(np.nanmean(jaccards)),
    }


def charger_artefacts(dossier: Path = DOSSIER_MODELES):
    """Charge uniquement les trois artefacts locaux attendus du pipeline."""
    chemins = {nom: dossier / fichier for nom, fichier in ARTEFACTS_REQUIS.items()}
    manquants = [str(p) for p in chemins.values() if not p.is_file()]
    if manquants:
        raise FileNotFoundError("Artefacts locaux manquants : " + ", ".join(manquants))
    tfidf = joblib.load(chemins["tfidf"])
    w2v = Word2Vec.load(str(chemins["word2vec"]))
    split_ids = joblib.load(chemins["split"])
    if not hasattr(tfidf, "transform") or not hasattr(tfidf, "vocabulary_"):
        raise TypeError("Le fichier TF-IDF ne contient pas le vectoriseur attendu.")
    if not isinstance(split_ids, dict) or set(split_ids) != {"train", "test"}:
        raise TypeError("split_ids.joblib doit contenir exactement les clés train et test.")
    return tfidf, w2v, split_ids, chemins


def charger_corpus_pour_similarite() -> tuple[pd.DataFrame, bool]:
    """Charge le corpus prétraité ou le régénère dans un répertoire privé temporaire.

    Le fichier temporaire est supprimé à la sortie de la fonction. La valeur booléenne
    indique si cette régénération temporaire a été nécessaire.
    """
    if CHEMIN_PRETRAITE.is_file():
        return charger_corpus_pretraite(), False

    log.info("Corpus prétraité absent : régénération dans un espace temporaire privé.")
    module_pre = importlib.import_module("02_preprocessing")
    chemin_original = module_pre.CHEMIN_PRETRAITE
    with tempfile.TemporaryDirectory(prefix="wta_preprocessed_") as dossier_temporaire:
        chemin_temporaire = Path(dossier_temporaire) / "data_preprocessed.csv"
        module_pre.CHEMIN_PRETRAITE = chemin_temporaire
        try:
            module_pre.main()
            if not chemin_temporaire.is_file():
                raise RuntimeError("Le prétraitement temporaire n'a pas produit le fichier attendu.")
            df = pd.read_csv(chemin_temporaire, keep_default_na=False)
        finally:
            module_pre.CHEMIN_PRETRAITE = chemin_original
    log.info("Corpus prétraité temporaire chargé puis supprimé.")
    return df, True


def verifier_split(train_df: pd.DataFrame, test_df: pd.DataFrame, split_ids: dict) -> None:
    """Vérifie l'ordre, les longueurs, l'unicité et la disjonction du split."""
    ids_train = train_df["id_origine"].tolist()
    ids_test = test_df["id_origine"].tolist()
    if ids_train != split_ids["train"] or ids_test != split_ids["test"]:
        raise ValueError("Le corpus prétraité ne correspond pas au split ayant produit les artefacts.")
    if len(ids_train) != len(set(ids_train)) or len(ids_test) != len(set(ids_test)):
        raise ValueError("Le split contient des identifiants dupliqués.")
    if set(ids_train) & set(ids_test):
        raise ValueError("La banque train et les requêtes test partagent des documents.")


def executer_tests_unitaires() -> tuple[int, float]:
    """Exécute la suite P3.1 et retourne son nombre de tests et sa durée."""
    commande = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(RACINE / "tests"),
        "-p",
        "test_text_similarity.py",
        "-v",
    ]
    debut = time.perf_counter()
    resultat = subprocess.run(commande, cwd=RACINE, capture_output=True, text=True)
    duree = time.perf_counter() - debut
    sortie = resultat.stdout + resultat.stderr
    correspondance = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", sortie)
    nb_tests = int(correspondance.group(1)) if correspondance else 0
    if resultat.returncode != 0:
        raise RuntimeError("Échec des tests unitaires P3.1. Exécuter la commande unittest pour le détail.")
    return nb_tests, duree


def _formater_score(valeur: float) -> str:
    return "non calculable" if not np.isfinite(valeur) else f"{valeur:.4f}"


def _sous_matrice(matrice, masque: np.ndarray):
    return matrice[np.flatnonzero(masque)]


def _matrice_fictive(pretraiteur, tfidf, w2v):
    textes = [texte for _, texte in EXEMPLES_FICTIFS]
    tokens = [pretraiteur.transformer(texte) for texte in textes]
    propres = [" ".join(liste) for liste in tokens]
    x_tfidf = tfidf.transform(propres)
    x_w2v, _ = matrice_word2vec(tokens, w2v.wv, w2v.vector_size)
    sim_tfidf, valides_tfidf = matrice_cosinus_securisee(x_tfidf)
    sim_w2v, valides_w2v = matrice_cosinus_securisee(x_w2v)
    return propres, sim_tfidf, sim_w2v, valides_tfidf, valides_w2v


def _figure_matrices_fictives(sim_tfidf: np.ndarray, sim_w2v: np.ndarray) -> None:
    etiquettes = [code for code, _ in EXEMPLES_FICTIFS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, matrice, titre in zip(axes, [sim_tfidf, sim_w2v], ["TF-IDF", "Word2Vec"]):
        sns.heatmap(
            matrice,
            mask=np.isnan(matrice),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            square=True,
            xticklabels=etiquettes,
            yticklabels=etiquettes,
            ax=ax,
            cbar_kws={"label": "Similarité cosinus"},
        )
        ax.set_title(f"Phrases fictives — {titre}")
        ax.set_xlabel("Phrase fictive")
        ax.set_ylabel("Phrase fictive")
    fig.suptitle("Matrices de similarité sur des phrases entièrement fictives")
    fig.tight_layout()
    sauvegarder_figure(fig, "06_matrice_similarite_fictive.png")


def _figure_distributions(top1_tfidf: np.ndarray, top1_w2v: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bornes = np.linspace(-1, 1, 41)
    ax.hist(top1_tfidf, bins=bornes, alpha=0.65, label="TF-IDF", color="#2a9d8f")
    ax.hist(top1_w2v, bins=bornes, alpha=0.55, label="Word2Vec", color="#e76f51")
    ax.set(xlabel="Meilleur score cosinus", ylabel="Nombre de requêtes",
           title="Distribution des meilleurs scores (agrégats du corpus)")
    ax.set_xlim(-1, 1)
    ax.legend()
    ax.grid(alpha=0.25)
    sauvegarder_figure(fig, "06_distribution_similarites.png")


def _figure_comparaison(scores_tfidf: np.ndarray, scores_w2v: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    hb = ax.hexbin(scores_tfidf, scores_w2v, gridsize=24, cmap="viridis", mincnt=1)
    minimum = float(min(scores_tfidf.min(), scores_w2v.min(), 0.0))
    maximum = float(max(scores_tfidf.max(), scores_w2v.max(), 1.0))
    ax.plot([minimum, maximum], [minimum, maximum], linestyle="--", color="black", linewidth=1,
            label="Scores égaux")
    ax.set(xlabel="Meilleur score TF-IDF", ylabel="Meilleur score Word2Vec",
           title="Comparaison appariée sur les requêtes communes")
    ax.set_xlim(minimum, maximum)
    ax.set_ylim(minimum, maximum)
    ax.legend()
    fig.colorbar(hb, ax=ax, label="Nombre de requêtes")
    ax.grid(alpha=0.2)
    sauvegarder_figure(fig, "06_comparaison_tfidf_word2vec.png")


def main() -> None:
    debut_total = time.perf_counter()
    creer_dossiers()
    verifier_tailles(NB_REFERENCES, NB_REQUETES)
    assurer_ressources_nltk(log)

    nb_tests, duree_tests = executer_tests_unitaires()
    log.info("Tests unitaires : %d réussis en %.2f s", nb_tests, duree_tests)

    empreintes_avant = {
        nom: empreinte_sha256(DOSSIER_MODELES / fichier) for nom, fichier in ARTEFACTS_REQUIS.items()
    }
    tfidf, w2v, split_ids, chemins = charger_artefacts()
    log.info("Artefacts locaux chargés sans réentraînement.")

    df, corpus_regenere_temporairement = charger_corpus_pour_similarite()
    train_df, test_df = separer_train_test(df)
    verifier_split(train_df, test_df, split_ids)
    log.info("Split vérifié : train = %d, test = %d", len(train_df), len(test_df))

    references = echantillonner_stratifie(train_df, NB_REFERENCES)
    requetes = echantillonner_stratifie(test_df, NB_REQUETES)
    if set(references["id_origine"]) & set(requetes["id_origine"]):
        raise RuntimeError("Fuite : les références et requêtes échantillonnées se chevauchent.")
    log.info("Échantillons stratifiés : %d références train, %d requêtes test", len(references), len(requetes))

    # Transformation seulement : aucun apprentissage n'est réalisé dans cette étape.
    x_ref_tfidf = tfidf.transform(references["text_clean"])
    x_req_tfidf = tfidf.transform(requetes["text_clean"])
    tokens_ref = tokens_depuis_chaine(references["text_clean"])
    tokens_req = tokens_depuis_chaine(requetes["text_clean"])
    x_ref_w2v, _ = matrice_word2vec(tokens_ref, w2v.wv, w2v.vector_size)
    x_req_w2v, _ = matrice_word2vec(tokens_req, w2v.wv, w2v.vector_size)

    resultat_tfidf = calculer_topk_par_blocs(x_req_tfidf, x_ref_tfidf)
    resultat_w2v = calculer_topk_par_blocs(x_req_w2v, x_ref_w2v)
    labels_q = requetes["label"].to_numpy()
    labels_r = references["label"].to_numpy()
    agregats_tfidf = calculer_agregats(resultat_tfidf, labels_q, labels_r)
    agregats_w2v = calculer_agregats(resultat_w2v, labels_q, labels_r)

    commun_q, commun_r = sous_ensemble_commun(
        resultat_tfidf.requetes_valides,
        resultat_w2v.requetes_valides,
        resultat_tfidf.references_valides,
        resultat_w2v.references_valides,
    )
    commun_tfidf = calculer_topk_par_blocs(
        _sous_matrice(x_req_tfidf, commun_q), _sous_matrice(x_ref_tfidf, commun_r)
    )
    commun_w2v = calculer_topk_par_blocs(
        _sous_matrice(x_req_w2v, commun_q), _sous_matrice(x_ref_w2v, commun_r)
    )
    labels_q_communs = labels_q[commun_q]
    labels_r_communs = labels_r[commun_r]
    agregats_communs_tfidf = calculer_agregats(commun_tfidf, labels_q_communs, labels_r_communs)
    agregats_communs_w2v = calculer_agregats(commun_w2v, labels_q_communs, labels_r_communs)
    accord = accord_voisinage(commun_tfidf, commun_w2v)

    module_pre = importlib.import_module("02_preprocessing")
    pretraiteur = module_pre.Pretraiteur()
    propres, sim_fictive_tfidf, sim_fictive_w2v, valides_fictifs_tfidf, valides_fictifs_w2v = \
        _matrice_fictive(pretraiteur, tfidf, w2v)

    _figure_matrices_fictives(sim_fictive_tfidf, sim_fictive_w2v)
    lignes_tfidf = np.flatnonzero(np.isfinite(resultat_tfidf.scores[:, 0]))
    lignes_w2v = np.flatnonzero(np.isfinite(resultat_w2v.scores[:, 0]))
    _figure_distributions(resultat_tfidf.scores[lignes_tfidf, 0], resultat_w2v.scores[lignes_w2v, 0])
    scores_communs_tfidf = commun_tfidf.scores[:, 0]
    scores_communs_w2v = commun_w2v.scores[:, 0]
    _figure_comparaison(scores_communs_tfidf, scores_communs_w2v)

    # Tableaux pour le rapport : uniquement exemples fictifs et résultats agrégés.
    table_exemples = pd.DataFrame({
        "Code": [code for code, _ in EXEMPLES_FICTIFS],
        "Phrase fictive": [texte if texte else "[chaîne vide]" for _, texte in EXEMPLES_FICTIFS],
        "Après prétraitement": [texte if texte else "[vide]" for texte in propres],
        "TF-IDF valide": valides_fictifs_tfidf,
        "Word2Vec valide": valides_fictifs_w2v,
    })
    index_code = {code: i for i, (code, _) in enumerate(EXEMPLES_FICTIFS)}
    lignes_paires = []
    for type_paire, code_a, code_b in PAIRES_FICTIVES:
        i, j = index_code[code_a], index_code[code_b]
        lignes_paires.append({
            "Relation testée": type_paire,
            "Paire": f"{code_a}–{code_b}",
            "TF-IDF": _formater_score(sim_fictive_tfidf[i, j]),
            "Word2Vec": _formater_score(sim_fictive_w2v[i, j]),
        })
    table_paires = pd.DataFrame(lignes_paires)

    couverture = pd.DataFrame([
        {
            "Représentation": "TF-IDF",
            "Références représentables": int(resultat_tfidf.references_valides.sum()),
            "Références nulles": int((~resultat_tfidf.references_valides).sum()),
            "Couverture références (%)": 100 * resultat_tfidf.references_valides.mean(),
            "Requêtes représentables": int(resultat_tfidf.requetes_valides.sum()),
            "Requêtes nulles": int((~resultat_tfidf.requetes_valides).sum()),
            "Couverture requêtes (%)": 100 * resultat_tfidf.requetes_valides.mean(),
        },
        {
            "Représentation": "Word2Vec",
            "Références représentables": int(resultat_w2v.references_valides.sum()),
            "Références nulles": int((~resultat_w2v.references_valides).sum()),
            "Couverture références (%)": 100 * resultat_w2v.references_valides.mean(),
            "Requêtes représentables": int(resultat_w2v.requetes_valides.sum()),
            "Requêtes nulles": int((~resultat_w2v.requetes_valides).sum()),
            "Couverture requêtes (%)": 100 * resultat_w2v.requetes_valides.mean(),
        },
    ])

    def ligne_agregats(nom: str, valeurs: dict) -> dict:
        return {"Représentation": nom, **valeurs}

    table_agregats = pd.DataFrame([
        ligne_agregats("TF-IDF", agregats_tfidf),
        ligne_agregats("Word2Vec", agregats_w2v),
    ])
    distribution_echantillons = pd.DataFrame([
        {
            "Ensemble": nom,
            "Classe 0": int((partie["label"] == 0).sum()),
            "Classe 1": int((partie["label"] == 1).sum()),
            "Total": len(partie),
        }
        for nom, partie in (("Références train", references), ("Requêtes test", requetes))
    ])
    correlation = float(np.corrcoef(scores_communs_tfidf, scores_communs_w2v)[0, 1]) \
        if len(scores_communs_tfidf) > 1 else np.nan
    table_commune = pd.DataFrame([
        {
            "Mesure": "Références valides communes",
            "TF-IDF": int(commun_r.sum()),
            "Word2Vec": int(commun_r.sum()),
        },
        {
            "Mesure": "Requêtes valides communes",
            "TF-IDF": int(commun_q.sum()),
            "Word2Vec": int(commun_q.sum()),
        },
        {
            "Mesure": "Top-1 moyen",
            "TF-IDF": agregats_communs_tfidf["top-1 moyen"],
            "Word2Vec": agregats_communs_w2v["top-1 moyen"],
        },
        {
            "Mesure": "Moyenne top-5",
            "TF-IDF": agregats_communs_tfidf["moyenne top-k"],
            "Word2Vec": agregats_communs_w2v["moyenne top-k"],
        },
        {
            "Mesure": "Même label top-1 (%)",
            "TF-IDF": agregats_communs_tfidf["même label top-1 (%)"],
            "Word2Vec": agregats_communs_w2v["même label top-1 (%)"],
        },
        {
            "Mesure": "Même label top-5 (%)",
            "TF-IDF": agregats_communs_tfidf["même label top-k (%)"],
            "Word2Vec": agregats_communs_w2v["même label top-k (%)"],
        },
    ])

    empreintes_apres = {nom: empreinte_sha256(chemin) for nom, chemin in chemins.items()}
    artefacts_inchanges = empreintes_avant == empreintes_apres
    if not artefacts_inchanges:
        raise RuntimeError("Un artefact existant a été modifié pendant l'expérience.")

    duree_totale = time.perf_counter() - debut_total
    meilleur_moyen = "TF-IDF" if agregats_communs_tfidf["top-1 moyen"] >= agregats_communs_w2v["top-1 moyen"] \
        else "Word2Vec"

    rapport = rf"""# Tâche P3.1 : similarité textuelle entre documents

{GARDE_FOU_ETHIQUE}

## 1. Objectif
Comparer la similarité cosinus de représentations **TF-IDF** et **Word2Vec** déjà entraînées par le pipeline.
Cette expérience mesure une proximité entre vecteurs textuels ; elle ne mesure ni une proximité entre personnes,
ni un état psychologique, ni une probabilité médicale.

## 2. Similarité cosinus
Pour deux vecteurs $x$ et $y$ :

$$\operatorname{{cos}}(x,y)=\frac{{x \cdot y}}{{\lVert x\rVert_2\,\lVert y\rVert_2}}$$

TF-IDF mesure surtout le recouvrement lexical pondéré. Word2Vec représente chaque document par la moyenne des
vecteurs de ses mots connus et peut rapprocher des formulations au vocabulaire différent. La moyenne Word2Vec
ignore cependant l'ordre des mots et peut diluer des termes importants. Un vecteur de norme nulle est déclaré
**non représentable** : aucun score ne lui est attribué.

## 3. Protocole reproductible
- Artefacts locaux rechargés : `tfidf_vectorizer.joblib`, `word2vec.model`, `split_ids.joblib`.
- Corpus prétraité : **{'régénéré dans un répertoire privé puis supprimé' if corpus_regenere_temporairement else 'fichier local existant rechargé'}**.
- Aucun appel à `fit` ou `fit_transform`, aucun réentraînement.
- Split vérifié par égalité ordonnée des identifiants : train = **{len(train_df)}**, test = **{len(test_df)}**.
- Banque : **{len(references)} documents train**, requêtes : **{len(requetes)} documents test**.
- Échantillonnage stratifié identique pour les deux représentations, `random_state={SEED}`.
- Chevauchement train/test : **0 document**.
- Calcul par blocs de {TAILLE_BLOC} requêtes ; matrice maximale d'un bloc : {TAILLE_BLOC} × {NB_REFERENCES}.
- `top_k={TOP_K}` ; égalités départagées par l'ordre déterministe des références.
- Aucun texte, identifiant ou voisin réel n'est exporté.

### Distribution des échantillons
{tableau_markdown(distribution_echantillons)}

## 4. Phrases fictives
{tableau_markdown(table_exemples)}

### Scores réellement mesurés
{tableau_markdown(table_paires)}

![Matrices fictives](../figures/06_matrice_similarite_fictive.png)

Les résultats peuvent être contre-intuitifs : ils reflètent les vocabulaires et géométries appris sur ce corpus.
Ils ne permettent pas d'affirmer qu'une représentation est systématiquement supérieure à l'autre.

## 5. Couverture du corpus échantillonné
{tableau_markdown(couverture, decimales=2)}

Les proportions sont calculées séparément sur {NB_REFERENCES} références et {NB_REQUETES} requêtes.
Les vecteurs nuls sont comptés mais exclus des scores moyens et des diagnostics de voisinage.

## 6. Résultats agrégés
{tableau_markdown(table_agregats, decimales=4)}

- Le **top-1** est le meilleur score parmi les références valides.
- La **moyenne top-k** agrège les {TOP_K} meilleurs scores par requête, lorsque des références valides existent.
- Le taux « même label » est calculé sur les voisins disponibles et comparé à une référence aléatoire qui tient
  compte de la distribution des labels dans la banque valide.
- Ce taux est un **diagnostic exploratoire non clinique**. Il ne prouve ni qualité sémantique, ni validité médicale.

![Distribution](../figures/06_distribution_similarites.png)

## 7. Comparaison appariée sur le sous-ensemble commun
{tableau_markdown(table_commune, decimales=4)}

- Corrélation de Pearson entre les meilleurs scores : **{correlation:.4f}** ({int(commun_q.sum())} requêtes).
- Accord top-1 : **{accord['accord top-1 (%)']:.2f} %**.
- Jaccard@{TOP_K} moyen : **{accord['Jaccard@k moyen']:.4f}**.

L'accord top-1 est la proportion de requêtes dont le premier voisin de référence est identique. Jaccard@{TOP_K}
est la moyenne de $|A\cap B|/|A\cup B|$ entre les ensembles de {TOP_K} voisins des deux représentations.
Les indices restent en mémoire et ne sont jamais publiés.

![Comparaison appariée](../figures/06_comparaison_tfidf_word2vec.png)

Sur cet échantillon, **{meilleur_moyen}** obtient le top-1 moyen le plus élevé. Il s'agit d'un résultat mesuré,
pas d'une preuve de supériorité générale. Les différences peuvent provenir du recouvrement lexical, de la moyenne
Word2Vec, des artefacts du corpus ou de l'échantillonnage.

## 8. Tests et intégrité
- Tests `unittest` exécutés automatiquement : **{nb_tests}**, tous réussis en **{duree_tests:.2f} s**.
- Calcul direct et par blocs comparés sur de petites matrices.
- Équivalence dense/creux, vecteurs nuls, égalités, top-k excessif et banque invalide testés.
- Sous-ensemble commun et reproductibilité des agrégats testés.
- Empreintes des trois artefacts avant/après : **{'inchangées' if artefacts_inchanges else 'modifiées'}**.
- Durée totale de cette exécution : **{duree_totale:.2f} s**.

## 9. Limites
1. La similarité dépend du prétraitement et du vocabulaire appris sur le train.
2. TF-IDF favorise le recouvrement lexical et représente mal certaines paraphrases.
3. La moyenne Word2Vec perd l'ordre, la structure et l'importance relative des mots.
4. Les meilleurs scores dépendent d'une banque échantillonnée de {NB_REFERENCES} documents.
5. Le taux de même label dépend de labels dont la signification officielle exacte reste non vérifiée.
6. Les labels et similarités peuvent refléter des différences de source ou des raccourcis lexicaux.
7. Aucun voisin réel n'est publié ; l'interprétation qualitative repose uniquement sur les phrases fictives.

## 10. Reproduction
Depuis la racine, avec `data/mental_health.csv` et les artefacts locaux déjà générés :

```bash
python -m unittest discover -s tests -p "test_text_similarity.py" -v
python src/06_text_similarity.py
```

Si `outputs/data_preprocessed.csv` est absent, le script le régénère dans un répertoire privé temporaire,
le charge en mémoire puis le supprime automatiquement. Le corpus brut et les artefacts restent locaux et ignorés par Git.
"""
    ecrire_rapport("06_similarite_textuelle.md", rapport)
    log.info(
        "Similarité terminée : %d références, %d requêtes, %d requêtes communes, %.2f s.",
        len(references), len(requetes), int(commun_q.sum()), duree_totale,
    )
    log.info("Aucun texte réel, identifiant ou voisin du corpus n'a été exporté.")


if __name__ == "__main__":
    main()
