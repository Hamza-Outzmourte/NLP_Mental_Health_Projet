"""P3.2 : classification non supervisée K-means avec TF-IDF et Word2Vec.

Le script recharge les représentations de Hamza sans réentraîner TF-IDF ou Word2Vec.
TruncatedSVD et K-means sont ajustés uniquement sur le train. Les sorties sont
strictement agrégées : aucun texte, identifiant, membre de cluster ou coordonnée
individuelle n'est exporté.

Sorties : outputs/reports/07_kmeans_clustering.md
          outputs/figures/07_selection_k.png
          outputs/figures/07_clusters_projection.png
          outputs/figures/07_profils_clusters.png
"""
from __future__ import annotations

import importlib
import itertools
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.corpus import wordnet
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from threadpoolctl import threadpool_limits

from utils import (
    DOSSIER_MODELES,
    GARDE_FOU_ETHIQUE,
    RACINE,
    SEED,
    creer_dossiers,
    ecrire_rapport,
    matrice_word2vec,
    obtenir_logger,
    sauvegarder_figure,
    separer_train_test,
    tableau_markdown,
    tokens_depuis_chaine,
)

log = obtenir_logger("07_kmeans")

K_VALEURS = (2, 3, 4, 5, 6)
DIMENSION_SVD = 100
NB_SILHOUETTE = 2_000
N_INIT = 20
GRAINES_STABILITE = (42, 43, 44)
TOLERANCE_SILHOUETTE = 0.005
MIN_DF_TERMES = 20
NB_TERMES = 8
TOLERANCE_NORME = 1e-12


@dataclass
class Representation:
    nom: str
    train: np.ndarray
    test: np.ndarray
    valides_train: np.ndarray
    valides_test: np.ndarray


@dataclass
class ResultatGrille:
    metriques: pd.DataFrame
    modeles: dict[int, KMeans]
    affectations: dict[int, np.ndarray]
    indices_valides: np.ndarray


def module_similarite():
    """Charge le module P3.1 dont le nom numérique interdit un import statique."""
    return importlib.import_module("06_text_similarity")


def normaliser_vecteurs(matrice, tolerance: float = TOLERANCE_NORME) -> tuple[np.ndarray, np.ndarray]:
    """Normalise les lignes valides et conserve des zéros explicites pour les autres."""
    tableau = np.asarray(matrice, dtype=np.float32)
    if tableau.ndim != 2:
        raise ValueError("Une matrice à deux dimensions est attendue.")
    normes = np.linalg.norm(tableau, axis=1)
    valides = normes > tolerance
    resultat = np.zeros_like(tableau, dtype=np.float32)
    resultat[valides] = tableau[valides] / normes[valides, None]
    return resultat, valides


def reduire_tfidf(
    x_train,
    x_test,
    n_components: int = DIMENSION_SVD,
    fabrique_svd=TruncatedSVD,
):
    """Ajuste SVD sur le train, puis transforme le test sans ajustement."""
    if n_components <= 0 or n_components >= x_train.shape[1]:
        raise ValueError("Dimension SVD invalide.")
    svd = fabrique_svd(n_components=n_components, n_iter=7, random_state=SEED)
    train_reduit = svd.fit_transform(x_train)
    test_reduit = svd.transform(x_test)
    train_normalise, valides_train = normaliser_vecteurs(train_reduit)
    test_normalise, valides_test = normaliser_vecteurs(test_reduit)
    return train_normalise, test_normalise, valides_train, valides_test, svd


def echantillon_sans_labels(indices: np.ndarray, taille: int, seed: int = SEED) -> np.ndarray:
    """Échantillonne des positions sans consulter les labels du corpus."""
    indices = np.asarray(indices, dtype=np.int64)
    if taille <= 0 or taille > len(indices):
        raise ValueError(f"Taille {taille} invalide pour {len(indices)} indices.")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=taille, replace=False))


def positions_dans_valides(indices_valides: np.ndarray, indices_originaux: np.ndarray) -> np.ndarray:
    """Convertit des positions du corpus en positions dans une matrice filtrée."""
    correspondance = {indice: pos for pos, indice in enumerate(indices_valides.tolist())}
    try:
        return np.array([correspondance[int(indice)] for indice in indices_originaux], dtype=np.int64)
    except KeyError as erreur:
        raise ValueError("L'échantillon contient un document invalide pour cette représentation.") from erreur


def stabilite_ari(affectations: list[np.ndarray]) -> tuple[float, float]:
    """Moyenne et minimum des ARI entre toutes les paires de graines contrôlées."""
    if len(affectations) < 2:
        return 1.0, 1.0
    valeurs = [
        adjusted_rand_score(a, b)
        for a, b in itertools.combinations(affectations, 2)
    ]
    return float(np.mean(valeurs)), float(np.min(valeurs))


def evaluer_grille_k(
    matrice_complete: np.ndarray,
    masque_valide: np.ndarray,
    indices_silhouette: np.ndarray,
    k_valeurs=K_VALEURS,
    graines=GRAINES_STABILITE,
    n_init: int = N_INIT,
) -> ResultatGrille:
    """Ajuste K-means sur tout le train valide et calcule les métriques internes.

    Aucun label original n'est accepté par cette fonction. La sélection repose donc
    exclusivement sur la géométrie du train et la stabilité des affectations.
    """
    indices_valides = np.flatnonzero(masque_valide)
    x_valide = matrice_complete[indices_valides]
    positions_silhouette = positions_dans_valides(indices_valides, indices_silhouette)
    x_silhouette = x_valide[positions_silhouette]
    lignes = []
    modeles = {}
    affectations_primaires = {}

    for k in k_valeurs:
        if k < 2 or k >= len(x_silhouette):
            raise ValueError(f"k={k} incompatible avec l'échantillon de silhouette.")
        affectations_graines = []
        modele_principal = None
        debut = time.perf_counter()
        for graine in graines:
            modele = KMeans(n_clusters=k, n_init=n_init, random_state=graine)
            affectations = modele.fit_predict(x_valide)
            affectations_graines.append(affectations)
            if graine == SEED:
                modele_principal = modele
        if modele_principal is None:
            raise ValueError(f"La graine principale {SEED} doit appartenir aux graines de stabilité.")

        affectations_principales = affectations_graines[list(graines).index(SEED)]
        labels_silhouette = affectations_principales[positions_silhouette]
        tailles = np.bincount(affectations_principales, minlength=k)
        moyenne_stabilite, minimum_stabilite = stabilite_ari(affectations_graines)
        lignes.append({
            "k": k,
            "Inertie": float(modele_principal.inertia_),
            "Silhouette train": float(silhouette_score(x_silhouette, labels_silhouette)),
            "Davies-Bouldin": float(davies_bouldin_score(x_silhouette, labels_silhouette)),
            "Calinski-Harabasz": float(calinski_harabasz_score(x_silhouette, labels_silhouette)),
            "Stabilité ARI moyenne": moyenne_stabilite,
            "Stabilité ARI minimum": minimum_stabilite,
            "Cluster minimum": int(tailles.min()),
            "Cluster minimum (%)": float(100 * tailles.min() / len(x_valide)),
            "Cluster maximum": int(tailles.max()),
            "Durée (s)": time.perf_counter() - debut,
        })
        modeles[k] = modele_principal
        affectations_primaires[k] = affectations_principales
        log.info(
            "k=%d | silhouette %.4f | stabilité %.4f | cluster min %d | %.1f s",
            k, lignes[-1]["Silhouette train"], moyenne_stabilite, int(tailles.min()), lignes[-1]["Durée (s)"],
        )

    return ResultatGrille(pd.DataFrame(lignes), modeles, affectations_primaires, indices_valides)


def selectionner_k(metriques: pd.DataFrame, tolerance: float = TOLERANCE_SILHOUETTE) -> int:
    """Sélection prédéfinie : silhouette, puis stabilité, puis parcimonie."""
    requises = {"k", "Silhouette train", "Stabilité ARI moyenne", "Cluster minimum (%)"}
    if not requises <= set(metriques.columns):
        raise ValueError("Colonnes de sélection incomplètes.")
    maximum = float(metriques["Silhouette train"].max())
    candidats = metriques[metriques["Silhouette train"] >= maximum - tolerance].copy()
    candidats = candidats.sort_values(
        ["Stabilité ARI moyenne", "Cluster minimum (%)", "k"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    return int(candidats.iloc[0]["k"])


def evaluer_sur_test(
    modele: KMeans,
    matrice_test: np.ndarray,
    masque_valide: np.ndarray,
    labels_test: np.ndarray,
    indices_silhouette_test: np.ndarray,
) -> tuple[dict[str, float | int], pd.DataFrame, np.ndarray, np.ndarray]:
    """Évalue la configuration figée sur le test ; les labels ne servent qu'ici."""
    indices_valides = np.flatnonzero(masque_valide)
    x_valide = matrice_test[indices_valides]
    labels_valides = labels_test[indices_valides]
    affectations = modele.predict(x_valide)
    positions_silhouette = positions_dans_valides(indices_valides, indices_silhouette_test)
    x_silhouette = x_valide[positions_silhouette]
    clusters_silhouette = affectations[positions_silhouette]

    metriques = {
        "Documents test valides": len(indices_valides),
        "Documents test exclus": int((~masque_valide).sum()),
        "ARI externe": float(adjusted_rand_score(labels_valides, affectations)),
        "NMI externe": float(normalized_mutual_info_score(labels_valides, affectations)),
        "Silhouette test": float(silhouette_score(x_silhouette, clusters_silhouette)),
        "Documents silhouette test": len(indices_silhouette_test),
    }
    comptes = pd.crosstab(
        pd.Series(affectations, name="Cluster"),
        pd.Series(labels_valides, name="Label"),
    ).reindex(columns=[0, 1], fill_value=0)
    tableau = comptes.reset_index().rename(columns={0: "Label 0", 1: "Label 1"})
    tableau["Total"] = tableau["Label 0"] + tableau["Label 1"]
    tableau["Label 1 (%)"] = 100 * tableau["Label 1"] / tableau["Total"]
    return metriques, tableau, affectations, indices_valides


def terme_autorise(terme: str) -> bool:
    """Filtre prudent pour les termes agrégés publiables."""
    if not re.fullmatch(r"[a-z]{3,20}", terme):
        return False
    fragments_interdits = ("http", "www", "reddit", "gmail", "yahoo", "hotmail", "user")
    if any(fragment in terme for fragment in fragments_interdits):
        return False
    # Écarte prudemment les mots collés, pseudonymes et fragments qui ne figurent
    # pas dans le lexique anglais WordNet.
    return bool(wordnet.synsets(terme))


def termes_tfidf_par_cluster(
    x_tfidf_train,
    termes: np.ndarray,
    indices_valides: np.ndarray,
    affectations: np.ndarray,
    min_df: int = MIN_DF_TERMES,
    top_n: int = NB_TERMES,
) -> pd.DataFrame:
    """Termes aux poids moyens les plus élevés, avec fréquence documentaire minimale."""
    frequences = np.asarray(x_tfidf_train.getnnz(axis=0)).ravel()
    autorises = np.array([
        frequence >= min_df and terme_autorise(str(terme))
        for terme, frequence in zip(termes, frequences)
    ])
    lignes = []
    for cluster in sorted(np.unique(affectations)):
        lignes_cluster = indices_valides[affectations == cluster]
        poids = np.asarray(x_tfidf_train[lignes_cluster].mean(axis=0)).ravel()
        ordre = np.lexsort((np.arange(len(poids)), -poids))
        selection = [indice for indice in ordre if autorises[indice]][:top_n]
        lignes.append({
            "Cluster": int(cluster),
            "Documents train": len(lignes_cluster),
            "Termes agrégés (df ≥ 20)": ", ".join(str(termes[i]) for i in selection),
        })
    return pd.DataFrame(lignes)


def termes_word2vec_par_cluster(
    w2v,
    tokens_train: list[list[str]],
    centres: np.ndarray,
    affectations: np.ndarray,
    min_df: int = MIN_DF_TERMES,
    top_n: int = NB_TERMES,
) -> pd.DataFrame:
    """Mots fréquents les plus proches des centroïdes de documents normalisés."""
    frequences = Counter(mot for document in tokens_train for mot in set(document))
    candidats = sorted(
        mot for mot in w2v.wv.key_to_index
        if frequences.get(mot, 0) >= min_df and terme_autorise(mot)
    )
    vecteurs = w2v.wv[candidats].astype(np.float32)
    normes = np.linalg.norm(vecteurs, axis=1)
    vecteurs = vecteurs / normes[:, None]
    lignes = []
    for cluster, centre in enumerate(centres):
        norme = np.linalg.norm(centre)
        scores = vecteurs @ (centre / norme) if norme > TOLERANCE_NORME else np.zeros(len(candidats))
        ordre = np.lexsort((np.arange(len(scores)), -scores))[:top_n]
        lignes.append({
            "Cluster": cluster,
            "Documents train": int((affectations == cluster).sum()),
            "Termes agrégés (df ≥ 20)": ", ".join(candidats[i] for i in ordre),
        })
    return pd.DataFrame(lignes)


def executer_tests_unitaires() -> tuple[int, float]:
    commande = [
        sys.executable, "-m", "unittest", "discover", "-s", str(RACINE / "tests"),
        "-p", "test_kmeans_clustering.py", "-v",
    ]
    debut = time.perf_counter()
    resultat = subprocess.run(commande, cwd=RACINE, capture_output=True, text=True)
    duree = time.perf_counter() - debut
    sortie = resultat.stdout + resultat.stderr
    correspondance = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", sortie)
    nb_tests = int(correspondance.group(1)) if correspondance else 0
    if resultat.returncode != 0:
        raise RuntimeError("Échec des tests K-means. Exécuter unittest pour le détail.")
    return nb_tests, duree


def _figure_selection(resultats: dict[str, ResultatGrille], selection: dict[str, int]) -> None:
    mesures = [
        ("Silhouette train", "Silhouette (↑)"),
        ("Stabilité ARI moyenne", "Stabilité ARI (↑)"),
        ("Inertie", "Inertie — espace propre (↓)"),
        ("Davies-Bouldin", "Davies-Bouldin (↓)"),
        ("Calinski-Harabasz", "Calinski-Harabasz (↑)"),
    ]
    fig, axes = plt.subplots(2, len(mesures), figsize=(20, 8))
    couleurs = {"TF-IDF + SVD": "#2a9d8f", "Word2Vec": "#e76f51"}
    for ligne, (nom, resultat) in enumerate(resultats.items()):
        table = resultat.metriques
        for colonne, (mesure, titre) in enumerate(mesures):
            ax = axes[ligne, colonne]
            ax.plot(table["k"], table[mesure], marker="o", color=couleurs[nom])
            ax.axvline(selection[nom], color="black", linestyle="--", linewidth=1, label="k retenu")
            ax.set_title(f"{nom}\n{titre}")
            ax.set_xlabel("k")
            ax.set_xticks(K_VALEURS)
            ax.grid(alpha=0.25)
            if colonne == 0:
                ax.set_ylabel("Score")
            if ligne == 0 and colonne == 0:
                ax.legend()
    fig.suptitle("Sélection de k sur le train (inerties non comparées entre espaces)", fontsize=15)
    fig.tight_layout()
    sauvegarder_figure(fig, "07_selection_k.png")


def _ajouter_contours_densite(ax, coordonnees, clusters, centres, titre: str) -> None:
    """Affiche des densités agrégées et centroïdes, jamais les points individuels."""
    couleurs = plt.cm.tab10(np.linspace(0, 1, len(np.unique(clusters))))
    x_min, x_max = np.quantile(coordonnees[:, 0], [0.01, 0.99])
    y_min, y_max = np.quantile(coordonnees[:, 1], [0.01, 0.99])
    x_bords = np.linspace(x_min, x_max, 30)
    y_bords = np.linspace(y_min, y_max, 30)
    x_centres = (x_bords[:-1] + x_bords[1:]) / 2
    y_centres = (y_bords[:-1] + y_bords[1:]) / 2
    for cluster, couleur in zip(sorted(np.unique(clusters)), couleurs):
        points = coordonnees[clusters == cluster]
        histogramme, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[x_bords, y_bords])
        if histogramme.max() > 0:
            niveaux = np.unique(np.linspace(max(1, histogramme.max() * 0.25), histogramme.max(), 3))
            if len(niveaux) >= 2:
                ax.contour(x_centres, y_centres, histogramme.T, levels=niveaux, colors=[couleur], linewidths=1.5)
        ax.scatter(centres[cluster, 0], centres[cluster, 1], marker="X", s=130, color=couleur,
                   edgecolor="black", label=f"Cluster {cluster}")
    ax.set_title(titre)
    ax.set_xlabel("Composante 1")
    ax.set_ylabel("Composante 2")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)


def _figure_projection(
    representation_tfidf: Representation,
    representation_w2v: Representation,
    indices_communs: np.ndarray,
    resultat_tfidf: ResultatGrille,
    resultat_w2v: ResultatGrille,
    k_tfidf: int,
    k_w2v: int,
) -> None:
    pos_tfidf = positions_dans_valides(resultat_tfidf.indices_valides, indices_communs)
    pos_w2v = positions_dans_valides(resultat_w2v.indices_valides, indices_communs)
    coords_tfidf = representation_tfidf.train[indices_communs, :2]
    clusters_tfidf = resultat_tfidf.affectations[k_tfidf][pos_tfidf]
    centres_tfidf = resultat_tfidf.modeles[k_tfidf].cluster_centers_[:, :2]

    pca = PCA(n_components=2, random_state=SEED)
    x_w2v_valide = representation_w2v.train[resultat_w2v.indices_valides]
    pca.fit(x_w2v_valide)
    coords_w2v = pca.transform(representation_w2v.train[indices_communs])
    clusters_w2v = resultat_w2v.affectations[k_w2v][pos_w2v]
    centres_w2v = pca.transform(resultat_w2v.modeles[k_w2v].cluster_centers_)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    _ajouter_contours_densite(axes[0], coords_tfidf, clusters_tfidf, centres_tfidf,
                              f"TF-IDF + SVD — densités agrégées (k={k_tfidf})")
    _ajouter_contours_densite(axes[1], coords_w2v, clusters_w2v, centres_w2v,
                              f"Word2Vec + PCA — densités agrégées (k={k_w2v})")
    fig.suptitle("Projections 2D du train — aucune coordonnée individuelle exportée")
    fig.tight_layout()
    sauvegarder_figure(fig, "07_clusters_projection.png")


def _figure_profils(
    profils: dict[str, pd.DataFrame],
    distributions_test: dict[str, pd.DataFrame],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={"width_ratios": [1, 2.2]})
    couleurs = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#457b9d", "#8d99ae"]
    for ligne, nom in enumerate(["TF-IDF + SVD", "Word2Vec"]):
        profil = profils[nom]
        distribution = distributions_test[nom]
        ax_barres, ax_texte = axes[ligne]
        ax_barres.bar(distribution["Cluster"].astype(str), distribution["Total"],
                      color=couleurs[:len(distribution)])
        ax_barres.set(title=f"{nom} — tailles test", xlabel="Cluster", ylabel="Documents")
        ax_barres.grid(axis="y", alpha=0.25)
        ax_texte.axis("off")
        lignes_texte = [f"Cluster {r.Cluster} ({r._1} documents train) : {r._2}"
                        for r in profil.itertuples(index=False)]
        ax_texte.text(0, 1, "\n\n".join(lignes_texte), va="top", family="monospace", fontsize=9,
                      wrap=True)
        ax_texte.set_title(f"{nom} — termes agrégés (fréquence documentaire ≥ {MIN_DF_TERMES})")
    fig.suptitle("Profils agrégés des clusters sélectionnés")
    fig.tight_layout()
    sauvegarder_figure(fig, "07_profils_clusters.png")


def main() -> None:
    debut_total = time.perf_counter()
    creer_dossiers()
    log.info("Tests unitaires non exécutés automatiquement ; utiliser la commande unittest dédiée.")
    controle_threads = threadpool_limits(limits=1)
    log.info("Calculs numériques limités à un thread pour la reproductibilité.")

    module_sim = module_similarite()
    chemins_modeles = sorted(p for p in DOSSIER_MODELES.iterdir() if p.is_file())
    empreintes_avant = {p.name: module_sim.empreinte_sha256(p) for p in chemins_modeles}
    tfidf, w2v, split_ids, _ = module_sim.charger_artefacts()
    df, corpus_temporaire = module_sim.charger_corpus_pour_similarite()
    train_df, test_df = separer_train_test(df)
    module_sim.verifier_split(train_df, test_df, split_ids)
    log.info("Split vérifié : train=%d, test=%d", len(train_df), len(test_df))

    x_train_tfidf = tfidf.transform(train_df["text_clean"])
    x_test_tfidf = tfidf.transform(test_df["text_clean"])
    tfidf_train, tfidf_test, valides_train_tfidf, valides_test_tfidf, svd = reduire_tfidf(
        x_train_tfidf, x_test_tfidf
    )

    tokens_train = tokens_depuis_chaine(train_df["text_clean"])
    tokens_test = tokens_depuis_chaine(test_df["text_clean"])
    w2v_train_brut, _ = matrice_word2vec(tokens_train, w2v.wv, w2v.vector_size)
    w2v_test_brut, _ = matrice_word2vec(tokens_test, w2v.wv, w2v.vector_size)
    w2v_train, valides_train_w2v = normaliser_vecteurs(w2v_train_brut)
    w2v_test, valides_test_w2v = normaliser_vecteurs(w2v_test_brut)

    representations = {
        "TF-IDF + SVD": Representation("TF-IDF + SVD", tfidf_train, tfidf_test,
                                         valides_train_tfidf, valides_test_tfidf),
        "Word2Vec": Representation("Word2Vec", w2v_train, w2v_test,
                                     valides_train_w2v, valides_test_w2v),
    }

    commun_train = valides_train_tfidf & valides_train_w2v
    indices_communs_train = np.flatnonzero(commun_train)
    indices_silhouette = echantillon_sans_labels(indices_communs_train, NB_SILHOUETTE)
    commun_test = valides_test_tfidf & valides_test_w2v
    indices_communs_test = np.flatnonzero(commun_test)
    taille_test = min(NB_SILHOUETTE, len(indices_communs_test))
    indices_silhouette_test = echantillon_sans_labels(indices_communs_test, taille_test)

    resultats = {}
    selection = {}
    for nom, representation in representations.items():
        log.info("Évaluation K-means : %s", nom)
        resultat = evaluer_grille_k(
            representation.train, representation.valides_train, indices_silhouette
        )
        resultats[nom] = resultat
        selection[nom] = selectionner_k(resultat.metriques)
        log.info("k retenu pour %s : %d", nom, selection[nom])

    labels_test = test_df["label"].to_numpy()
    evaluations_test = {}
    distributions_test = {}
    affectations_test = {}
    indices_valides_test = {}
    for nom, representation in representations.items():
        metriques, distribution, affectations, indices_valides = evaluer_sur_test(
            resultats[nom].modeles[selection[nom]], representation.test,
            representation.valides_test, labels_test, indices_silhouette_test,
        )
        evaluations_test[nom] = metriques
        distributions_test[nom] = distribution
        affectations_test[nom] = affectations
        indices_valides_test[nom] = indices_valides

    # Évaluation externe strictement après la sélection de k, sur le sous-ensemble commun.
    evaluation_commune = []
    for nom in ["TF-IDF + SVD", "Word2Vec"]:
        positions = positions_dans_valides(indices_valides_test[nom], indices_communs_test)
        clusters = affectations_test[nom][positions]
        labels = labels_test[indices_communs_test]
        evaluation_commune.append({
            "Représentation": nom,
            "k retenu": selection[nom],
            "Documents communs": len(indices_communs_test),
            "ARI commun": adjusted_rand_score(labels, clusters),
            "NMI commun": normalized_mutual_info_score(labels, clusters),
        })
    table_evaluation_commune = pd.DataFrame(evaluation_commune)

    termes_tfidf = termes_tfidf_par_cluster(
        x_train_tfidf,
        tfidf.get_feature_names_out(),
        resultats["TF-IDF + SVD"].indices_valides,
        resultats["TF-IDF + SVD"].affectations[selection["TF-IDF + SVD"]],
    )
    termes_w2v = termes_word2vec_par_cluster(
        w2v,
        tokens_train,
        resultats["Word2Vec"].modeles[selection["Word2Vec"]].cluster_centers_,
        resultats["Word2Vec"].affectations[selection["Word2Vec"]],
    )
    profils = {"TF-IDF + SVD": termes_tfidf, "Word2Vec": termes_w2v}

    _figure_selection(resultats, selection)
    _figure_projection(
        representations["TF-IDF + SVD"], representations["Word2Vec"], indices_silhouette,
        resultats["TF-IDF + SVD"], resultats["Word2Vec"],
        selection["TF-IDF + SVD"], selection["Word2Vec"],
    )
    _figure_profils(profils, distributions_test)

    couverture = pd.DataFrame([
        {
            "Représentation": nom,
            "Train total": len(train_df),
            "Train valide": int(rep.valides_train.sum()),
            "Train exclu": int((~rep.valides_train).sum()),
            "Couverture train (%)": 100 * rep.valides_train.mean(),
            "Test total": len(test_df),
            "Test valide": int(rep.valides_test.sum()),
            "Test exclu": int((~rep.valides_test).sum()),
            "Couverture test (%)": 100 * rep.valides_test.mean(),
        }
        for nom, rep in representations.items()
    ])

    tables_grille = []
    for nom, resultat in resultats.items():
        table = resultat.metriques.copy()
        table.insert(0, "Représentation", nom)
        table["Retenu"] = table["k"] == selection[nom]
        tables_grille.append(table)
    grille_complete = pd.concat(tables_grille, ignore_index=True)

    table_test = pd.DataFrame([
        {"Représentation": nom, "k retenu": selection[nom], **metriques}
        for nom, metriques in evaluations_test.items()
    ])

    empreintes_apres = {p.name: module_sim.empreinte_sha256(p) for p in chemins_modeles}
    if empreintes_avant != empreintes_apres:
        raise RuntimeError("Un artefact existant a été modifié pendant P3.2.")
    duree_totale = time.perf_counter() - debut_total

    distributions_markdown = "\n\n".join(
        f"### {nom}\n{tableau_markdown(table, decimales=2)}"
        for nom, table in distributions_test.items()
    )
    profils_markdown = "\n\n".join(
        f"### {nom}\n{tableau_markdown(table)}"
        for nom, table in profils.items()
    )
    table_word2vec = resultats["Word2Vec"].metriques
    meilleure_ligne_word2vec = table_word2vec.loc[table_word2vec["Silhouette train"].idxmax()]
    ligne_retenue_word2vec = table_word2vec[table_word2vec["k"] == selection["Word2Vec"]].iloc[0]
    ecart_silhouette_word2vec = (
        meilleure_ligne_word2vec["Silhouette train"] - ligne_retenue_word2vec["Silhouette train"]
    )

    rapport = rf"""# P3.2 : classification non supervisée K-means

{GARDE_FOU_ETHIQUE}

## 1. Objectif
Comparer K-means sur TF-IDF réduit et Word2Vec sans utiliser les labels pendant l'entraînement ou la sélection de $k$.
Les clusters décrivent une structure géométrique expérimentale du corpus ; ils ne constituent ni des profils
psychologiques, ni des catégories médicales, ni une classification de personnes.

## 2. Protocole
- Split vérifié : train = **{len(train_df)}**, test = **{len(test_df)}**.
- Corpus prétraité : **{'régénéré dans un espace privé puis supprimé' if corpus_temporaire else 'fichier local existant'}**.
- TF-IDF existant rechargé, puis `TruncatedSVD(n_components={DIMENSION_SVD}, random_state={SEED})` ajusté sur le train uniquement.
- Word2Vec existant rechargé ; documents représentés par moyenne des vecteurs de mots.
- Les deux représentations sont normalisées en norme L2 avant K-means.
- K-means standard utilise la **distance euclidienne** avec `n_init={N_INIT}`. La normalisation ne transforme pas
  cette méthode en spherical K-means.
- Les bibliothèques numériques sont limitées à **un thread** pendant l'expérience pour renforcer la reproductibilité.
- Valeurs comparées : $k \in {list(K_VALEURS)}$.
- Entraînement sur tous les documents train valides.
- Silhouette, Davies-Bouldin et Calinski-Harabasz sur le même échantillon non supervisé de **{len(indices_silhouette)}** documents train communs.
- Stabilité : ARI entre les affectations obtenues avec les graines {list(GRAINES_STABILITE)}.
- Critère prédéfini : silhouette maximale ; dans une tolérance de {TOLERANCE_SILHOUETTE:.3f}, stabilité moyenne,
  taille minimale des clusters, puis plus petit $k$.
- Les labels ne sont utilisés qu'après la sélection, pour ARI, NMI et tableaux agrégés sur le test.
- Les inerties ne sont jamais comparées directement entre les deux espaces vectoriels.

## 3. Couverture
{tableau_markdown(couverture, decimales=2)}

Les vecteurs nuls sont exclus de l'entraînement et de l'évaluation. Le sous-ensemble commun comprend
**{int(commun_train.sum())} documents train** et **{int(commun_test.sum())} documents test**.

## 4. Sélection de k sur le train
{tableau_markdown(grille_complete, decimales=4)}

![Sélection de k](../figures/07_selection_k.png)

Configurations retenues :
- **TF-IDF + SVD : k={selection['TF-IDF + SVD']}** ;
- **Word2Vec : k={selection['Word2Vec']}**.

Pour Word2Vec, **k={int(meilleure_ligne_word2vec['k'])} maximise la silhouette**
({meilleure_ligne_word2vec['Silhouette train']:.4f}). **k={selection['Word2Vec']} est retenu** avec une silhouette de
{ligne_retenue_word2vec['Silhouette train']:.4f}, car l'écart de {ecart_silhouette_word2vec:.4f} reste inférieur à la
tolérance prédéfinie de {TOLERANCE_SILHOUETTE:.3f} et sa stabilité ARI moyenne est supérieure
({ligne_retenue_word2vec['Stabilité ARI moyenne']:.4f} contre {meilleure_ligne_word2vec['Stabilité ARI moyenne']:.4f}
pour la configuration de silhouette maximale).

La sélection résulte des critères internes du train et ne force ni le nombre de labels binaires, ni les quatre thèmes
éducatifs initiaux. Les **faibles silhouettes, particulièrement pour TF-IDF**, ne prouvent pas que les clusters sont
nettement ou parfaitement séparés. Les interprétations définitives doivent être validées par le groupe.

## 5. Évaluation finale sur le test
{tableau_markdown(table_test, decimales=4)}

### Comparaison sur le sous-ensemble commun
{tableau_markdown(table_evaluation_commune, decimales=4)}

ARI et NMI mesurent seulement le recouvrement exploratoire avec les labels existants, dont la signification officielle
reste non vérifiée. Ils ne constituent aucune validation clinique.

## 6. Distributions agrégées clusters × labels
{distributions_markdown}

Aucun identifiant, texte ou membre individuel de cluster n'est exporté.

## 7. Profils lexicaux agrégés
Seuls les termes présents dans au moins **{MIN_DF_TERMES} documents train** et passant un filtre prudent sont publiés.
Ils servent à formuler des hypothèses de lecture, pas à nommer automatiquement les clusters.

{profils_markdown}

![Profils agrégés](../figures/07_profils_clusters.png)

## 8. Projection 2D agrégée
![Densités et centroïdes](../figures/07_clusters_projection.png)

La figure affiche des contours de densité et des centroïdes. Aucune coordonnée individuelle n'est enregistrée ou publiée.
TF-IDF utilise les deux premières composantes SVD ; Word2Vec utilise une PCA ajustée sur le train uniquement pour la visualisation.

## 9. Tests et intégrité
- Les tests sont indépendants du calcul : `python -m unittest discover -s tests -p "test_kmeans_clustering.py" -v`.
- Reproductibilité, sélection sans labels, absence d'ajustement sur le test, vecteurs nuls, tailles des clusters,
  métriques, stabilité, permutation des clusters et intégrité des artefacts sont contrôlés.
- Aucun modèle K-means, SVD ou PCA n'est sauvegardé.
- Les **{len(chemins_modeles)} artefacts existants** sont inchangés.
- Durée totale : **{duree_totale:.2f} s**.

## 10. Limites
1. K-means minimise une inertie euclidienne et suppose des groupes approximativement convexes.
2. La réduction SVD et la normalisation modifient la géométrie TF-IDF.
3. La moyenne Word2Vec ignore l'ordre et la portée des négations.
4. La silhouette est estimée sur {NB_SILHOUETTE} documents, pas sur toutes les paires du train.
5. La stabilité dépend des graines et de `n_init={N_INIT}`.
6. Les termes dominants peuvent refléter des artefacts ou des différences de source.
7. Les labels externes sont binaires et leur définition officielle exacte reste non vérifiée.
8. Aucun texte réel n'est publié ; les hypothèses lexicales doivent être relues et validées humainement.

## 11. Reproduction
```bash
.venv/bin/python -m unittest discover -s tests -p "test_kmeans_clustering.py" -v
.venv/bin/python src/07_kmeans_clustering.py
```

Si le corpus prétraité est absent, il est régénéré dans un répertoire privé temporaire puis supprimé. Aucun nouvel
artefact de modèle n'est conservé.
"""
    ecrire_rapport("07_kmeans_clustering.md", rapport)
    controle_threads.restore_original_limits()
    log.info(
        "P3.2 terminée : k TF-IDF=%d, k Word2Vec=%d, %.2f s.",
        selection["TF-IDF + SVD"], selection["Word2Vec"], duree_totale,
    )
    log.info("Aucun texte, identifiant, membre ou coordonnée individuelle n'a été exporté.")


if __name__ == "__main__":
    main()
