"""P3.3 : classification ascendante hiérarchique (CAH).

La CAH est calculée sur le même échantillon train de 2 000 documents valides pour
TF-IDF+SVD et Word2Vec. Les arbres sont réutilisés pour k=2..6. Aucun texte,
identifiant, membre de cluster, distance individuelle ou coordonnée n'est exporté.
"""
from __future__ import annotations

import importlib
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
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

log = obtenir_logger("08_cah")

NB_DOCUMENTS = 2_000
MAX_DOCUMENTS_CAH = 2_500
K_VALEURS = (2, 3, 4, 5, 6)
LINKAGES = ("ward", "single", "complete", "average")
TOLERANCE_SILHOUETTE = 0.005
MIN_CLUSTER_ABSOLU = 20
MIN_CLUSTER_PROPORTION = 1.0
SEUIL_CELLULE = 5
N_INIT_KMEANS = 20
NB_TERMES = 8

NOMS_LINKAGES = {
    "ward": "Ward",
    "single": "Single",
    "complete": "Complete",
    "average": "Average",
}
PRIORITE_LINKAGE = {"ward": 0, "average": 1, "complete": 2, "single": 3}


@dataclass
class ResultatArbre:
    representation: str
    methode: str
    arbre: np.ndarray
    distances: np.ndarray
    correlation_cophenetique: float
    duree_arbre: float
    metriques: pd.DataFrame
    partitions: dict[int, np.ndarray]


def module_similarite():
    return importlib.import_module("06_text_similarity")


def module_kmeans():
    return importlib.import_module("07_kmeans_clustering")


def verifier_taille_cah(n_documents: int) -> tuple[int, float]:
    """Valide la taille et estime la mémoire du vecteur condensé float64."""
    if n_documents < 3 or n_documents > MAX_DOCUMENTS_CAH:
        raise ValueError(f"La CAH accepte entre 3 et {MAX_DOCUMENTS_CAH} documents.")
    n_distances = n_documents * (n_documents - 1) // 2
    memoire_mio = n_distances * 8 / 1024**2
    return n_distances, memoire_mio


def construire_arbre(matrice: np.ndarray, methode: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Construit un arbre à partir d'un vecteur condensé de distances euclidiennes."""
    if methode not in LINKAGES:
        raise ValueError(f"Linkage inconnu : {methode}")
    verifier_taille_cah(len(matrice))
    if not np.isfinite(matrice).all():
        raise ValueError("La matrice CAH contient des valeurs non finies.")
    debut = time.perf_counter()
    distances = pdist(np.asarray(matrice, dtype=np.float64), metric="euclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Les distances euclidiennes contiennent des valeurs non finies.")
    arbre = linkage(distances, method=methode, optimal_ordering=False)
    correlation, _ = cophenet(arbre, distances)
    correlation = float(correlation)
    return arbre, distances, correlation, time.perf_counter() - debut


def informations_coupe(arbre: np.ndarray, k: int) -> dict[str, float | bool]:
    """Détermine le seuil entre les deux fusions encadrant une coupe à k groupes."""
    n = arbre.shape[0] + 1
    if k < 2 or k >= n:
        raise ValueError(f"k={k} incompatible avec un arbre de {n} feuilles.")
    distances = arbre[:, 2]
    basse = float(distances[n - k - 1])
    haute = float(distances[n - k])
    egalite = bool(np.isclose(basse, haute, rtol=1e-12, atol=1e-12))
    seuil = basse if egalite else (basse + haute) / 2
    return {"Distance basse": basse, "Distance haute": haute, "Seuil": seuil, "Égalité": egalite}


def extraire_partition(arbre: np.ndarray, k: int) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Extrait `maxclust`, remappe en 0..c-1 et rapporte le nombre effectif."""
    bruts = fcluster(arbre, t=k, criterion="maxclust")
    _, labels = np.unique(bruts, return_inverse=True)
    coupe = informations_coupe(arbre, k)
    effectif = int(len(np.unique(labels)))
    return labels.astype(np.int64), {
        "k demandé": k,
        "Clusters effectifs": effectif,
        "Nombre exact": effectif == k,
        **coupe,
    }


def evaluer_arbre(
    matrice: np.ndarray,
    representation: str,
    methode: str,
    k_valeurs=K_VALEURS,
) -> ResultatArbre:
    """Construit un arbre une seule fois et évalue toutes les coupes demandées."""
    arbre, distances, correlation, duree_arbre = construire_arbre(matrice, methode)
    lignes = []
    partitions = {}
    for k in k_valeurs:
        debut = time.perf_counter()
        labels, infos = extraire_partition(arbre, k)
        partitions[k] = labels
        tailles = np.bincount(labels)
        effectif = infos["Clusters effectifs"]
        metriques_valides = 1 < effectif < len(matrice)
        silhouette = float(silhouette_score(matrice, labels)) if metriques_valides else np.nan
        davies = float(davies_bouldin_score(matrice, labels)) if metriques_valides else np.nan
        calinski = float(calinski_harabasz_score(matrice, labels)) if metriques_valides else np.nan
        minimum = int(tailles.min())
        minimum_pct = float(100 * minimum / len(matrice))
        degeneree = bool(
            effectif != k
            or minimum < MIN_CLUSTER_ABSOLU
            or minimum_pct < MIN_CLUSTER_PROPORTION
            or not metriques_valides
        )
        lignes.append({
            "Représentation": representation,
            "Linkage": methode,
            **infos,
            "Silhouette": silhouette,
            "Davies-Bouldin": davies,
            "Calinski-Harabasz": calinski,
            "Cluster minimum": minimum,
            "Cluster minimum (%)": minimum_pct,
            "Cluster maximum": int(tailles.max()),
            "Partition dégénérée": degeneree,
            "Corrélation cophénétique": correlation,
            "Temps arbre (s)": duree_arbre,
            "Temps partition (s)": time.perf_counter() - debut,
        })
    return ResultatArbre(
        representation, methode, arbre, distances, correlation, duree_arbre,
        pd.DataFrame(lignes), partitions,
    )


def selectionner_configuration(
    metriques: pd.DataFrame,
    tolerance: float = TOLERANCE_SILHOUETTE,
) -> pd.Series:
    """Sélection sans labels : silhouette, cophénétique, taille, k, linkage."""
    eligibles = metriques[
        (~metriques["Partition dégénérée"])
        & metriques["Nombre exact"]
        & np.isfinite(metriques["Silhouette"])
    ].copy()
    if eligibles.empty:
        raise ValueError("Aucune partition CAH éligible.")
    maximum = float(eligibles["Silhouette"].max())
    candidats = eligibles[eligibles["Silhouette"] >= maximum - tolerance].copy()
    candidats["Priorité linkage"] = candidats["Linkage"].map(PRIORITE_LINKAGE)
    candidats = candidats.sort_values(
        ["Corrélation cophénétique", "Cluster minimum (%)", "k demandé", "Priorité linkage"],
        ascending=[False, False, True, True],
        kind="mergesort",
    )
    return candidats.iloc[0]


def meilleure_configuration_pour_k(metriques: pd.DataFrame, k: int) -> pd.Series:
    """Applique la même règle sur les configurations admissibles d'un k fixé."""
    sous_table = metriques[metriques["k demandé"] == k]
    return selectionner_configuration(sous_table)


def centres_clusters(matrice: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Calcule des centroïdes descriptifs, sans sauvegarde ni export individuel."""
    return np.vstack([matrice[labels == cluster].mean(axis=0) for cluster in sorted(np.unique(labels))])


def metriques_partition(
    matrice: np.ndarray,
    labels: np.ndarray,
    labels_externes: np.ndarray | None = None,
) -> dict[str, float | int]:
    tailles = np.bincount(labels)
    resultat = {
        "Clusters": len(tailles),
        "Silhouette": float(silhouette_score(matrice, labels)),
        "Davies-Bouldin": float(davies_bouldin_score(matrice, labels)),
        "Calinski-Harabasz": float(calinski_harabasz_score(matrice, labels)),
        "Cluster minimum": int(tailles.min()),
        "Cluster minimum (%)": float(100 * tailles.min() / len(labels)),
        "Cluster maximum": int(tailles.max()),
    }
    if labels_externes is not None:
        resultat["ARI labels"] = float(adjusted_rand_score(labels_externes, labels))
        resultat["NMI labels"] = float(normalized_mutual_info_score(labels_externes, labels))
    return resultat


def distribution_confidentielle(labels_clusters: np.ndarray, labels_externes: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne comptes bruts internes et version publiable masquant 1..4."""
    comptes = pd.crosstab(
        pd.Series(labels_clusters, name="Cluster"),
        pd.Series(labels_externes, name="Label"),
    ).reindex(columns=[0, 1], fill_value=0)
    brute = comptes.reset_index().rename(columns={0: "Label 0", 1: "Label 1"})
    brute["Total"] = brute["Label 0"] + brute["Label 1"]
    brute["Label 1 (%)"] = 100 * brute["Label 1"] / brute["Total"]
    publique = brute.copy().astype(object)
    for indice, ligne in brute.iterrows():
        petites = [
            colonne for colonne in ("Label 0", "Label 1")
            if 0 < int(ligne[colonne]) < SEUIL_CELLULE
        ]
        if petites:
            # Suppression primaire : la petite cellule indique seulement une borne.
            for colonne in petites:
                publique.at[indice, colonne] = f"<{SEUIL_CELLULE}"
            # Suppression complémentaire : masque l'autre cellule et les agrégats
            # additifs afin d'empêcher une reconstruction directe par soustraction.
            for colonne in ("Label 0", "Label 1"):
                if colonne not in petites:
                    publique.at[indice, colonne] = "masqué"
            publique.at[indice, "Total"] = "masqué"
            publique.at[indice, "Label 1 (%)"] = "masqué"
        else:
            publique.at[indice, "Label 0"] = int(ligne["Label 0"])
            publique.at[indice, "Label 1"] = int(ligne["Label 1"])
            publique.at[indice, "Total"] = int(ligne["Total"])
            publique.at[indice, "Label 1 (%)"] = f"{ligne['Label 1 (%)']:.2f}"
    return brute, publique


def entrainer_kmeans_controle(matrice: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    debut = time.perf_counter()
    modele = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    labels = modele.fit_predict(matrice)
    return labels, time.perf_counter() - debut


def comparer_cah_kmeans(
    matrice: np.ndarray,
    labels_externes: np.ndarray,
    nom_representation: str,
    scenario: str,
    ligne_cah: pd.Series,
    labels_cah: np.ndarray,
    k_kmeans: int,
) -> dict[str, float | int | str]:
    labels_kmeans, temps_kmeans = entrainer_kmeans_controle(matrice, k_kmeans)
    m_cah = metriques_partition(matrice, labels_cah, labels_externes)
    m_km = metriques_partition(matrice, labels_kmeans, labels_externes)
    return {
        "Scénario": scenario,
        "Représentation": nom_representation,
        "CAH linkage": NOMS_LINKAGES[str(ligne_cah["Linkage"])],
        "CAH k": int(ligne_cah["k demandé"]),
        "K-means k": k_kmeans,
        "CAH silhouette": m_cah["Silhouette"],
        "K-means silhouette": m_km["Silhouette"],
        "CAH ARI labels": m_cah["ARI labels"],
        "K-means ARI labels": m_km["ARI labels"],
        "CAH NMI labels": m_cah["NMI labels"],
        "K-means NMI labels": m_km["NMI labels"],
        "CAH cluster min": m_cah["Cluster minimum"],
        "K-means cluster min": m_km["Cluster minimum"],
        "CAH temps (s)": float(ligne_cah["Temps arbre (s)"] + ligne_cah["Temps partition (s)"]),
        "K-means temps (s)": temps_kmeans,
        "ARI CAH/K-means": float(adjusted_rand_score(labels_cah, labels_kmeans)),
    }


def executer_tests_unitaires() -> tuple[int, float]:
    commande = [
        sys.executable, "-m", "unittest", "discover", "-s", str(RACINE / "tests"),
        "-p", "test_cah_clustering.py", "-v",
    ]
    debut = time.perf_counter()
    resultat = subprocess.run(commande, cwd=RACINE, capture_output=True, text=True)
    duree = time.perf_counter() - debut
    sortie = resultat.stdout + resultat.stderr
    correspondance = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", sortie)
    nb_tests = int(correspondance.group(1)) if correspondance else 0
    if resultat.returncode != 0:
        raise RuntimeError("Échec des tests CAH. Exécuter unittest pour le détail.")
    return nb_tests, duree


def _figure_selection(table: pd.DataFrame, selections: dict[str, pd.Series]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    couleurs = {"ward": "#264653", "single": "#e76f51", "complete": "#2a9d8f", "average": "#e9c46a"}
    for ligne, representation in enumerate(["TF-IDF + SVD", "Word2Vec"]):
        sous = table[table["Représentation"] == representation]
        selection = selections[representation]
        for methode in LINKAGES:
            valeurs = sous[sous["Linkage"] == methode]
            axes[ligne, 0].plot(valeurs["k demandé"], valeurs["Silhouette"], marker="o",
                                color=couleurs[methode], label=NOMS_LINKAGES[methode])
            axes[ligne, 1].plot(valeurs["k demandé"], valeurs["Cluster minimum (%)"], marker="o",
                                color=couleurs[methode])
        arbre_table = sous.drop_duplicates("Linkage")
        axes[ligne, 2].bar(
            [NOMS_LINKAGES[m] for m in arbre_table["Linkage"]],
            arbre_table["Corrélation cophénétique"],
            color=[couleurs[m] for m in arbre_table["Linkage"]],
        )
        axes[ligne, 0].scatter([selection["k demandé"]], [selection["Silhouette"]], marker="X", s=150,
                               color="black", label="Retenu")
        axes[ligne, 0].set(title=f"{representation} — silhouette", xlabel="k", ylabel="Score")
        axes[ligne, 1].set(title=f"{representation} — plus petit cluster", xlabel="k", ylabel="Part (%)")
        axes[ligne, 2].set(title=f"{representation} — corrélation cophénétique", ylabel="Corrélation")
        for ax in axes[ligne]:
            ax.grid(alpha=0.25)
        axes[ligne, 0].set_xticks(K_VALEURS)
        axes[ligne, 1].set_xticks(K_VALEURS)
        axes[ligne, 0].legend(fontsize=8, ncol=2)
        axes[ligne, 2].tick_params(axis="x", rotation=20)
    fig.suptitle("Sélection CAH sur le même échantillon train de 2 000 documents")
    fig.tight_layout()
    sauvegarder_figure(fig, "08_selection_cah.png")


def _figure_dendrogrammes(resultats: dict[tuple[str, str], ResultatArbre], selections: dict[str, pd.Series]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, representation in zip(axes, ["TF-IDF + SVD", "Word2Vec"]):
        ligne = selections[representation]
        methode = str(ligne["Linkage"])
        resultat = resultats[(representation, methode)]
        seuil = float(ligne["Seuil"])
        coupe_exacte = bool(ligne["Nombre exact"]) and not bool(ligne["Égalité"])
        dendrogram(
            resultat.arbre,
            truncate_mode="lastp",
            p=35,
            no_labels=True,
            show_contracted=True,
            color_threshold=seuil if coupe_exacte else 0,
            above_threshold_color="#777777",
            ax=ax,
        )
        note = "coupe exacte" if coupe_exacte else "seuil ambigu (égalité de fusion)"
        ax.axhline(seuil, color="black", linestyle="--", linewidth=1)
        ax.set(
            title=f"{representation} — {NOMS_LINKAGES[methode]}, k={int(ligne['k demandé'])}\n{note}",
            xlabel="Sous-arbres agrégés (feuilles masquées)",
            ylabel="Distance euclidienne de fusion",
        )
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Dendrogrammes tronqués des configurations retenues")
    fig.tight_layout()
    sauvegarder_figure(fig, "08_dendrogrammes.png")


def _figure_comparaison(table: pd.DataFrame) -> None:
    mesures = [
        ("silhouette", "Silhouette"),
        ("ARI labels", "ARI avec labels (exploratoire)"),
        ("NMI labels", "NMI avec labels (exploratoire)"),
        ("temps (s)", "Temps d'exécution (s)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    x_labels = [f"{r.Représentation}\n{r.Scénario}" for r in table.itertuples(index=False)]
    x = np.arange(len(table))
    largeur = 0.36
    for ax, (suffixe, titre) in zip(axes.ravel(), mesures):
        ax.bar(x - largeur / 2, table[f"CAH {suffixe}"], largeur, label="CAH", color="#2a9d8f")
        ax.bar(x + largeur / 2, table[f"K-means {suffixe}"], largeur, label="K-means", color="#e76f51")
        ax.set_title(titre)
        ax.set_xticks(x, x_labels, rotation=15, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.suptitle("Comparaison contrôlée sur les mêmes 2 000 documents et espaces")
    fig.tight_layout()
    sauvegarder_figure(fig, "08_comparaison_kmeans_cah.png")


def main() -> None:
    debut_total = time.perf_counter()
    creer_dossiers()
    log.info("Tests unitaires non exécutés automatiquement ; utiliser la commande unittest dédiée.")
    controle_threads = threadpool_limits(limits=1)

    mod_sim = module_similarite()
    mod_km = module_kmeans()
    chemins_modeles = sorted(p for p in DOSSIER_MODELES.iterdir() if p.is_file())
    empreintes_avant = {p.name: mod_sim.empreinte_sha256(p) for p in chemins_modeles}
    tfidf, w2v, split_ids, _ = mod_sim.charger_artefacts()
    df, corpus_temporaire = mod_sim.charger_corpus_pour_similarite()
    train_df, test_df = separer_train_test(df)
    mod_sim.verifier_split(train_df, test_df, split_ids)

    x_tfidf_train = tfidf.transform(train_df["text_clean"])
    # La transformation test est reconstruite pour prouver l'absence de fit, mais n'est pas utilisée par la CAH.
    x_tfidf_test = tfidf.transform(test_df["text_clean"])
    tfidf_train, _, valides_tfidf, _, _ = mod_km.reduire_tfidf(x_tfidf_train, x_tfidf_test)
    tokens_train = tokens_depuis_chaine(train_df["text_clean"])
    w2v_brut, _ = matrice_word2vec(tokens_train, w2v.wv, w2v.vector_size)
    w2v_train, valides_w2v = mod_km.normaliser_vecteurs(w2v_brut)

    communs = np.flatnonzero(valides_tfidf & valides_w2v)
    indices_echantillon = mod_km.echantillon_sans_labels(communs, NB_DOCUMENTS, seed=SEED)
    x_echantillons = {
        "TF-IDF + SVD": tfidf_train[indices_echantillon],
        "Word2Vec": w2v_train[indices_echantillon],
    }
    labels_externes = train_df["label"].to_numpy()[indices_echantillon]
    n_distances, memoire_condensee = verifier_taille_cah(NB_DOCUMENTS)
    log.info("Échantillon commun : %d documents, %d distances (%.2f Mio par vecteur).",
             NB_DOCUMENTS, n_distances, memoire_condensee)

    resultats = {}
    tables = []
    for representation, matrice in x_echantillons.items():
        for methode in LINKAGES:
            log.info("CAH %s — %s", representation, NOMS_LINKAGES[methode])
            resultat = evaluer_arbre(matrice, representation, methode)
            resultats[(representation, methode)] = resultat
            tables.append(resultat.metriques)
    table_complete = pd.concat(tables, ignore_index=True)

    selections = {
        representation: selectionner_configuration(
            table_complete[table_complete["Représentation"] == representation]
        )
        for representation in x_echantillons
    }
    for representation, ligne in selections.items():
        log.info("CAH retenue %s : %s, k=%d, silhouette=%.4f", representation,
                 NOMS_LINKAGES[str(ligne["Linkage"])], int(ligne["k demandé"]), float(ligne["Silhouette"]))

    # Évaluation externe seulement après sélection.
    distributions_publiques = {}
    profils = {}
    evaluations = []
    labels_selectionnes = {}
    for representation, ligne in selections.items():
        methode, k = str(ligne["Linkage"]), int(ligne["k demandé"])
        labels_cah = resultats[(representation, methode)].partitions[k]
        labels_selectionnes[representation] = labels_cah
        metriques = metriques_partition(x_echantillons[representation], labels_cah, labels_externes)
        evaluations.append({"Représentation": representation, "Linkage": NOMS_LINKAGES[methode],
                            "k": k, **metriques})
        _, publique = distribution_confidentielle(labels_cah, labels_externes)
        distributions_publiques[representation] = publique

    profils["TF-IDF + SVD"] = mod_km.termes_tfidf_par_cluster(
        x_tfidf_train, tfidf.get_feature_names_out(), indices_echantillon,
        labels_selectionnes["TF-IDF + SVD"],
    )
    centres_w2v = centres_clusters(x_echantillons["Word2Vec"], labels_selectionnes["Word2Vec"])
    profils["Word2Vec"] = mod_km.termes_word2vec_par_cluster(
        w2v, tokens_train, centres_w2v, labels_selectionnes["Word2Vec"],
    )

    # Comparaison K-means contrôlée : même échantillon, mêmes espaces, mêmes labels externes post-sélection.
    comparaisons = []
    selections_kmeans = {}
    for representation, matrice in x_echantillons.items():
        grille_km = mod_km.evaluer_grille_k(
            matrice, np.ones(len(matrice), dtype=bool), np.arange(len(matrice)),
        )
        k_km_selectionne = mod_km.selectionner_k(grille_km.metriques)
        selections_kmeans[representation] = k_km_selectionne

        cah_k3 = meilleure_configuration_pour_k(
            table_complete[table_complete["Représentation"] == representation], 3
        )
        labels_cah_k3 = resultats[(representation, str(cah_k3["Linkage"]))].partitions[3]
        comparaisons.append(comparer_cah_kmeans(
            matrice, labels_externes, representation, "k=3 fixé", cah_k3, labels_cah_k3, 3,
        ))

        cah_selectionnee = selections[representation]
        labels_cah_selectionnes = resultats[
            (representation, str(cah_selectionnee["Linkage"]))
        ].partitions[int(cah_selectionnee["k demandé"])]
        comparaisons.append(comparer_cah_kmeans(
            matrice, labels_externes, representation, "sélections internes",
            cah_selectionnee, labels_cah_selectionnes, k_km_selectionne,
        ))
    table_comparaison = pd.DataFrame(comparaisons)

    _figure_selection(table_complete, selections)
    _figure_dendrogrammes(resultats, selections)
    _figure_comparaison(table_comparaison)

    empreintes_apres = {p.name: mod_sim.empreinte_sha256(p) for p in chemins_modeles}
    if empreintes_avant != empreintes_apres:
        raise RuntimeError("Un artefact existant a été modifié pendant P3.3.")
    duree_totale = time.perf_counter() - debut_total

    table_arbres = table_complete.drop_duplicates(["Représentation", "Linkage"])[
        ["Représentation", "Linkage", "Corrélation cophénétique", "Temps arbre (s)"]
    ].copy()
    table_arbres["Linkage"] = table_arbres["Linkage"].map(NOMS_LINKAGES)
    table_publication = table_complete.copy()
    table_publication["Linkage"] = table_publication["Linkage"].map(NOMS_LINKAGES)
    table_publication["Retenue"] = False
    for representation, ligne in selections.items():
        masque = (
            (table_publication["Représentation"] == representation)
            & (table_publication["Linkage"] == NOMS_LINKAGES[str(ligne["Linkage"])])
            & (table_publication["k demandé"] == int(ligne["k demandé"]))
        )
        table_publication.loc[masque, "Retenue"] = True

    distributions_md = "\n\n".join(
        f"### {nom}\n{tableau_markdown(table)}" for nom, table in distributions_publiques.items()
    )
    profils_md = "\n\n".join(
        f"### {nom}\n{tableau_markdown(table)}" for nom, table in profils.items()
    )
    justifications = []
    for representation, ligne in selections.items():
        justifications.append(
            f"- **{representation}** : {NOMS_LINKAGES[str(ligne['Linkage'])]}, "
            f"k={int(ligne['k demandé'])}, silhouette={ligne['Silhouette']:.4f}, "
            f"cluster minimum={int(ligne['Cluster minimum'])} ({ligne['Cluster minimum (%)']:.2f} %), "
            f"corrélation cophénétique={ligne['Corrélation cophénétique']:.4f}."
        )

    rapport = rf"""# P3.3 : classification ascendante hiérarchique

{GARDE_FOU_ETHIQUE}

## 1. Objectif
Comparer Ward, Single, Complete et Average avec une distance euclidienne, sur le même échantillon train de
**{NB_DOCUMENTS} documents** et dans les mêmes espaces TF-IDF+SVD et Word2Vec. Les clusters sont des structures
géométriques exploratoires, pas des catégories médicales ou des profils psychologiques.

## 2. Protocole
- Split historique vérifié : train={len(train_df)}, test={len(test_df)}.
- Corpus prétraité : **{'régénéré dans un espace privé puis supprimé' if corpus_temporaire else 'fichier local existant'}**.
- TF-IDF existant transformé, SVD 100 dimensions ajustée sur le train uniquement, puis normalisation L2.
- Word2Vec existant, moyenne des mots connus, puis normalisation L2.
- Échantillon commun de {NB_DOCUMENTS} documents train sélectionné sans labels, `random_state={SEED}`.
- Distance exclusivement euclidienne ; Ward respecte donc sa contrainte métrique.
- Un vecteur condensé de **{n_distances:,} distances**, environ **{memoire_condensee:.2f} Mio**, est construit par représentation et réutilisé par arbre.
- Un arbre est construit par représentation et linkage, puis réutilisé pour k={list(K_VALEURS)}.
- `fcluster(..., criterion="maxclust")` peut produire moins de k groupes en cas d'égalités ; le nombre effectif est toujours vérifié.
- Partition éligible : nombre exact de clusters, au moins {MIN_CLUSTER_ABSOLU} documents et {MIN_CLUSTER_PROPORTION:.1f} % dans le plus petit cluster.
- Sélection : silhouette principale ; à moins de {TOLERANCE_SILHOUETTE:.3f} du maximum, corrélation cophénétique,
  part du plus petit cluster, plus petit k, puis priorité déterministe du linkage.
- Aucun label original n'intervient avant la sélection.

## 3. Qualité des arbres
{tableau_markdown(table_arbres, decimales=4)}

La corrélation cophénétique mesure la fidélité de l'arbre aux distances d'origine ; elle ne mesure pas la qualité
sémantique ou clinique des groupes.

## 4. Résultats des coupes
{tableau_markdown(table_publication, decimales=4)}

Les colonnes `Clusters effectifs`, `Nombre exact` et `Égalité` empêchent d'assimiler automatiquement une demande k
à une partition réellement composée de k groupes. Une partition dégénérée est signalée et exclue de la sélection.

![Sélection CAH](../figures/08_selection_cah.png)

## 5. Configurations retenues
{chr(10).join(justifications)}

Les silhouettes faibles ne prouvent pas une séparation nette. Les interprétations scientifiques définitives doivent
être validées par les membres du groupe.

## 6. Dendrogrammes tronqués
![Dendrogrammes](../figures/08_dendrogrammes.png)

Les dendrogrammes n'affichent aucun document ni identifiant. Le trait horizontal reprend le seuil calculé entre les
fusions encadrant la coupe. En cas d'égalité des hauteurs, le seuil est marqué ambigu et la limitation est signalée.

## 7. Évaluation externe sur l'échantillon d'ajustement
{tableau_markdown(pd.DataFrame(evaluations), decimales=4)}

Cette évaluation ARI/NMI est **exploratoire sur les mêmes 2 000 documents ayant servi à construire l'arbre**. Elle
n'est pas une évaluation indépendante sur le test et n'intervient pas dans la sélection.

### Distributions clusters × labels (petits effectifs et valeurs complémentaires masqués)
{distributions_md}

Lorsqu'une cellule contient entre 1 et {SEUIL_CELLULE - 1} documents, cette cellule, l'autre cellule de la ligne,
le total et le pourcentage sont masqués afin d'empêcher une reconstruction directe par soustraction.

## 8. Profils lexicaux agrégés
Termes présents dans au moins 20 documents train et filtrés selon les règles P3.2. Aucun texte réel n'est publié.

{profils_md}

## 9. Comparaison contrôlée CAH / K-means
{tableau_markdown(table_comparaison, decimales=4)}

![Comparaison contrôlée](../figures/08_comparaison_kmeans_cah.png)

- Scénario `k=3 fixé` : les deux méthodes utilisent k=3 sur les mêmes 2 000 documents et le même espace.
- Scénario `sélections internes` : chaque méthode utilise sa configuration retenue sans labels.
- `ARI CAH/K-means` compare les partitions sans dépendre de la numérotation des clusters.
- Les temps CAH incluent la construction de l'arbre réutilisable ; les temps K-means correspondent à un ajustement
  `n_init=20`. Ils décrivent cette exécution contrôlée et non le protocole historique sur tout le train.
- Les résultats historiques P3.2 restent documentés séparément dans `07_kmeans_clustering.md` et ne sont pas remplacés.

## 10. Tests et intégrité
- Les tests CAH sont indépendants du calcul : `python -m unittest discover -s tests -p "test_cah_clustering.py" -v`.
- Les 37 tests P3.1/P3.2 sont exécutés séparément comme tests de non-régression.
- Nombre réel de clusters, égalités, partitions dégénérées, échantillon sans labels, comparaison contrôlée,
  mémoire, autonomie et confidentialité sont vérifiés.
- Aucun arbre, modèle, matrice de distance, représentation ou affectation individuelle n'est sauvegardé.
- Les {len(chemins_modeles)} artefacts existants sont inchangés.
- Durée totale : **{duree_totale:.2f} s**.

## 11. Limites
1. La CAH est quadratique et limitée à un échantillon de {NB_DOCUMENTS} documents.
2. Les égalités de distance peuvent rendre une coupe horizontale ambiguë ou produire moins de k groupes.
3. Single linkage est sensible aux chaînes de points et aux clusters déséquilibrés.
4. Ward optimise une inertie euclidienne ; les autres linkages répondent à des critères différents.
5. La SVD, la moyenne Word2Vec et la normalisation modifient la géométrie des textes.
6. L'évaluation externe porte sur l'échantillon d'ajustement et utilise des labels non documentés officiellement.
7. Les faibles silhouettes ne démontrent pas des thèmes nettement séparés.
8. Les profils lexicaux peuvent refléter des artefacts ou des différences de source.

## 12. Reproduction
```bash
.venv/bin/python -m unittest discover -s tests -p "test_cah_clustering.py" -v
.venv/bin/python src/08_cah_clustering.py
```

Si le corpus prétraité est absent, il est régénéré dans un répertoire privé temporaire puis supprimé.
"""
    ecrire_rapport("08_cah_clustering.md", rapport)
    controle_threads.restore_original_limits()
    log.info("P3.3 terminée en %.2f s ; aucun contenu individuel exporté.", duree_totale)


if __name__ == "__main__":
    main()
