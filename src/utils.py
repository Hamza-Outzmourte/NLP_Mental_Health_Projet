"""Utilitaires communs au pipeline (Groupe 7 : Wellbeing Text Analytics, Membre 1).

Ce module centralise : les chemins, la graine aléatoire, le split train/test unique,
l'agrégation Word2Vec, le téléchargement des ressources NLTK et quelques aides
d'affichage. Il évite de dupliquer ce code dans les cinq scripts numérotés.

Garde-fou éthique : ce projet est une étude expérimentale de classification de textes.
Il ne produit aucun diagnostic médical, aucun profilage individuel et aucun conseil.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rendu sans interface graphique
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

# --------------------------------------------------------------------------- #
# Constantes globales
# --------------------------------------------------------------------------- #
SEED = 42
TEST_SIZE = 0.2

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_SORTIES = RACINE / "outputs"
DOSSIER_FIGURES = DOSSIER_SORTIES / "figures"
DOSSIER_MODELES = DOSSIER_SORTIES / "models"
DOSSIER_RAPPORTS = DOSSIER_SORTIES / "reports"
CHEMIN_PRETRAITE = DOSSIER_SORTIES / "data_preprocessed.csv"

NOMS_CLASSES = {0: "0 : Bien-être / Neutre", 1: "1 : Détresse"}

GARDE_FOU_ETHIQUE = (
    "> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude "
    "expérimentale de classification de textes (analyse linguistique et thématique "
    "globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et "
    "aucun conseil médical automatisé. Les classes `0` et `1` décrivent des "
    "publications publiques, pas l'état de leurs auteurs."
)


# --------------------------------------------------------------------------- #
# Environnement, journalisation, dossiers
# --------------------------------------------------------------------------- #
def configurer_console() -> None:
    """Force l'UTF-8 sur la sortie standard (accents français sous Windows)."""
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8")


def obtenir_logger(nom: str) -> logging.Logger:
    """Retourne un logger console en français."""
    configurer_console()
    logger = logging.getLogger(nom)
    if not logger.handlers:
        gestionnaire = logging.StreamHandler(sys.stdout)
        gestionnaire.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(gestionnaire)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def creer_dossiers() -> None:
    """Crée l'arborescence de sortie si nécessaire."""
    for dossier in (DOSSIER_DATA, DOSSIER_FIGURES, DOSSIER_MODELES, DOSSIER_RAPPORTS):
        dossier.mkdir(parents=True, exist_ok=True)


def localiser_dataset(logger: logging.Logger | None = None) -> Path:
    """Cherche `mental_health.csv` à la racine, dans `data/`, puis dans `archive/`."""
    candidats = [
        RACINE / "mental_health.csv",
        DOSSIER_DATA / "mental_health.csv",
        RACINE / "archive" / "mental_health.csv",  # emplacement d'origine constaté
    ]
    for chemin in candidats:
        if chemin.exists():
            if logger:
                logger.info("Dataset trouvé : %s", chemin.relative_to(RACINE))
            return chemin
    raise FileNotFoundError(
        "mental_health.csv introuvable. Emplacements testés : "
        + ", ".join(str(c.relative_to(RACINE)) for c in candidats)
    )


def assurer_ressources_nltk(logger: logging.Logger | None = None) -> None:
    """Télécharge silencieusement les ressources NLTK manquantes."""
    import nltk

    ressources = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    for nom, chemin in ressources.items():
        present = False
        for variante in (chemin, chemin + ".zip"):
            try:
                nltk.data.find(variante)
                present = True
                break
            except LookupError:
                continue
        if not present:
            if logger:
                logger.info("Téléchargement de la ressource NLTK '%s'...", nom)
            nltk.download(nom, quiet=True)


# --------------------------------------------------------------------------- #
# Données et split train/test (point unique de vérité)
# --------------------------------------------------------------------------- #
def charger_corpus_pretraite() -> pd.DataFrame:
    """Charge le corpus nettoyé produit par `02_preprocessing.py`."""
    if not CHEMIN_PRETRAITE.exists():
        raise FileNotFoundError(
            f"{CHEMIN_PRETRAITE} introuvable : exécuter d'abord src/02_preprocessing.py"
        )
    # keep_default_na=False : évite que des textes comme "nan" ou "null" deviennent NaN
    return pd.read_csv(CHEMIN_PRETRAITE, keep_default_na=False)


def separer_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split 80/20 stratifié, appelé AVANT tout apprentissage de vectoriseur.

    Les scripts 03 et 04 appellent cette même fonction : le split est donc identique.
    """
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def tokens_depuis_chaine(serie: pd.Series) -> list[list[str]]:
    """Convertit une colonne de tokens séparés par des espaces en listes de tokens."""
    return [chaine.split() for chaine in serie]


# --------------------------------------------------------------------------- #
# Word2Vec : représentation d'un document par moyenne des vecteurs de mots
# --------------------------------------------------------------------------- #
def matrice_word2vec(documents: list[list[str]], vecteurs, dimension: int) -> tuple[np.ndarray, int]:
    """Moyenne des vecteurs des mots connus de chaque document.

    Les mots hors vocabulaire sont ignorés. Un document sans aucun mot connu reçoit
    un vecteur nul. Retourne la matrice et le nombre de documents à vecteur nul.
    """
    matrice = np.zeros((len(documents), dimension), dtype=np.float32)
    nb_nuls = 0
    for i, tokens in enumerate(documents):
        connus = [t for t in tokens if t in vecteurs.key_to_index]
        if connus:
            matrice[i] = vecteurs[connus].mean(axis=0)
        else:
            nb_nuls += 1
    return matrice, nb_nuls


# --------------------------------------------------------------------------- #
# Rapports et figures
# --------------------------------------------------------------------------- #
def tableau_markdown(df: pd.DataFrame, index: bool = False, decimales: int = 4) -> str:
    """Convertit un DataFrame en tableau Markdown (sans dépendance à `tabulate`)."""
    tableau = df.reset_index() if index else df
    entetes = [str(c) for c in tableau.columns]
    lignes = ["| " + " | ".join(entetes) + " |", "|" + "|".join(["---"] * len(entetes)) + "|"]
    for ligne in tableau.itertuples(index=False, name=None):  # conserve le type de chaque colonne
        cellules = []
        for valeur in ligne:
            if isinstance(valeur, (float, np.floating)):
                cellules.append(f"{valeur:.{decimales}f}")
            else:
                cellules.append(str(valeur).replace("|", "\\|"))
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def extrait(texte: str, longueur: int = 220) -> str:
    """Raccourcit un texte pour l'affichage dans un rapport."""
    texte = " ".join(str(texte).split())
    return texte if len(texte) <= longueur else texte[:longueur].rstrip() + " [...]"


def sauvegarder_figure(fig: plt.Figure, nom_fichier: str) -> Path:
    """Enregistre une figure PNG à 300 dpi dans `outputs/figures/`."""
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_FIGURES / nom_fichier
    fig.savefig(chemin, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return chemin


def ecrire_rapport(nom_fichier: str, contenu: str) -> Path:
    """Écrit un rapport Markdown UTF-8 dans `outputs/reports/`."""
    DOSSIER_RAPPORTS.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_RAPPORTS / nom_fichier
    chemin.write_text(contenu, encoding="utf-8")
    return chemin
