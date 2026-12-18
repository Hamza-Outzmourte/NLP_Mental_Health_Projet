"""Tâches 4 et 5 : classification supervisée binaire et évaluation.

Combinaisons évaluées (représentation x modèle) :
    BoW      : MultinomialNB, KNN (cosinus), LogisticRegression
    TF-IDF   : MultinomialNB, KNN (cosinus), LogisticRegression
    Word2Vec : GaussianNB,    KNN (cosinus), LogisticRegression

ANTI-FUITE : le split 80/20 stratifié est le même que celui de 03_vectorization.py (contrôle explicite des
identifiants). Les vectoriseurs et le modèle Word2Vec rechargés ont été ajustés uniquement sur le train.

Entrées : outputs/data_preprocessed.csv, outputs/models/*
Sorties : outputs/reports/04_metriques_brutes.csv, outputs/reports/04_predictions_test.csv,
          outputs/models/clf_<representation>_<modele>.joblib,
          outputs/figures/04_cm_<representation>_<modele>.png et 04_matrices_confusion_grille.png
"""
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

from utils import (
    DOSSIER_MODELES,
    DOSSIER_RAPPORTS,
    NOMS_CLASSES,
    SEED,
    charger_corpus_pretraite,
    creer_dossiers,
    matrice_word2vec,
    obtenir_logger,
    sauvegarder_figure,
    separer_train_test,
    tokens_depuis_chaine,
)

log = obtenir_logger("04_classification")
ETIQUETTES = [NOMS_CLASSES[0], NOMS_CLASSES[1]]


def construire_modeles(representation: str) -> dict:
    """Modèles à évaluer pour une représentation donnée (spécifications de agent.md)."""
    bayes = GaussianNB() if representation == "Word2Vec" else MultinomialNB()
    nom_bayes = "GaussianNB" if representation == "Word2Vec" else "MultinomialNB"
    return {
        nom_bayes: bayes,
        # KNN : distance cosinus, recherche exhaustive (« brute ») : la seule option exacte avec cette métrique
        "KNN (k=5, cosinus)": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute", n_jobs=-1),
        "Régression logistique": LogisticRegression(max_iter=1000, random_state=SEED),
    }


def calculer_metriques(y_vrai, y_pred) -> dict:
    """Accuracy, Precision, Recall et F1 (classe 1 et macro)."""
    return {
        "Accuracy": accuracy_score(y_vrai, y_pred),
        "Precision (classe 1)": precision_score(y_vrai, y_pred, pos_label=1, zero_division=0),
        "Precision (macro)": precision_score(y_vrai, y_pred, average="macro", zero_division=0),
        "Recall (classe 1)": recall_score(y_vrai, y_pred, pos_label=1, zero_division=0),
        "Recall (macro)": recall_score(y_vrai, y_pred, average="macro", zero_division=0),
        "F1 (classe 1)": f1_score(y_vrai, y_pred, pos_label=1, zero_division=0),
        "F1 (macro)": f1_score(y_vrai, y_pred, average="macro", zero_division=0),
    }


def tracer_matrice(ax, matrice: np.ndarray, titre: str) -> None:
    """Heatmap avec effectifs et pourcentages par ligne (par classe réelle)."""
    pourcents = matrice / matrice.sum(axis=1, keepdims=True) * 100
    annotations = np.array(
        [[f"{matrice[i, j]}\n({pourcents[i, j]:.1f} %)" for j in range(2)] for i in range(2)]
    )
    sns.heatmap(pourcents, annot=annotations, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                xticklabels=ETIQUETTES, yticklabels=ETIQUETTES, ax=ax, annot_kws={"fontsize": 11})
    ax.set_title(titre, fontsize=11)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")


def nom_fichier(representation: str, modele: str) -> str:
    """Nom de fichier sûr (sans espaces, accents ni caractères spéciaux)."""
    brut = f"{representation}_{modele}".lower()
    for ancien, nouveau in {" ": "_", "(": "", ")": "", ",": "", "=": "", "é": "e", "è": "e"}.items():
        brut = brut.replace(ancien, nouveau)
    return brut


def main() -> None:
    creer_dossiers()
    df = charger_corpus_pretraite()

    # ------------------------------------------------------------------ #
    # 1. Split : identique à celui du script 03, effectué avant toute vectorisation
    # ------------------------------------------------------------------ #
    train_df, test_df = separer_train_test(df)
    ids_03 = joblib.load(DOSSIER_MODELES / "split_ids.joblib")
    assert train_df["id_origine"].tolist() == ids_03["train"], "Split train différent de celui du script 03"
    assert test_df["id_origine"].tolist() == ids_03["test"], "Split test différent de celui du script 03"
    log.info("Split vérifié identique à 03 : train = %d, test = %d", len(train_df), len(test_df))
    y_train, y_test = train_df["label"].to_numpy(), test_df["label"].to_numpy()

    # ------------------------------------------------------------------ #
    # 2. Matrices de caractéristiques (modèles ajustés sur le train, rechargés)
    # ------------------------------------------------------------------ #
    bow = joblib.load(DOSSIER_MODELES / "bow_vectorizer.joblib")
    tfidf = joblib.load(DOSSIER_MODELES / "tfidf_vectorizer.joblib")
    w2v = Word2Vec.load(str(DOSSIER_MODELES / "word2vec.model"))
    dim = w2v.vector_size
    vocab_train = {t for d in tokens_depuis_chaine(train_df["text_clean"]) for t in d}
    assert set(w2v.wv.key_to_index) <= vocab_train, "Fuite : Word2Vec connaît des mots absents du train"

    X_w2v_train, _ = matrice_word2vec(tokens_depuis_chaine(train_df["text_clean"]), w2v.wv, dim)
    X_w2v_test, _ = matrice_word2vec(tokens_depuis_chaine(test_df["text_clean"]), w2v.wv, dim)
    representations = {
        "BoW": (bow.transform(train_df["text_clean"]), bow.transform(test_df["text_clean"])),
        "TF-IDF": (tfidf.transform(train_df["text_clean"]), tfidf.transform(test_df["text_clean"])),
        "Word2Vec": (X_w2v_train, X_w2v_test),
    }

    # ------------------------------------------------------------------ #
    # 3. Entraînement et évaluation de chaque combinaison
    # ------------------------------------------------------------------ #
    resultats, predictions, matrices = [], {"id_origine": test_df["id_origine"].to_numpy(), "y_vrai": y_test}, {}
    for representation, (X_train, X_test) in representations.items():
        for nom_modele, modele in construire_modeles(representation).items():
            log.info("Entraînement : %s x %s ...", representation, nom_modele)
            t0 = time.perf_counter()
            modele.fit(X_train, y_train)
            t_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            y_pred = modele.predict(X_test)
            t_pred = time.perf_counter() - t0

            metriques = calculer_metriques(y_test, y_pred)
            resultats.append({"Représentation": representation, "Modèle": nom_modele, **metriques,
                              "Temps entraînement (s)": t_fit, "Temps prédiction (s)": t_pred})
            log.info("  Accuracy = %.4f | F1 classe 1 = %.4f | F1 macro = %.4f | entraînement %.1f s | prédiction %.1f s",
                     metriques["Accuracy"], metriques["F1 (classe 1)"], metriques["F1 (macro)"], t_fit, t_pred)

            matrice = confusion_matrix(y_test, y_pred, labels=[0, 1])
            matrices[(representation, nom_modele)] = matrice
            predictions[f"{representation} | {nom_modele}"] = y_pred
            slug = nom_fichier(representation, nom_modele)
            joblib.dump(modele, DOSSIER_MODELES / f"clf_{slug}.joblib")

            fig, ax = plt.subplots(figsize=(5.6, 4.8))
            tracer_matrice(ax, matrice, f"Matrice de confusion\n{representation} x {nom_modele}")
            sauvegarder_figure(fig, f"04_cm_{slug}.png")

    # ------------------------------------------------------------------ #
    # 4. Grille récapitulative des matrices de confusion
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    for ax, ((representation, nom_modele), matrice) in zip(axes.ravel(), matrices.items()):
        tracer_matrice(ax, matrice, f"{representation} x {nom_modele}")
    fig.suptitle("Matrices de confusion (jeu de test, pourcentages par classe réelle)", fontsize=15)
    fig.tight_layout()
    sauvegarder_figure(fig, "04_matrices_confusion_grille.png")

    # ------------------------------------------------------------------ #
    # 5. Sauvegarde des métriques et des prédictions (utilisées par le script 05)
    # ------------------------------------------------------------------ #
    metriques_df = pd.DataFrame(resultats)
    metriques_df.to_csv(DOSSIER_RAPPORTS / "04_metriques_brutes.csv", index=False, encoding="utf-8")
    pd.DataFrame(predictions).to_csv(DOSSIER_RAPPORTS / "04_predictions_test.csv", index=False, encoding="utf-8")
    colonnes = ["Représentation", "Modèle", "Accuracy", "F1 (classe 1)", "F1 (macro)"]
    log.info("Résumé :\n%s", metriques_df[colonnes].round(4).to_string(index=False))
    log.info("Étape 04 terminée.")


if __name__ == "__main__":
    main()
