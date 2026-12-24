"""Orchestrateur du pipeline NLP et Text Mining du Groupe 7.

Utilisation :
    python main.py              # exécute les étapes 01 à 08
    python main.py --depuis 3   # reprend à partir de l'étape 03
    python main.py --depuis 6   # exécute seulement les analyses P3

Chaque étape est lancée dans un sous-processus. Le pipeline vérifie ses prérequis
et s'arrête à la première erreur.

Garde-fou éthique : étude expérimentale de classification de textes, sans diagnostic
médical, sans profilage individuel et sans conseil médical automatisé.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent
ETAPES = [
    ("Analyse exploratoire", "01_eda_dataset.py"),
    ("Prétraitement", "02_preprocessing.py"),
    ("Vectorisation", "03_vectorization.py"),
    ("Classification supervisée", "04_classification_eval.py"),
    ("Analyse des résultats", "05_results_analysis.py"),
    ("Similarité textuelle", "06_text_similarity.py"),
    ("K-means", "07_kmeans_clustering.py"),
    ("CAH", "08_cah_clustering.py"),
]

CHEMIN_PRETRAITE = RACINE / "outputs" / "data_preprocessed.csv"
DOSSIER_MODELES = RACINE / "outputs" / "models"
DOSSIER_RAPPORTS = RACINE / "outputs" / "reports"

ARTEFACTS_REPRESENTATIONS = [
    DOSSIER_MODELES / "tfidf_vectorizer.joblib",
    DOSSIER_MODELES / "word2vec.model",
    DOSSIER_MODELES / "split_ids.joblib",
]


def localiser_dataset() -> Path | None:
    """Retourne le premier emplacement local connu du corpus brut."""
    for chemin in (
        RACINE / "mental_health.csv",
        RACINE / "data" / "mental_health.csv",
        RACINE / "archive" / "mental_health.csv",
    ):
        if chemin.is_file():
            return chemin
    return None


def prerequis_manquants(numero: int) -> list[str]:
    """Liste les prérequis absents avant une étape donnée."""
    manquants = []
    script = RACINE / "src" / ETAPES[numero - 1][1]
    if not script.is_file():
        manquants.append(f"script absent : {script.relative_to(RACINE)}")

    dataset = localiser_dataset()
    if numero in (1, 2) and dataset is None:
        manquants.append("dataset absent : placer mental_health.csv dans data/")

    if numero == 3 and not CHEMIN_PRETRAITE.is_file():
        manquants.append("outputs/data_preprocessed.csv absent : exécuter d'abord l'étape 2")

    if numero == 4:
        if not CHEMIN_PRETRAITE.is_file():
            manquants.append("outputs/data_preprocessed.csv absent : exécuter d'abord l'étape 2")
        for chemin in ARTEFACTS_REPRESENTATIONS:
            if not chemin.is_file():
                manquants.append(f"artefact absent : {chemin.relative_to(RACINE)}")
        chemin_bow = DOSSIER_MODELES / "bow_vectorizer.joblib"
        if not chemin_bow.is_file():
            manquants.append(f"artefact absent : {chemin_bow.relative_to(RACINE)}")

    if numero == 5:
        if not CHEMIN_PRETRAITE.is_file():
            manquants.append("outputs/data_preprocessed.csv absent : exécuter d'abord l'étape 2")
        for chemin in (
            DOSSIER_RAPPORTS / "04_metriques_brutes.csv",
            DOSSIER_RAPPORTS / "04_predictions_test.csv",
        ):
            if not chemin.is_file():
                manquants.append(f"sortie absente : {chemin.relative_to(RACINE)}")

    if numero in (6, 7, 8):
        # Les étapes 7 et 8 réutilisent des fonctions des étapes P3 précédentes.
        for dependance in range(6, numero):
            chemin_dependance = RACINE / "src" / ETAPES[dependance - 1][1]
            if not chemin_dependance.is_file():
                manquants.append(f"script dépendant absent : {chemin_dependance.relative_to(RACINE)}")
        for chemin in ARTEFACTS_REPRESENTATIONS:
            if not chemin.is_file():
                manquants.append(f"artefact absent : {chemin.relative_to(RACINE)}")
        # Les étapes P3 utilisent le corpus prétraité existant. À défaut, elles le
        # régénèrent dans un espace temporaire privé à partir du corpus brut.
        if not CHEMIN_PRETRAITE.is_file() and dataset is None:
            manquants.append(
                "corpus indisponible : fournir outputs/data_preprocessed.csv ou data/mental_health.csv"
            )

    return manquants


def main() -> int:
    parseur = argparse.ArgumentParser(description="Exécute le pipeline NLP et Text Mining complet du Groupe 7.")
    parseur.add_argument(
        "--depuis",
        type=int,
        default=1,
        choices=range(1, len(ETAPES) + 1),
        help="numéro de l'étape de départ (1 à 8)",
    )
    args = parseur.parse_args()

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    debut = time.perf_counter()
    for numero, (nom, script) in enumerate(ETAPES, start=1):
        if numero < args.depuis:
            continue

        manquants = prerequis_manquants(numero)
        if manquants:
            print(f"\nPRÉREQUIS MANQUANTS avant l'étape {numero} ({nom}) :", file=sys.stderr)
            for message in manquants:
                print(f"  - {message}", file=sys.stderr)
            print("Pipeline interrompu sans lancer l'étape.", file=sys.stderr)
            return 2

        if numero in (6, 7, 8) and not CHEMIN_PRETRAITE.is_file():
            print(
                "Information : le corpus prétraité est absent ; l'étape utilisera "
                "une copie temporaire privée, automatiquement supprimée.",
                flush=True,
            )

        print(
            f"\n{'=' * 78}\nÉTAPE {numero}/{len(ETAPES)} : {nom} ({script})\n{'=' * 78}",
            flush=True,
        )
        t0 = time.perf_counter()
        resultat = subprocess.run(
            [sys.executable, str(RACINE / "src" / script)],
            cwd=RACINE,
            env=env,
        )
        if resultat.returncode != 0:
            print(
                f"\nÉCHEC à l'étape {numero} ({script}), code de sortie "
                f"{resultat.returncode}. Pipeline interrompu.",
                file=sys.stderr,
            )
            return resultat.returncode
        print(f"Étape {numero} terminée en {time.perf_counter() - t0:.1f} s.", flush=True)

    print(f"\nPipeline terminé avec succès en {time.perf_counter() - debut:.1f} s.")
    print("Résultats : outputs/figures, outputs/models, outputs/reports")
    return 0


if __name__ == "__main__":
    sys.exit(main())
