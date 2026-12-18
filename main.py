"""Script principal : relance proprement tout le pipeline (Groupe 7 : Wellbeing Text Analytics, Membre 1).

Utilisation :
    python main.py              # exécute les étapes 01 à 05
    python main.py --depuis 3   # reprend à partir de l'étape 03

Chaque étape est lancée dans un sous-processus ; le pipeline s'arrête à la première erreur.

Garde-fou éthique : étude expérimentale de classification de textes, sans diagnostic médical,
sans profilage individuel et sans conseil médical automatisé.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent
ETAPES = [
    "01_eda_dataset.py",
    "02_preprocessing.py",
    "03_vectorization.py",
    "04_classification_eval.py",
    "05_results_analysis.py",
]


def main() -> int:
    parseur = argparse.ArgumentParser(description="Exécute le pipeline complet du Membre 1.")
    parseur.add_argument("--depuis", type=int, default=1, choices=range(1, len(ETAPES) + 1),
                         help="numéro de l'étape de départ (1 à 5)")
    args = parseur.parse_args()

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    debut = time.perf_counter()
    for numero, script in enumerate(ETAPES, start=1):
        if numero < args.depuis:
            continue
        print(f"\n{'=' * 78}\nÉTAPE {numero}/{len(ETAPES)} : {script}\n{'=' * 78}", flush=True)
        t0 = time.perf_counter()
        resultat = subprocess.run([sys.executable, str(RACINE / "src" / script)], cwd=RACINE, env=env)
        if resultat.returncode != 0:
            print(f"\nÉCHEC à l'étape {numero} ({script}), code de sortie {resultat.returncode}. Pipeline interrompu.")
            return resultat.returncode
        print(f"Étape {numero} terminée en {time.perf_counter() - t0:.1f} s.", flush=True)

    print(f"\nPipeline terminé avec succès en {time.perf_counter() - debut:.1f} s.")
    print("Résultats : outputs/figures, outputs/models, outputs/reports")
    return 0


if __name__ == "__main__":
    sys.exit(main())
