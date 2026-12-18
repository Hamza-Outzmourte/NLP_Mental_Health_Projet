# Wellbeing Text Analytics (Groupe 7)

FST Marrakech · IRSI 3 · NLP & Web Analytics · Dr. Zineb BOUSBAA

**Membres :** OUTZMOURTE Hamza (Membre 1) · BELEFQIH Mohammed (Membre 2)

> Étude expérimentale de classification de textes : aucun diagnostic médical, aucun profilage individuel, aucun conseil médical automatisé.

## Installation
Prérequis : Python 3.12 et git.

```bash
git clone https://github.com/Hamza-Outzmourte/NLP_Mental_Health_Projet.git
cd NLP_Mental_Health_Projet
python -m venv .venv
```

Activer l'environnement :
```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

Installer les dépendances :
```bash
pip install -r requirements.txt
```

## Exécution
Tout le pipeline (environ 4 minutes) :
```bash
python main.py
```

Reprendre à partir d'une étape (1 à 5) :
```bash
python main.py --depuis 3
```

Étape par étape, dans l'ordre :
```bash
python src/01_eda_dataset.py
python src/02_preprocessing.py
python src/03_vectorization.py
python src/04_classification_eval.py
python src/05_results_analysis.py
```

Notebook (à ouvrir depuis la racine du projet) :
```bash
pip install notebook
jupyter notebook pipeline.ipynb
```

## Sorties
Les résultats sont écrits dans `outputs/figures/`, `outputs/reports/` et `outputs/models/`.
