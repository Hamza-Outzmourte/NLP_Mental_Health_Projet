# Wellbeing Text Analytics (Groupe 7)

FST Marrakech · IRSI 3 · NLP & Web Analytics · Dr. Zineb BOUSBAA

**Membres :** OUTZMOURTE Hamza (Membre 1) · BELEFQIH Mohammed (Membre 2)

> Étude expérimentale de classification de textes : aucun diagnostic médical, aucun profilage individuel, aucun conseil médical automatisé.

## Jeu de données
Le projet utilise **Mental Health Corpus**, publié par **Reihaneh Namdari** en 2023 sur [Kaggle](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus). Kaggle déclare la licence [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.fr) et désigne le dataset [`joangaes/depression`](https://huggingface.co/datasets/joangaes/depression) comme source.

Le fichier local contient des textes en anglais et des labels binaires. Le pipeline supprime les doublons, nettoie les résidus HTML, URL et caractères non alphabétiques, effectue la tokenisation, filtre les stop words anglais en conservant les négations utiles, puis applique une lemmatisation WordNet. Les représentations BoW, TF-IDF et Word2Vec sont apprises après la séparation apprentissage/test.

> **Avertissement de contenu.** Le corpus peut contenir des textes personnels relatifs à la détresse psychologique et à d'autres sujets sensibles. Il doit être traité localement et ne doit pas être utilisé pour évaluer une personne. Les méthodes de collecte, d'annotation, le consentement des auteurs des textes et la signification officielle exacte des labels ne sont pas documentés dans les sources accessibles.

La licence déclarée par Kaggle ne garantit pas que tous les droits relatifs aux publications d'origine sont couverts. Les transformations appliquées par le pipeline sont documentées dans la [Data Card](docs/data_card.md).

Le dataset brut n'est pas inclus dans les futurs commits. Pour exécuter le pipeline :
1. télécharger `mental_health.csv` depuis la [page officielle Kaggle](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus) en respectant les conditions de la plateforme et de la licence ;
2. placer le fichier localement dans `data/mental_health.csv` ;
3. ne pas l'ajouter à Git ni le transmettre à un service externe.

Les modèles sont générés localement dans `outputs/models/` et les prédictions individuelles dans `outputs/reports/04_predictions_test.csv`. Ces chemins sont ignorés par Git. Les rapports suivis publient uniquement des statistiques agrégées et les exemples du notebook sont fictifs.

Le retrait du dataset et des prédictions de la version courante ne les supprime pas des anciens commits. Aucune réécriture de l'historique n'est réalisée. La visibilité du dépôt distant est gérée manuellement par son propriétaire et ne doit pas être déduite de cette documentation.

Documents du projet :
- [Data Card du corpus](docs/data_card.md)
- [Éthique et gouvernance des données](docs/ethics_and_data_governance.md)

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

Similarité textuelle autonome (P3.1), avec `data/mental_health.csv` et les artefacts de l'étape 3 disponibles localement :
```bash
.venv/bin/python -m unittest discover -s tests -p "test_text_similarity.py" -v
.venv/bin/python src/06_text_similarity.py
```
Cette étape recharge TF-IDF, Word2Vec et le split existants sans réentraînement. Elle compare 500 requêtes du test à 2 000 références du train et ne publie aucun texte ni voisin réel du corpus. Si `outputs/data_preprocessed.csv` est absent, le script le régénère dans un répertoire privé temporaire, le charge en mémoire puis le supprime automatiquement.

K-means autonome (P3.2), sans sauvegarde de nouveaux modèles :
```bash
.venv/bin/python -m unittest discover -s tests -p "test_kmeans_clustering.py" -v
.venv/bin/python src/07_kmeans_clustering.py
```
Cette étape sélectionne `k` sur le train pour TF-IDF + SVD et Word2Vec, puis produit uniquement des métriques, profils lexicaux et visualisations agrégés. Elle ne publie aucun texte, identifiant, membre de cluster ou coordonnée individuelle.

CAH autonome (P3.3), sur un échantillon commun de 2 000 documents train :
```bash
.venv/bin/python -m unittest discover -s tests -p "test_cah_clustering.py" -v
.venv/bin/python src/08_cah_clustering.py
```
Cette étape compare Ward, Single, Complete et Average avec la distance euclidienne, vérifie le nombre effectif de clusters et compare la CAH à K-means sur les mêmes documents. Les dendrogrammes sont tronqués et ne contiennent aucun identifiant ou texte réel.

Notebook (à ouvrir depuis la racine du projet) :
```bash
pip install notebook
jupyter notebook pipeline.ipynb
```

## Sorties
Les résultats sont écrits dans `outputs/figures/`, `outputs/reports/` et `outputs/models/`.
