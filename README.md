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
1. télécharger `mental_health.csv` depuis la [page officielle Kaggle](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus) ;
2. placer le fichier dans `data/mental_health.csv` ;
3. ne pas l'ajouter à Git ni le transmettre à un service externe.

Les modèles sont générés localement dans `outputs/models/` et les prédictions individuelles dans `outputs/reports/04_predictions_test.csv`. Ces chemins sont ignorés par Git. Le retrait de ces fichiers de la version courante ne les supprime pas des anciens commits ; aucune réécriture de l'historique n'est réalisée.

Documents :
- [Data Card du corpus](docs/data_card.md)
- [Éthique et gouvernance des données](docs/ethics_and_data_governance.md)

## Installation
Prérequis : Python 3.12 et Git.

```bash
git clone https://github.com/Hamza-Outzmourte/NLP_Mental_Health_Projet.git
cd NLP_Mental_Health_Projet
python -m venv .venv
```

Activer l'environnement :

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

Pour le notebook :

```bash
python -m pip install notebook
```

## Architecture du pipeline à huit étapes

| Étape | Script | Fonction |
|---:|---|---|
| 1 | `01_eda_dataset.py` | Analyse exploratoire et statistiques agrégées |
| 2 | `02_preprocessing.py` | Nettoyage, tokenisation, stop words et lemmatisation |
| 3 | `03_vectorization.py` | BoW, TF-IDF et Word2Vec |
| 4 | `04_classification_eval.py` | Classification supervisée et matrices de confusion |
| 5 | `05_results_analysis.py` | Comparaison et analyse des modèles |
| 6 | `06_text_similarity.py` | Similarité cosinus TF-IDF / Word2Vec |
| 7 | `07_kmeans_clustering.py` | K-means et sélection de k |
| 8 | `08_cah_clustering.py` | CAH et comparaison contrôlée avec K-means |

Les étapes 6 à 8 réutilisent les artefacts produits à l'étape 3. Elles ne réentraînent ni TF-IDF ni Word2Vec. Si le corpus prétraité est absent lors d'une exécution autonome P3, il est régénéré dans un répertoire privé temporaire puis supprimé.

## Exécution

Pipeline complet :

```bash
python main.py
```

Reprendre à partir d'une étape entre 1 et 8 :

```bash
python main.py --depuis 3
python main.py --depuis 6  # analyses P3 sans réentraîner les modèles supervisés
python main.py --depuis 7
python main.py --depuis 8
```

Le pipeline vérifie les fichiers indispensables avant chaque étape et s'arrête avec un message explicite lorsqu'un prérequis manque.

### Exécution autonome

```bash
python src/01_eda_dataset.py
python src/02_preprocessing.py
python src/03_vectorization.py
python src/04_classification_eval.py
python src/05_results_analysis.py
python src/06_text_similarity.py
python src/07_kmeans_clustering.py
python src/08_cah_clustering.py
```

## Tests

Les tests sont indépendants des entraînements et ne sont pas lancés automatiquement par les scripts :

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Suites disponibles :
- `test_text_similarity.py` ;
- `test_kmeans_clustering.py` ;
- `test_cah_clustering.py` ;
- `test_pipeline_integration.py`.

Les quatre suites contiennent actuellement **63 tests** (21 similarité, 16 K-means, 18 CAH et 8 intégration).

## Notebook

```bash
jupyter notebook pipeline.ipynb
```

Le notebook suivi par Git reste sans sorties. Il contient huit sections pédagogiques et n'affiche aucun texte réel, voisin, identifiant ou membre de cluster. Une copie exécutée doit être contrôlée avant conservation et rester hors de Git.

## Sorties

- `outputs/figures/` : figures PNG agrégées ;
- `outputs/models/` : modèles et vectoriseurs locaux, ignorés par Git ;
- `outputs/reports/` : rapports Markdown et tableaux agrégés ;
- `outputs/reports/06_similarite_textuelle.md` : comparaison TF-IDF / Word2Vec ;
- `outputs/reports/07_kmeans_clustering.md` : K-means ;
- `outputs/reports/08_cah_clustering.md` : CAH et comparaison contrôlée.

Les prédictions individuelles et le corpus prétraité sont ignorés par Git.

## Durée et ressources

Sur la machine de validation (CPU 4 cœurs / 8 threads, 15 Gio de RAM) :

- pipeline complet à huit étapes : **4 min 03 s**, pic d'environ **2,48 Gio** ;
- reprise `--depuis 6` : **1 min 42 s**, pic d'environ **915 Mio** ;
- reprise `--depuis 7` : **1 min 35 s**, pic d'environ **915 Mio** ;
- reprise `--depuis 8` : **28 s**, pic d'environ **915 Mio** ;
- notebook complet exécuté en copie privée : **3 min 55 s**, pic d'environ **2,72 Gio**.

Le maximum du pipeline principal apparaît pendant la classification KNN. Les durées varient selon la plateforme et ne constituent pas des résultats scientifiques.

## Reproductibilité et résultats historiques

Les rapports et figures suivis constituent les références expérimentales validées. Une nouvelle exécution peut modifier les colonnes de durée et produire de faibles différences numériques selon la plateforme. Les métriques historiques de Hamza ne doivent pas être remplacées silencieusement lors d'une comparaison scientifique.
