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
- [Application locale P8–P9](docs/p8_local_app.md)
- [Web Analytics P9](docs/p9_web_analytics.md)
- [Comparaison Text Mining et LLM P10](docs/p10_classical_vs_llm.md)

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

## Application locale et Web Analytics

Démarrer Ollama dans un premier terminal :

```bash
"$HOME/.local/share/wellbeing-text-analytics/ollama/serve"
```

Préparer le lot synthétique P9, déterministe et idempotent :

```bash
./.venv/bin/python scripts/generate_p9_demo_events.py --days 14 --seed 7
```

Démarrer Streamlit dans un second terminal :

```bash
./.venv/bin/streamlit run app.py \
  --server.address 127.0.0.1 \
  --server.port 8501 \
  --browser.gatherUsageStats false \
  --server.headless true
```

URL locale : <http://127.0.0.1:8501>

La page Web Analytics calcule les KPI depuis une base SQLite locale. Elle sépare la collecte réelle des événements synthétiques et le mode Ollama réel de la simulation de développement. La base et ses fichiers auxiliaires sont ignorés par Git. Aucun texte, prompt, réponse, IP, embedding ou classe prédite individuelle n'est enregistré.

## Comparaison Text Mining et LLM — P10

P10 compare le meilleur système classique, TF-IDF + régression logistique, avec Qwen3 1.7B sur un échantillon commun de 100 textes du jeu de test historique. Aucun modèle n'est réentraîné.

```bash
# Préparation déterministe, sans génération
./.venv/bin/python src/p10_classical_llm_comparison.py prepare

# Exécution locale : au plus une tentative par identifiant
./.venv/bin/python src/p10_classical_llm_comparison.py run

# Reconstruction des agrégats sans appel Ollama
./.venv/bin/python src/p10_classical_llm_comparison.py summarize
```

Le manifeste et les prédictions individuelles restent dans `outputs/private/p10/`, ignoré par Git. Les rapports suivis sont uniquement agrégés. La convention `0 = Positif, 1 = Négatif` est opérationnelle au projet ; elle n'est ni une définition clinique vérifiée ni un diagnostic.

Résultats sur l'échantillon commun : accuracy 0,9100 et F1 macro 0,9100 pour le modèle classique ; accuracy 0,7400 et F1 macro 0,7362 pour Qwen3. Les 100 sorties Qwen sont valides. Ces résultats portent sur un seul échantillon de 100 textes et ne démontrent aucune supériorité générale.

## Tests

Les tests sont indépendants des entraînements et ne sont pas lancés automatiquement par les scripts :

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Suites principales :
- NLP et Text Mining : similarité, K-means, CAH et intégration du pipeline ;
- P5–P7 : client local, garde-fous, RAG et agent ;
- P8 : services et interface Streamlit ;
- P9 : SQLite, KPI, rétention, confidentialité, générateur et dashboard ;
- P10 : échantillonnage figé, parseur JSON, budget sans retry, métriques appariées et onglet agrégé.

Les tests P9 utilisent une base temporaire et le mock de développement. Ils ne lancent aucune génération Ollama.

Validation finale P10 : **11/11 tests ciblés** et **196/196 tests de régression** réussis ; `pip check` ne signale aucune dépendance cassée.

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
