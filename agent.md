# Agent Configuration — Projet Groupe 7 : Wellbeing Text Analytics (Membre 1)

> **Document historique non normatif.** Ce fichier décrit le cadre initial du pipeline et conserve des hypothèses anciennes sur les labels. La source de vérité actuelle est la [Data Card](docs/data_card.md) : la signification officielle des labels n’est pas vérifiée et la convention opérationnelle du projet est `0 = Positif`, `1 = Négatif`, sans portée clinique. Ce document ne doit pas être utilisé pour réinterpréter ou modifier les labels et prédictions historiques.

## 1. Contexte académique & Rôle
- **Établissement & Filière :** FST Marrakech — 3ème année IRSI (2026-2027)
- **Module :** NLP & Web Analytics (Enseignante : Dr. Zineb BOUSBAA)
- **Projet :** Groupe 7 — *Wellbeing Text Analytics* (Plateforme d'analyse thématique de textes relatifs au bien-être)
- **Responsable de cette partie :** Membre 1 — OUTZMOURTE Hamza
- **Langue de restitution :** Tous les commentaires de code, sorties console, titres/axes de graphiques, tableaux et rapports Markdown doivent être rédigés en **français**.

## 2. Garde-fou éthique obligatoire (Exigence Groupe 7)
- **Aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé.**
- Bien que les classes natives `0` et `1` distinguent l'absence ou la présence de détresse psychologique exprimée dans des publications publiques, ce travail constitue strictement une **étude expérimentale de classification de textes** (analyse linguistique et thématique globale) et non un outil clinique ou de détection individuelle.

## 3. Spécifications exactes du dataset (`mental_health.csv`)
- **Emplacement :** Vérifier automatiquement `./mental_health.csv` ou `./data/mental_health.csv`.
- **Dimensions :** 27 977 lignes × 2 colonnes (`text` : `object`/string, `label` : `int64`).
- **Qualité des données :** 0 valeur manquante ; **5 doublons exacts** (à identifier lors de l'EDA et à supprimer avant la séparation train/test).
- **Origine & Langue :** Corpus en **anglais** issu de publications informelles de réseaux sociaux / forums (type Reddit).
  - *Règle NLP critique :* Le prétraitement (stop words, lemmatisation) doit impérativement utiliser des ressources **anglaises** (`nltk` English / `spacy` `en_core_web_sm`), tandis que toute l'analyse et la restitution restent en **français**.
- **Définition exacte des classes cibles (`label` — classification binaire) :**
  - **`0` — Classe négative (Absence de détresse / Bien-être quotidien) :** **14 139 textes (50,54 %)**. Publications ordinaires de la vie quotidienne (recommandations musicales, études, sport, humour, discussions générales).
  - **`1` — Classe positive (Présence de détresse psychologique / crise) :** **13 838 textes (49,46 %)**. Publications exprimant une détresse émotionnelle, de la tristesse profonde, du désespoir ou des idées noires.
- **Équilibre & Bruit d'étiquetage :**
  - Le dataset est quasi équilibré (~50,5 % / 49,5 %), ce qui permet d'entraîner les classifieurs sans rééchantillonnage lourd.
  - Présence d'un léger **bruit d'étiquetage** lié au scraping web (quelques publications hors-sujet comme des enquêtes étudiantes apparaissent sous le label `1`), à documenter dans l'EDA et l'analyse des erreurs.

## 4. Architecture modulaire du projet Python
Respecter strictement cette structure et fixer `random_state=42` partout pour la reproductibilité :

```text
project/
├── data/
│   └── mental_health.csv
├── outputs/
│   ├── figures/          # Graphiques PNG haute résolution (300 dpi)
│   ├── models/           # Modèles et vectoriseurs entraînés (.joblib / .model)
│   └── reports/          # Tableaux CSV + rapports Markdown en français
├── src/
│   ├── 01_eda_dataset.py         # Tâche 1 : Présentation & statistiques descriptives du dataset
│   ├── 02_preprocessing.py       # Tâche 2 : Nettoyage, tokenisation, stop words, lemmatisation
│   ├── 03_vectorization.py       # Tâche 3 : Word2Vec (+ BoW & TF-IDF pour comparaison)
│   ├── 04_classification_eval.py # Tâches 4 & 5 : Entraînement, métriques & matrices de confusion
│   └── 05_results_analysis.py    # Tâche 6 : Comparaison des modèles & rapport d'interprétation
├── main.py                       # Script principal exécutant l'ensemble du pipeline
└── requirements.txt
```

## 5. Cahier des charges technique par script

1. **`src/01_eda_dataset.py` — Présentation du dataset :**
   - Documenter la source/nature du corpus, les dimensions, les colonnes, les types, les valeurs manquantes, les 5 doublons, la langue (anglais), le déséquilibre quasi nul (`0` vs `1`), le bruit d'étiquetage et les statistiques de longueur des textes (caractères et mots : min, médiane, moyenne, écart-type, max, P95) par classe.
   - Générer des graphiques de distribution (`outputs/figures/01_distribution_classes.png`, `outputs/figures/01_longueur_textes.png`) et un rapport `outputs/reports/01_presentation_dataset.md`.

2. **`src/02_preprocessing.py` — Prétraitement des textes :**
   - Supprimer les 5 doublons exacts (et les textes vides après nettoyage).
   - Pipeline : mise en minuscules, suppression des URLs, balises HTML, mentions, chiffres et caractères spéciaux/ponctuation, tokenisation, filtrage des stop words anglais (en conservant éventuellement les négations utiles ou en documentant le choix), lemmatisation (`WordNetLemmatizer`).
   - Afficher 3 exemples concrets *Avant / Après* et sauvegarder le corpus nettoyé (`outputs/data_preprocessed.parquet` ou `.csv`).

3. **`src/03_vectorization.py` — Représentation vectorielle :**
   - **Word2Vec** (`gensim.models.Word2Vec` entraîné uniquement sur le jeu d'entraînement tokenisé : `vector_size=100`, `window=5`, `min_count=2`, `sg=1` Skip-gram documenté) + agrégation par moyenne des vecteurs de mots pour représenter chaque document.
   - **BoW** (`CountVectorizer`) et **TF-IDF** (`TfidfVectorizer`) en complément (exigé par le cahier des charges commun pour comparer les représentations).
   - Vérifier la qualité sémantique de Word2Vec (`most_similar` sur des termes liés au bien-être, au sommeil, au stress et aux émotions).

4. **`src/04_classification_eval.py` — Classification supervisée & Évaluation :**
   - Split stratifié `train_test_split(test_size=0.2, stratify=y, random_state=42)` avant toute vectorisation (**zéro fuite de données**).
   - Modèles obligatoires de l'énoncé :
     - **Naïve Bayes :** `MultinomialNB` sur BoW et TF-IDF ; `GaussianNB` sur Word2Vec (car Word2Vec contient des valeurs négatives).
     - **KNN :** `KNeighborsClassifier` (tester `n_neighbors=5` avec `metric='cosine'`, en documentant le temps d'exécution ou un sous-échantillon stratifié si nécessaire).
     - **Modèle linéaire de référence :** `LogisticRegression(max_iter=1000, random_state=42)` pour évaluer pleinement le potentiel de Word2Vec et TF-IDF.
   - Métriques obligatoires pour chaque combinaison *(Représentation × Modèle)* :
     - **Accuracy**, **Precision** (classe `1` et `macro`), **Recall** (classe `1` et `macro`), **F1-score** (classe `1` et `macro`).
   - Générer et sauvegarder les **matrices de confusion** (heatmaps PNG avec effectifs et pourcentages par ligne, étiquetées `0 : Bien-être / Neutre` et `1 : Détresse`) dans `outputs/figures/`.

5. **`src/05_results_analysis.py` — Analyse des résultats :**
   - Exporter le tableau récapitulatif `outputs/reports/comparaison_modeles.csv`.
   - Générer le graphique comparatif des scores (`outputs/figures/05_comparaison_performances.png`).
   - Rédiger un rapport complet en français (`outputs/reports/05_analyse_resultats.md`) incluant : comparaison Word2Vec vs TF-IDF vs BoW, comparaison Naïve Bayes vs KNN vs Logistic Regression, analyse qualitative des faux positifs et faux négatifs (notamment l'impact du bruit d'étiquetage), et limites méthodologiques.

## 6. Règles d'exécution pour l'agent
- Toujours exécuter réellement chaque script Python et baser les rapports uniquement sur les métriques obtenues (aucun chiffre inventé).
- Gérer automatiquement le téléchargement silencieux des ressources NLTK (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`).