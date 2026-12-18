# Wellbeing Text Analytics : classification de textes de forums (bien-être vs détresse)

Projet de fin de module **NLP & Web Analytics** · FST Marrakech, 3ème année IRSI (2026-2027) · Enseignante : Dr. Zineb BOUSBAA
**Groupe 7 : Wellbeing Text Analytics**

| Membre | Rôle dans ce dépôt |
|---|---|
| **OUTZMOURTE Hamza** | Membre 1 : auteur de la partie présentée ici (corpus, prétraitement, représentations vectorielles, classification, évaluation) |
| **BELEFQIH Mohammed** | Membre 2 du groupe |

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une **étude expérimentale de classification de textes**
> (analyse linguistique et thématique globale). Il ne fournit **aucun diagnostic médical, aucun profilage individuel et aucun
> conseil médical automatisé**. Les classes `0` et `1` décrivent des publications publiques, pas l'état de leurs auteurs.
> Ce code ne doit pas être utilisé comme outil clinique ni pour évaluer une personne.

---

## 1. Contexte et objectif
Le Groupe 7 (OUTZMOURTE Hamza et BELEFQIH Mohammed) construit une plateforme d'analyse thématique de textes relatifs au
bien-être. Ce dépôt présente la partie du **Membre 1 (OUTZMOURTE Hamza)**, qui correspond aux chapitres *01 : NLP* et
*02 : Text Mining* du module. Elle couvre la chaîne complète de classification supervisée :

1. présentation et analyse exploratoire du corpus ;
2. prétraitement des textes (nettoyage, stop words, lemmatisation) ;
3. représentations vectorielles : **Word2Vec**, avec **BoW** et **TF-IDF** pour la comparaison ;
4. classification binaire avec **Naïve Bayes**, **KNN** et **régression logistique**, puis évaluation ;
5. comparaison des résultats et analyse des erreurs.

Question étudiée : *quelle combinaison représentation × modèle distingue le mieux des publications ordinaires
(classe `0`) de publications exprimant une détresse émotionnelle (classe `1`) ?*

## 2. Le jeu de données
Fichier : `data/mental_health.csv` (corpus **en anglais**, publications informelles de type forum / réseau social).

| Élément | Valeur |
|---|---|
| Dimensions | 27 977 lignes × 2 colonnes (`text`, `label`) |
| Valeurs manquantes | 0 |
| Doublons exacts | 5 (supprimés avant la séparation train/test) |
| Classe `0` : Bien-être / Neutre | 14 139 textes (50,54 %) |
| Classe `1` : Détresse | 13 838 textes (49,46 %) |

Points relevés pendant l'analyse exploratoire (détails dans `outputs/reports/01_presentation_dataset.md`) :
- **Corpus déjà partiellement nettoyé en amont** : minuscules, ponctuation et apostrophes supprimées (`dont`, `im`), une partie des mots vides déjà filtrée.
- **Résidus HTML** (`br`, `amp`, `nbsp`) : `br` apparaît dans 1 456 textes de la classe `0` sur 1 458. Ils sont supprimés, car le modèle pourrait s'en servir comme raccourci.
- **Jeton `redflag`** : présent dans 97 % des cas en classe `1`. Il est conservé (choix documenté) et son effet est mesuré par une ablation.
- **Bruit d'étiquetage** : quelques publications hors-sujet (par exemple des enquêtes de recherche) apparaissent sous le label `1`. Il n'existe pas de vérité terrain pour le mesurer.

## 3. Structure du dépôt
```text
.
├── data/
│   └── mental_health.csv           # jeu de données
├── src/
│   ├── utils.py                    # chemins, graine, split unique, fonctions communes
│   ├── 01_eda_dataset.py           # présentation et statistiques du corpus
│   ├── 02_preprocessing.py         # nettoyage, stop words, lemmatisation
│   ├── 03_vectorization.py         # Word2Vec, BoW, TF-IDF
│   ├── 04_classification_eval.py   # entraînement, métriques, matrices de confusion
│   └── 05_results_analysis.py      # tableau comparatif, graphique, rapport
├── outputs/
│   ├── figures/                    # graphiques PNG (300 dpi)
│   └── reports/                    # tableaux CSV et rapports Markdown en français
├── main.py                         # lance tout le pipeline
├── pipeline.ipynb                  # même pipeline, étape par étape, dans Jupyter
├── requirements.txt
└── agent.md                        # cahier des charges du projet
```
Les dossiers `outputs/models/` (modèles entraînés) et le fichier `outputs/data_preprocessed.csv` (corpus nettoyé)
ne sont pas versionnés car volumineux : ils sont **recréés** en lançant le pipeline.

## 4. Installation, pas à pas
Prérequis : **Python 3.12** (testé avec 3.12.10) et `git`.

**Étape 1. Cloner le dépôt**
```bash
git clone https://github.com/Hamza-Outzmourte/NLP_Mental_Health_Projet.git
cd NLP_Mental_Health_Projet
```

**Étape 2. (Recommandé) Créer un environnement virtuel**
```bash
python -m venv .venv
# Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Linux / macOS :
source .venv/bin/activate
```

**Étape 3. Installer les dépendances**
```bash
pip install -r requirements.txt
```
Les ressources NLTK (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`) sont téléchargées automatiquement au premier lancement (connexion Internet nécessaire à ce moment-là).

## 5. Exécution
### Option A. Tout le pipeline en une commande (environ 4 minutes)
```bash
python main.py
```
Le pipeline s'arrête à la première erreur. Pour reprendre à partir d'une étape (1 à 5) :
```bash
python main.py --depuis 3
```

### Option B. Étape par étape
Les scripts doivent être lancés **dans l'ordre**, chacun lit les fichiers produits par le précédent :
```bash
python src/01_eda_dataset.py
python src/02_preprocessing.py
python src/03_vectorization.py
python src/04_classification_eval.py
python src/05_results_analysis.py
```

### Option C. Notebook Jupyter
```bash
pip install notebook
jupyter notebook pipeline.ipynb
```
Ouvrir le notebook **depuis la racine du projet** et exécuter les cellules dans l'ordre (*Run All* fonctionne).
Le notebook est organisé en 5 étapes, avec explications et affichage des résultats.

## 6. Détail du pipeline
| Étape | Script | Ce qui est fait | Sorties principales |
|---|---|---|---|
| 1 | `01_eda_dataset.py` | Dimensions, types, valeurs manquantes, doublons, distribution des classes, longueur des textes par classe (min, médiane, moyenne, écart-type, max, P95), langue, bruit d'étiquetage | `01_distribution_classes.png`, `01_longueur_textes.png`, `01_presentation_dataset.md` |
| 2 | `02_preprocessing.py` | Suppression des doublons ; minuscules, balises HTML, URL, mentions, chiffres, caractères spéciaux ; tokenisation ; stop words anglais (**négations conservées**) ; lemmatisation `WordNetLemmatizer` ; suppression des textes vides | `data_preprocessed.csv` (27 966 textes) |
| 3 | `03_vectorization.py` | **Split 80/20 stratifié**, puis Word2Vec (skip-gram, 100 dimensions, `window=5`, `min_count=2`, moyenne des vecteurs de mots), BoW et TF-IDF (20 000 termes max) | `outputs/models/`, `03_qualite_word2vec.md` |
| 4 | `04_classification_eval.py` | 9 combinaisons représentation × modèle ; Accuracy, Precision, Recall, F1 (classe `1` et macro) ; matrices de confusion | `04_metriques_brutes.csv`, `04_cm_*.png`, `04_matrices_confusion_grille.png` |
| 5 | `05_results_analysis.py` | Tableau comparatif, graphique, analyse des erreurs (faux positifs / faux négatifs), ablation du jeton `redflag`, limites | `comparaison_modeles.csv`, `05_comparaison_performances.png`, `05_analyse_resultats.md` |

### Modèles évalués
| Représentation | Naïve Bayes | KNN | Modèle linéaire |
|---|---|---|---|
| BoW | `MultinomialNB` | `k=5`, distance cosinus | `LogisticRegression` |
| TF-IDF | `MultinomialNB` | `k=5`, distance cosinus | `LogisticRegression` |
| Word2Vec | `GaussianNB` (les vecteurs ont des valeurs négatives) | `k=5`, distance cosinus | `LogisticRegression` |

### Absence de fuite de données
- Le split train/test (80/20, stratifié, `random_state=42`) est fait **avant** l'entraînement de Word2Vec, BoW et TF-IDF.
- Ces trois représentations sont ajustées **uniquement sur le jeu d'entraînement** ; le jeu de test est seulement transformé.
- Des contrôles automatiques (`assert`) vérifient que les vocabulaires viennent du train seul, et que les scripts 03 et 04 utilisent exactement le même split.
- Les doublons exacts sont supprimés avant le split, et les doublons créés par le nettoyage aussi.
- Tout est reproductible : `random_state=42` partout, Word2Vec avec `workers=1`.

## 7. Résultats
Jeu de test : **5 594 textes** (train : 22 372). Une seule évaluation par combinaison (pas de validation croisée).

| Rang | Représentation | Modèle | Accuracy | Precision (cl. 1) | Recall (cl. 1) | F1 (cl. 1) | F1 (macro) |
|---|---|---|---|---|---|---|---|
| 1 | TF-IDF | Régression logistique | **0.9146** | 0.9263 | 0.8988 | 0.9124 | **0.9145** |
| 2 | BoW | Régression logistique | 0.9078 | 0.9224 | 0.8884 | 0.9050 | 0.9077 |
| 3 | Word2Vec | Régression logistique | 0.9053 | 0.8894 | 0.9234 | 0.9061 | 0.9052 |
| 4 | TF-IDF | MultinomialNB | 0.8804 | 0.8183 | 0.9747 | 0.8897 | 0.8796 |
| 5 | TF-IDF | KNN (k=5, cosinus) | 0.8736 | 0.8929 | 0.8461 | 0.8689 | 0.8734 |
| 6 | Word2Vec | KNN (k=5, cosinus) | 0.8581 | 0.7871 | 0.9776 | 0.8721 | 0.8563 |
| 7 | BoW | MultinomialNB | 0.8575 | 0.7877 | 0.9747 | 0.8713 | 0.8559 |
| 8 | BoW | KNN (k=5, cosinus) | 0.8203 | 0.7604 | 0.9299 | 0.8367 | 0.8185 |
| 9 | Word2Vec | GaussianNB | 0.8003 | 0.7449 | 0.9072 | 0.8180 | 0.7984 |

Le tableau complet (precision et recall macro, temps de calcul) est dans `outputs/reports/comparaison_modeles.csv`.

![Comparaison des performances](outputs/figures/05_comparaison_performances.png)

![Matrices de confusion](outputs/figures/04_matrices_confusion_grille.png)

### Ce qu'on retient
- **La régression logistique est le meilleur modèle** avec les trois représentations (F1 macro entre 0.905 et 0.915). La meilleure combinaison est **TF-IDF × régression logistique**.
- **TF-IDF est la meilleure représentation en moyenne**, devant BoW puis Word2Vec. Avec la régression logistique, l'écart entre les trois est inférieur à 1 point de F1 macro.
- **Word2Vec ne bat TF-IDF avec aucun modèle** dans cette expérience (moyenne des vecteurs, corpus d'entraînement de taille modeste).
- **Naïve Bayes et KNN sur BoW et Word2Vec** prédisent trop souvent la classe `1` : leur recall de classe `1` atteint 0.93 à 0.98, mais leur precision tombe à 0.74-0.79.
- **Erreurs du meilleur modèle** : 198 faux positifs et 280 faux négatifs. Le taux d'erreur est de 10,7 % pour le quartile des textes les plus courts et de 4,5 % pour celui des plus longs.
- **Ablation du jeton `redflag`** (TF-IDF × régression logistique) : le F1 macro change de -0.0023. Ce jeton n'explique qu'une petite part de la performance.

L'analyse détaillée (comparaisons, exemples d'erreurs, limites) est dans `outputs/reports/05_analyse_resultats.md`.

## 8. Limites
- Un seul split 80/20, sans validation croisée : les écarts de moins d'environ 1 point ne sont pas fiables.
- Aucune optimisation d'hyperparamètres (valeurs imposées ou par défaut).
- Word2Vec est entraîné sur environ 22 000 textes seulement ; la moyenne des vecteurs ignore l'ordre des mots.
- Le corpus est déjà pré-nettoyé (mots collés comme `sadi`, `lonelyi`) et contient au moins un texte en français malgré l'annonce d'un corpus anglais.
- Les étiquettes proviennent de la **provenance des publications**, pas d'une annotation experte : un bon score ne prouve pas qu'un modèle comprend la détresse psychologique.

## 9. Fichiers générés
| Dossier | Contenu |
|---|---|
| `outputs/figures/` | 14 graphiques PNG (300 dpi) : EDA, 9 matrices de confusion, grille, comparaison |
| `outputs/reports/` | `01_presentation_dataset.md`, `03_qualite_word2vec.md`, `05_analyse_resultats.md`, `comparaison_modeles.csv`, `04_metriques_brutes.csv`, `04_predictions_test.csv` |
| `outputs/models/` | *(non versionné, régénéré)* Word2Vec, vectoriseurs, 9 classifieurs, identifiants du split |
| `outputs/data_preprocessed.csv` | *(non versionné, régénéré)* corpus nettoyé |

## 10. Technologies
Python 3.12 · pandas · NumPy · scikit-learn · NLTK · gensim · matplotlib · seaborn · joblib · Jupyter

## 11. Équipe
**Groupe 7 : Wellbeing Text Analytics**, FST Marrakech, filière IRSI (2026-2027), encadré par Dr. Zineb BOUSBAA.

- **OUTZMOURTE Hamza** : Membre 1, auteur du code et des analyses de ce dépôt.
- **BELEFQIH Mohammed** : Membre 2 du groupe.
