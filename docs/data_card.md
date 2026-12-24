# Data Card — Mental Health Corpus

## 1. Statut et périmètre

Ce document décrit le corpus utilisé par le projet universitaire **Wellbeing Text Analytics** (Groupe 7, FST Marrakech, 2026-2027). Il distingue systématiquement :

- **Métadonnée officielle** : information publiée par Kaggle ou par la plateforme source déclarée ;
- **Observation locale** : information mesurée sur `data/mental_health.csv` ou constatée dans le code du projet ;
- **Convention du projet** : décision temporaire du groupe, qui ne constitue pas une définition officielle du corpus ;
- **Non vérifié** : information absente de la documentation accessible.

Le corpus sert à une étude expérimentale de classification de textes. Il ne permet pas de diagnostiquer une maladie, d'évaluer l'état de santé d'une personne ou d'effectuer un profilage psychologique individuel.

## 2. Présentation du dataset

| Champ | Information | Statut |
|---|---|---|
| Nom | **Mental Health Corpus** | Métadonnée officielle Kaggle |
| Identifiant Kaggle | `reihanenamdari/mental-health-corpus` | Métadonnée officielle Kaggle |
| Auteur / propriétaire Kaggle | **Reihaneh Namdari** | Métadonnée officielle Kaggle |
| Date de publication | 4 janvier 2023 | Métadonnée officielle Kaggle |
| Version | Version 1, publication initiale | Métadonnée officielle Kaggle |
| Dernière mise à jour | 4 janvier 2023 | Métadonnée officielle Kaggle |
| Fréquence de mise à jour | Aucune mise à jour prévue (`never`) | Métadonnée officielle Kaggle |
| Visibilité de la source | Publique | Métadonnée officielle Kaggle |
| Langue dominante | Anglais | Observation locale |
| Fichier utilisé | `mental_health.csv` | Observation locale et information communiquée par le groupe |

La description Kaggle présente le corpus comme une collection de commentaires liés à l'anxiété, à la dépression et à d'autres sujets de santé mentale. Elle indique que le label représente le caractère « poisonous » ou non du commentaire, sans définir ce terme ni associer explicitement les valeurs `0` et `1` à ces catégories.

## 3. Sources et filiation déclarée

### 3.1 Source Kaggle

Page officielle : <https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus>

Les métadonnées Kaggle déclarent comme source utilisateur :

<https://huggingface.co/datasets/joangaes/depression>

### 3.2 Source Hugging Face déclarée

Les métadonnées Hugging Face accessibles indiquent :

- auteur : `joangaes` ;
- création et dernière modification : 10 mars 2022 ;
- fichier publié : `clean_encoded_df.csv` ;
- format : CSV contenant du texte ;
- accès public et non restreint.

La source Hugging Face ne comporte pas de dataset card ou de README dans les fichiers publiés et aucune licence n'est déclarée dans ses métadonnées accessibles.

La relation exacte entre `clean_encoded_df.csv` et le fichier Kaggle `mental_health.csv` est **non vérifiée**. La documentation accessible ne permet pas d'établir si l'auteur Kaggle a filtré, renommé, réencodé, nettoyé ou fusionné les données.

## 4. Licence déclarée

Kaggle déclare la licence **Creative Commons Attribution 4.0 International (CC BY 4.0)** :

<https://creativecommons.org/licenses/by/4.0/deed.fr>

Cette licence permet le partage et l'adaptation du matériel, sous réserve notamment de :

1. créditer le titulaire ou l'auteur indiqué ;
2. fournir un lien vers la licence ;
3. signaler les modifications effectuées ;
4. ne pas suggérer que l'auteur approuve le projet ou son usage ;
5. ne pas appliquer de restrictions juridiques ou techniques supplémentaires incompatibles avec la licence.

L'attribution retenue pour le dataset est : **Mental Health Corpus, Reihaneh Namdari, 2023, CC BY 4.0, source Kaggle**.

La licence déclarée sur Kaggle ne garantit pas que tous les droits liés aux publications d'origine sont couverts. Les droits relatifs à la vie privée, aux données personnelles, à l'image ou les droits moraux peuvent rester applicables. La méthode de collecte, le consentement des auteurs des textes et l'autorité de l'auteur Kaggle à redistribuer chaque publication ne sont pas documentés dans les sources accessibles.

La licence du code de ce dépôt est distincte de la licence du dataset et reste à décider avec les membres du groupe.

## 5. Structure des données

### 5.1 Schéma local

| Colonne | Type local | Description prudente |
|---|---|---|
| `text` | chaîne de caractères | Texte en anglais, déjà partiellement nettoyé avant sa publication dans le fichier local |
| `label` | entier (`0` ou `1`) | Classe binaire dont la signification officielle exacte n'est pas documentée |

### 5.2 Statistiques agrégées locales

| Mesure | Valeur |
|---|---:|
| Nombre de lignes | 27 977 |
| Nombre de colonnes | 2 |
| Label `0` | 14 139 (50,54 %) |
| Label `1` | 13 838 (49,46 %) |
| Valeurs manquantes détectées | 0 |
| Textes vides ou constitués d'espaces | 2 |
| Doublons exacts en surplus | 5 |
| Textes identiques portant des labels contradictoires | 0 |

Après le prétraitement du projet, le corpus de travail contient 27 966 textes :

| Label | Effectif après prétraitement |
|---:|---:|
| `0` | 14 129 |
| `1` | 13 837 |

Le split reproductible utilisé pour l'évaluation comprend 22 372 textes d'entraînement et 5 594 textes de test (`test_size=0.2`, stratification et `random_state=42`).

### 5.3 Disponibilité locale et Git

Le dataset brut n'est pas distribué dans les futurs commits. Chaque membre autorisé doit télécharger le fichier depuis la source Kaggle, puis le placer localement dans `data/mental_health.csv`. Ce chemin est ignoré par Git.

Le pipeline génère localement :

- le corpus prétraité dans `outputs/data_preprocessed.csv` ;
- les modèles et vectoriseurs dans `outputs/models/` ;
- les prédictions individuelles dans `outputs/reports/04_predictions_test.csv`.

Ces trois catégories sont ignorées par Git et ne doivent pas être publiées. Les rapports suivis conservent uniquement des résultats agrégés. Le retrait du dataset et des prédictions de la version courante ne les supprime pas de l'historique Git existant ; aucune réécriture de cet historique n'est effectuée.

## 6. Labels et conventions

Trois notions doivent rester distinctes.

### 6.1 Signification officielle

La documentation Kaggle décrit un label « poisonous or not », mais ne définit ni le terme « poisonous », ni la correspondance numérique. La signification officielle de `0` et `1` est donc **non vérifiée**.

### 6.2 Convention provisoire du projet

En attendant une documentation originale plus précise, le groupe conserve :

- `0` = **Positif** ;
- `1` = **Négatif**.

Cette convention est une décision du projet et ne doit pas être présentée comme la définition officielle du dataset. Elle ne doit pas non plus être interprétée comme une évaluation de la santé d'une personne.

### 6.3 Convention technique des métriques

Le code existant utilise `pos_label=1` pour la précision, le rappel et le F1-score de la classe 1. Ici, « classe positive » désigne uniquement la classe cible des métriques binaires. Cela ne signifie pas une valence favorable ou une conclusion médicale.

Les dénominations historiques `0 : Bien-être / Neutre` et `1 : Détresse` présentes dans le code sont des descriptions internes du projet. Elles devront être harmonisées après confirmation documentaire, sans modifier les labels ni les prédictions historiques.

## 7. État initial observé

Le fichier local est déjà partiellement nettoyé avant l'exécution du pipeline :

- texte en minuscules ;
- ponctuation et chiffres absents ;
- caractères non ASCII absents ;
- apostrophes supprimées dans les contractions ;
- certains mots vides déjà retirés ;
- présence de résidus HTML et de mots collés ;
- présence de marqueurs d'URL dans une partie du corpus.

L'auteur de ce prétraitement antérieur, les opérations exactes appliquées et leur ordre sont **non vérifiés**.

## 8. Prétraitements réalisés dans le projet

Le pipeline de Hamza applique localement les opérations suivantes :

1. suppression des doublons exacts avant le split ;
2. passage en minuscules ;
3. suppression de balises et résidus HTML ciblés ;
4. suppression des URL, mentions, chiffres et caractères non alphabétiques ;
5. tokenisation anglaise avec `RegexpTokenizer` ;
6. filtrage adapté des stop words anglais NLTK ;
7. conservation explicite de négations utiles ;
8. lemmatisation WordNet ;
9. suppression des textes vides après nettoyage ;
10. suppression des contenus nettoyés dupliqués et des contradictions éventuelles ;
11. séparation stratifiée apprentissage/test avant l'apprentissage des représentations ;
12. apprentissage de BoW, TF-IDF et Word2Vec uniquement sur le jeu d'entraînement.

Le corpus nettoyé complet n'est pas destiné à être suivi par Git. Les rapports publics ne doivent pas reproduire de témoignages bruts.

## 9. Utilisations prévues

Usages autorisés dans le cadre du projet :

- statistiques descriptives agrégées ;
- étude expérimentale de classification binaire de textes ;
- comparaison de BoW, TF-IDF et Word2Vec ;
- comparaison de Naïve Bayes, KNN et régression logistique ;
- étude non supervisée par CAH et K-means ;
- analyse des limites, biais et erreurs sous forme agrégée ;
- démonstration avec des textes fictifs ;
- travail universitaire local des membres autorisés.

## 10. Utilisations interdites

Le corpus et les modèles ne doivent pas être utilisés pour :

- diagnostiquer ou dépister une maladie ;
- fournir un conseil médical ou thérapeutique automatisé ;
- déterminer l'état de santé d'une personne ;
- profiler psychologiquement un individu ;
- prendre une décision concernant une personne ;
- surveiller, cibler ou classer des utilisateurs réels ;
- contacter les auteurs présumés des textes ;
- réidentifier une personne ou rechercher la source d'un témoignage ;
- alimenter le futur RAG ;
- entraîner un LLM externe ou transmettre le corpus à un service tiers ;
- afficher des témoignages réels pendant la démonstration.

## 11. Limites scientifiques

1. La provenance des textes et la procédure d'annotation ne sont pas documentées.
2. La définition officielle des labels n'est pas disponible.
3. Les labels peuvent refléter une communauté ou une source de collecte plutôt que le contenu sémantique recherché.
4. Le corpus contient des marqueurs lexicaux et des artefacts fortement associés aux classes.
5. La classe `0` comprend des textes généraux qui ne décrivent pas nécessairement le bien-être.
6. Le corpus a subi un prétraitement antérieur inconnu et irréversible.
7. Le bruit d'étiquetage n'a pas été mesuré par une annotation experte.
8. Les résultats reposent actuellement sur un seul split train/test.
9. Les scores ne démontrent ni validité clinique, ni généralisation à d'autres plateformes, langues ou populations.
10. Un modèle peut apprendre des raccourcis lexicaux ou des différences de source.

## 12. Risques éthiques et de confidentialité

Les textes peuvent contenir des expériences personnelles et des sujets très sensibles. Même sans identifiant explicite, une formulation distinctive peut permettre une recherche ou un rapprochement avec une publication d'origine.

Les principaux risques sont :

- réidentification par recherche textuelle ;
- exposition involontaire de témoignages ;
- interprétation médicale abusive d'une prédiction ;
- mémorisation partielle par certains artefacts ;
- association d'un identifiant de ligne, d'un label et d'une prédiction ;
- propagation de biais issus des sources et du processus d'annotation inconnu.

Les modèles KNN conservent les représentations individuelles et les labels du jeu d'entraînement. Ils doivent rester locaux. Les autres artefacts ne doivent pas être considérés automatiquement comme anonymes.

Les règles opérationnelles sont définies dans [Ethique et gouvernance des données](ethics_and_data_governance.md).

## 13. Informations non vérifiées

Les éléments suivants restent non vérifiés :

- plateforme et communautés d'origine ;
- période et méthode de collecte ;
- critères d'inclusion et d'exclusion ;
- consentement des auteurs des textes ;
- procédure d'anonymisation ;
- procédure et qualité d'annotation ;
- définition de « poisonous » ;
- correspondance officielle entre labels numériques et catégories ;
- transformations entre la source Hugging Face et Kaggle ;
- licence déclarée par la source Hugging Face ;
- droits de redistribution des publications d'origine au-delà de la licence affichée par Kaggle.

Ces lacunes doivent être signalées dans l'article scientifique et limitent les conclusions possibles.

## 14. Références

Sources consultées le **21 décembre 2026** :

1. Reihaneh Namdari, *Mental Health Corpus*, Kaggle, version 1, 2023 : <https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus>
2. API Kaggle, vue du dataset : <https://www.kaggle.com/api/v1/datasets/view/reihanenamdari/mental-health-corpus>
3. API Kaggle, métadonnées du dataset : <https://www.kaggle.com/api/v1/datasets/metadata/reihanenamdari/mental-health-corpus>
4. Source Hugging Face déclarée par Kaggle, `joangaes/depression` : <https://huggingface.co/datasets/joangaes/depression>
5. API Hugging Face, métadonnées : <https://huggingface.co/api/datasets/joangaes/depression>
6. Creative Commons, *Attribution 4.0 International (CC BY 4.0)* : <https://creativecommons.org/licenses/by/4.0/deed.fr>
7. Observations locales issues de `data/mental_health.csv` et du pipeline du projet, audit des 21 décembre 2026.
