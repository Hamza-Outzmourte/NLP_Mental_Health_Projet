# Tâche 1 : Présentation du jeu de données `mental_health.csv`

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude expérimentale de classification de textes (analyse linguistique et thématique globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé. Les classes `0` et `1` décrivent des textes du corpus, pas l'état de leurs auteurs.

## 1. Source et nature du corpus
- Corpus de textes informels en **anglais** associés à des sujets de santé mentale. La plateforme d'origine,
  la méthode de collecte et la procédure d'annotation ne sont pas documentées dans les métadonnées accessibles.
- Source déclarée : *Mental Health Corpus* (Reihaneh Namdari, Kaggle, 2023, CC BY 4.0). Voir `docs/data_card.md`.
- Fichier lu : `mental_health.csv` ; texte déjà en minuscules, sans ponctuation, sans caractères non ASCII.
- Tâche : classification **binaire** expérimentale. La convention du projet est `0` = Positif et `1` = Négatif ;
  la signification officielle exacte des labels reste non vérifiée.

## 2. Structure
- **Dimensions :** 27,977 lignes × 2 colonnes.
- **Textes vides ou blancs :** 2. **Textes de 0 mot :** 2.

| Colonne | Type | Valeurs manquantes |
|---|---|---|
| `text` | `str` | 0 |
| `label` | `int64` | 0 |

## 3. Doublons
- **5 doublons exacts** (lignes en surplus) répartis dans 4 groupes de textes identiques.
- Textes identiques avec étiquettes contradictoires : **0**.
- Ces doublons sont supprimés dans `02_preprocessing.py`, avant la séparation train/test, pour éviter qu'un même
  texte figure à la fois dans l'entraînement et dans le test.

| occurrences par groupe | nombre de groupes |
|---|---|
| 2 | 3 |
| 3 | 1 |

## 4. Distribution des classes
| Classe | Effectif | Part |
|---|---|---|
| 0 : Bien-être / Neutre | 14,139 | 50.54 % |
| 1 : Détresse | 13,838 | 49.46 % |

Écart de 1.08 point de pourcentage : le corpus est quasi équilibré. Aucun rééchantillonnage n'est nécessaire.

![Distribution des classes](../figures/01_distribution_classes.png)

## 5. Longueur des textes
| classe | unité | min | médiane | moyenne | écart-type | max | P95 |
|---|---|---|---|---|---|---|---|
| 0 : Bien-être / Neutre | caractères | 2 | 134.0 | 315.2 | 494.3 | 9411 | 1206.1 |
| 0 : Bien-être / Neutre | mots | 0 | 21.0 | 47.4 | 71.1 | 1462 | 178.1 |
| 1 : Détresse | caractères | 4 | 378.0 | 617.2 | 832.1 | 25289 | 1899.1 |
| 1 : Détresse | mots | 0 | 60.0 | 96.7 | 124.1 | 2676 | 296.0 |
| Ensemble | caractères | 2 | 237.0 | 464.6 | 699.1 | 25289 | 1593.0 |
| Ensemble | mots | 0 | 38.0 | 71.8 | 103.8 | 2676 | 244.0 |

![Longueur des textes](../figures/01_longueur_textes.png)

## 6. Langue
- Aucun caractère non ASCII (0) ; 739 textes contiennent encore « http » ou « www ».
- Le vocabulaire dominant est anglais (`like`, `want`, `know`, `feel`, `life`, `people`, ...).
- Les mots vides anglais très courants (`the`, `and`, `to`, `of`, `is`, `that`, `it`, `in`, `my`, `have`) ne représentent que
  0.9 % des mots sur un échantillon de 2 000 textes, ce qui est très bas pour de l'anglais brut
  (les mots vides y forment normalement une part importante du texte). Le corpus a donc **déjà subi un nettoyage partiel en amont** (minuscules, ponctuation retirée,
  une partie des mots vides filtrée). Des mots vides subsistent (`it`, `me`, `not`, `im`, `dont`) : le filtrage reste utile.
- Conséquence : le prétraitement utilise des ressources NLTK **anglaises** ; l'analyse reste en français.

## 7. Bruit d'étiquetage
Certains textes peuvent être hors sujet par rapport à la classe attendue, mais la procédure d'annotation n'est pas documentée
et il n'existe pas de vérité terrain complémentaire pour mesurer ce bruit. Un repérage **heuristique** par mots-clés
(`survey`, `questionnaire`, `research study`, `participants`, ...) donne :

| classe | textes à marqueurs | total | part (%) |
|---|---|---|---|
| 0 | 34 | 14139 | 0.240 |
| 1 | 20 | 13838 | 0.145 |

Ce repérage est approximatif : un mot-clé peut apparaître dans un texte pertinent, et un texte hors-sujet peut ne contenir
aucun de ces mots. Pour protéger la confidentialité, le rapport ne publie aucun exemple textuel individuel. Les résultats
restent des indicateurs agrégés et ne permettent pas de confirmer la présence d'un bruit d'étiquetage.

## 8. Artefacts observés liés à l'étiquette
Certains jetons résiduels sont fortement associés à une classe, mais leur origine exacte n'est pas documentée :

| jeton | textes classe 0 | textes classe 1 | part classe 1 (%) |
|---|---|---|---|
| br | 1456 | 2 | 0.1 |
| amp | 49 | 123 | 71.5 |
| nbsp | 1 | 1 | 50.0 |
| redflag | 84 | 2683 | 97.0 |

- `br`, `amp`, `nbsp` sont des **résidus HTML** (`<br>`, `&amp;`, `&nbsp;`). Ils sont supprimés dans
  `02_preprocessing.py` (le cahier des charges demande de retirer les balises HTML).
- `redflag` est presque exclusivement présent en classe `1`, mais son origine n'est pas documentée. Il n'est **pas** supprimé :
  l'écarter relèverait d'un choix de modélisation non demandé. Il constitue une **limite méthodologique** : un classifieur
  peut s'en servir comme raccourci. Son effet sera discuté dans l'analyse des résultats.
- 722 textes contiennent une URL collée au texte voisin, sans espace ni ponctuation
  (classe `0` : 560, classe `1` : 162). Elles sont retirées au prétraitement.
- Les contractions n'ont plus d'apostrophe (`dont`, `cant`, `im`, `ive`) : la liste standard de mots vides NLTK
  (`don't`, `i'm`) ne les reconnaît pas. Le prétraitement en tient compte.
