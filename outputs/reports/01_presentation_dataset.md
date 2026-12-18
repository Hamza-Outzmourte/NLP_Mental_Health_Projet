# Tâche 1 : Présentation du jeu de données `mental_health.csv`

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude expérimentale de classification de textes (analyse linguistique et thématique globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé. Les classes `0` et `1` décrivent des publications publiques, pas l'état de leurs auteurs.

## 1. Source et nature du corpus
- Corpus de publications informelles en **anglais**, de type forums / réseaux sociaux (style Reddit).
- Fichier lu : `mental_health.csv` ; texte déjà en minuscules, sans ponctuation, sans caractères non ASCII.
- Tâche : classification **binaire** de textes. `0` = publications ordinaires (bien-être / neutre),
  `1` = publications exprimant une détresse émotionnelle.

## 2. Structure
- **Dimensions :** 27,977 lignes × 5 colonnes (hors colonnes ajoutées par ce script).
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

| text | label | occurrences |
|---|---|---|
| happy birthday everyone birthday st october happy birthday everyone birthday st [...] | 0 | 2 |
| need help anyone good pythagriam tribometry half hours need help discord ahappys [...] | 0 | 2 |
| posting ara ara forget day ara ara | 0 | 2 |
| real suppleroot hours up day far | 0 | 3 |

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
Le scraping introduit quelques publications hors-sujet sous le label `1` (par exemple des enquêtes
universitaires publiées dans un forum de soutien). Il n'existe pas de vérité terrain pour mesurer ce bruit.
Un repérage **heuristique** par mots-clés (`survey`, `questionnaire`, `research study`, `participants`, ...) donne :

| classe | textes à marqueurs | total | part (%) |
|---|---|---|---|
| 0 | 34 | 14139 | 0.240 |
| 1 | 20 | 13838 | 0.145 |

Ce repérage est approximatif : un mot-clé peut apparaître dans un texte légitime, et un texte hors-sujet peut ne contenir
aucun de ces mots. La liste ci-dessous montre des textes de classe `1` qui contiennent un marqueur
(certains sont hors-sujet, d'autres sont de vraies publications de détresse) :

- *(classe 1)* « ...t this goes  im currently student intern sandia national labs working survey help improve marketing outreach efforts many schools recruit around c... »
- *(classe 1)* « ...ion study groups feel tired alone morning til night classes undergrad research study study study losing sleep losing sleep dorm two roommates one early en... »
- *(classe 1)* « ...ers new york state psychiatric institutecolumbia university currently recruiting participants research study looking investigational treatment selfinjury called tr... »
- *(classe 1)* « ...say therapist found outso therapist survey thought know answers honest one questions asking thoughts redflag ans... »
- *(classe 1)* « ...our chat automatically disconnected timed out network error part chat survey left negative review called hotline told already helped emailed resou... »
- *(classe 1)* « ...ast session   therapy showed results daily check feelingswhich   step survey momdad  come find ive putting feeling horrible afraidanxious everyday... »

Les textes d'enquête ou de recrutement de recherche existent bel et bien dans la classe `1` (par exemple des
études recrutant des participants sur un forum de prévention du suicide). Le mot-clé seul reste toutefois un
indicateur faible : la classe `0` en contient aussi. Les erreurs de classification seront ré-examinées dans
`05_analyse_resultats.md`.

## 8. Artefacts de collecte liés à l'étiquette
Des jetons laissés par le scraping sont fortement associés à une classe :

| jeton | textes classe 0 | textes classe 1 | part classe 1 (%) |
|---|---|---|---|
| br | 1456 | 2 | 0.1 |
| amp | 49 | 123 | 71.5 |
| nbsp | 1 | 1 | 50.0 |
| redflag | 84 | 2683 | 97.0 |

- `br`, `amp`, `nbsp` sont des **résidus HTML** (`<br>`, `&amp;`, `&nbsp;`). Ils sont supprimés dans
  `02_preprocessing.py` (le cahier des charges demande de retirer les balises HTML).
- `redflag` provient d'un marqueur de collecte (presque exclusivement en classe `1`). Il n'est **pas** supprimé :
  l'écarter relèverait d'un choix de modélisation non demandé. Il constitue une **limite méthodologique** : un classifieur
  peut s'en servir comme raccourci. Son effet sera discuté dans l'analyse des résultats.
- 722 textes contiennent une URL collée au texte voisin, sans espace ni ponctuation
  (classe `0` : 560, classe `1` : 162). Elles sont retirées au prétraitement.
- Les contractions n'ont plus d'apostrophe (`dont`, `cant`, `im`, `ive`) : la liste standard de mots vides NLTK
  (`don't`, `i'm`) ne les reconnaît pas. Le prétraitement en tient compte.
