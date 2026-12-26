# P4.1 — Protocole bibliographique proposé

**Projet** — Wellbeing Text Analytics, Groupe 7, FST Marrakech, module NLP & Web Analytics, 2026–2027.

**Statut** — Version 1.0 finalisée pour P11.2. Mohammed Belefqih a communiqué le 25 décembre 2026 la validation humaine de la sélection des 20 articles, de leur lecture scientifique et des quartiles SCImago annuels. Les anomalies documentaires et limites méthodologiques restent consignées.

## 1. Contexte et objectif

Recenser 20 articles de revues scientifiques Q1, Q2 ou Q3 pour situer le projet dans la littérature. La recherche couvre la classification expérimentale de textes, leur représentation et leur regroupement, l’assistance éducative à base de LLM et l’évaluation anonymisée des usages. Le projet exclut le diagnostic, le profilage individuel et le conseil médical automatisé.

L’énoncé officiel du module (conservé localement et non redistribué) et la politique d’utilisation de l’IA de la Lecture 2, page 5 (support de cours local non redistribué), font référence. La [Data Card](../docs/data_card.md) documente la convention provisoire des deux classes et l’incertitude sur leur signification officielle. Les expressions `sentiment analysis` et `mental health text classification` servent au repérage d’études. La pertinence de chaque résultat dépend de la tâche, de la définition des classes et du protocole publié.

## 2. Questions proposées

| ID | Question | Axes |
| --- | --- | --- |
| QR1 | Comment les études définissent-elles leurs classes, constituent-elles leurs corpus de textes en anglais et contrôlent-elles le bruit d’annotation, les doublons et les biais de source ? | A, B |
| QR2 | Quels protocoles permettent de comparer la classification classique, les transformers et les LLM en tenant compte des corpus, des classes, des partitions et des métriques ? Comment les études évaluent-elles la similarité et le regroupement de textes ? | A, B, C |
| QR3 | Comment les études évaluent-elles les assistants éducatifs, la recherche de ressources avec RAG et les agents à outils, notamment la fidélité aux sources, les refus, la confidentialité et les mesures agrégées d’usage ? | C, D |

## 3. Axes et vocabulaire anglais

| Axe thématique | Tâches | Données et domaine | Méthodes | Application visée |
| --- | --- | --- | --- | --- |
| A — Classification, corpus et méthodes supervisées | text classification, document classification, binary classification, sentiment analysis | English-language text, mental health, psychological distress, online forums, social media posts, Reddit, text corpus | supervised learning, naive Bayes, k-nearest neighbors, KNN, logistic regression, transformer | mental health text classification, wellbeing text analytics |
| B — Représentations, similarité et clustering | semantic similarity, document similarity, document clustering, topic discovery | text corpus, social media text, online posts, wellbeing, well-being | bag of words, BoW, TF-IDF, term frequency–inverse document frequency, Word2Vec, word embeddings, k-means, agglomerative clustering, hierarchical clustering | exploratory text mining, corpus exploration |
| C — LLM, assistants, RAG et agents | resource retrieval, question answering, summarization, tool calling | educational resources, educational documents, mental health, wellbeing, psychoeducation | large language model, LLM, retrieval-augmented generation, RAG, prompt engineering, tool use | conversational assistant, conversational agent, resource recommendation, source attribution, safety evaluation |
| D — Web Analytics, usages et confidentialité | usage measurement, user engagement evaluation, resource consultation | interaction logs, event logs, clickstream, aggregated usage data | web analytics, usage analytics, telemetry, data minimization, privacy-preserving analytics, anonymization, anonymisation | digital wellbeing, digital mental health, online psychoeducation, educational web platforms |

## 4. Équations proposées

Les blocs ci-dessous indiquent la logique de recherche. Saisir dans le journal la version exacte adaptée à chaque interface et appliquer les années et types documentaires dans les filtres disponibles. Conserver une version de chaque variante.

### A — Classification supervisée

```text
("mental health" OR wellbeing OR "well-being" OR "psychological distress")
AND ("mental health text classification" OR "text classification" OR "document classification" OR "binary classification" OR "sentiment analysis")
AND ("social media" OR "online forum" OR Reddit OR "text corpus" OR "user-generated text")
```

Si le lot pilote est trop large, tester une variante avec un bloc supplémentaire combinant `"supervised learning" OR "naive Bayes" OR "k-nearest neighbors" OR "logistic regression" OR transformer`. Garder la requête large pour mesurer l’effet de ce filtre sur la couverture.

### B — Similarité et clustering

```text
("mental health" OR wellbeing OR "well-being" OR "psychological distress")
AND ("semantic similarity" OR "document similarity" OR "document clustering" OR "topic discovery")
AND ("bag of words" OR "TF-IDF" OR Word2Vec OR "word embeddings" OR "k-means" OR "agglomerative clustering" OR "hierarchical clustering")
```

### C — LLM, RAG et agents

```text
("mental health" OR wellbeing OR "well-being" OR psychoeducation)
AND ("large language model" OR LLM OR "retrieval-augmented generation" OR RAG OR "conversational agent" OR "tool calling" OR "tool use")
AND ("educational resources" OR "conversational assistant" OR "source attribution" OR safeguards OR "safety evaluation" OR "resource recommendation")
```

Pour piloter l’exclusion des études purement non textuelles, tester en parallèle une version C avec la clause `AND NOT ("speech recognition" OR "image segmentation")`, appliquée au titre si l’interface le permet. Comparer les notices écartées dans le lot pilote. Le groupe retient la clause seulement si elle n’élimine pas d’étude pertinente, notamment multimodale.

### D — Usages et confidentialité

```text
("digital wellbeing" OR "digital well-being" OR "digital mental health" OR "online psychoeducation" OR "web-based education")
AND ("web analytics" OR "usage analytics" OR "user engagement" OR "interaction logs" OR "event logs" OR clickstream OR telemetry)
AND (privacy OR anonymization OR anonymisation OR aggregation OR "data minimization" OR "usage evaluation")
```

Si D manque des études d’usage pertinentes, tester le retrait du dernier bloc et examiner la confidentialité au tri. Une publication sur une plateforme éducative comparable peut être éligible si elle traite directement de l’évaluation ou de la protection des données d’usage. Une étude générique sur le suivi publicitaire est hors périmètre.

## 5. Bases et pilotage

1. **Bases principales proposées.** Scopus et Web of Science, selon les accès du groupe. Viser le titre, le résumé et les mots-clés. Consigner le champ réellement interrogé si l’interface utilise un périmètre différent.
2. **Compléments.** IEEE Xplore et ACM Digital Library pour le NLP, les agents et les usages numériques. ScienceDirect et SpringerLink pour compléter la couverture du domaine. Google Scholar pour le repérage et le suivi des citations, avec une profondeur d’examen définie et consignée. Appliquer les mêmes critères d’éligibilité aux notices issues de ce suivi.
3. **Pilotage humain.** Mohammed vérifie les accès et les champs, puis teste A à D sur 2022–2026. Il examine un petit lot par axe à partir des titres et résumés pour repérer les ambiguïtés et juger l’effet des variantes. Il documente la taille des lots, les termes modifiés et le motif de chaque décision, puis soumet les équations retenues et la règle de classement à validation avant la collecte définitive. Dater et motiver toute révision ultérieure.
4. **Traçabilité.** Consigner une ligne par exécution ou tentative dans [search_log.csv](search_log.csv). Inclure les champs, la requête exacte telle que soumise, les filtres, la période et les volumes effectivement observés. Journaliser les restrictions d’accès, limites d’export ou périmètres de dépouillement dans les notes.

### Utilisation du journal

CSV UTF-8 séparé par virgules, avec une ligne d’en-tête. Utiliser un identifiant stable par exécution et la date au format `AAAA-MM-JJ`. Les statuts proposés sont `terminee`, `partielle`, `acces_indisponible` et `erreur`. Renseigner les comptages en entiers. Saisir zéro pour un total effectivement constaté à zéro et laisser la cellule vide lorsque le total est inconnu. Référencer l’export lorsqu’il existe. Les notes restent limitées aux conditions bibliographiques de l’exécution.

## 6. Éligibilité, sélection et déduplication

### Inclusion

- Article publié dans une revue scientifique à comité de lecture. Référence complète vérifiable auprès de l’éditeur ou d’une notice bibliographique fiable. Confirmer le DOI lorsqu’il existe par concordance du titre, des auteurs et de la revue. Si aucun DOI n’est attribué, consigner la vérification et une référence éditeur stable.
- Revue Q1, Q2 ou Q3 selon la procédure de la section 7.
- Année de publication comprise entre 2022 et 2026 inclus. L’extension concerne exclusivement 2017–2021.
- Pertinence directe pour au moins une question de recherche et contribution exploitable pour le projet. Étude empirique, étude méthodologique ou revue scientifique substantielle. Privilégier les études de classification sur textes en anglais. Justifier l’inclusion d’un autre corpus ou terrain par sa transférabilité à une question.
- Texte intégral légalement accessible aux membres, par accès ouvert ou par accès institutionnel autorisé.

### Exclusion

- Actes de conférence, prépublications sans version de revue, éditoriaux et autres notices hors type documentaire.
- Hors période, hors sujet, étude purement clinique ou non textuelle sans contribution applicable à une question du projet, ou texte intégral légalement inaccessible après vérification.
- Référence invérifiable, revue hors Q1–Q3 selon la règle approuvée, ou preuve de quartile insuffisante. Les dossiers de classement en attente restent hors du total éligible jusqu’à décision.
- Notice en doublon, traitée au stade de la déduplication.

### Déduplication et Zotero

Importer les notices RIS ou BibTeX dans une collection Zotero dédiée au projet. Conserver les identifiants de recherche associés à chaque notice, y compris après fusion. Rapprocher d’abord les DOI après retrait du préfixe de résolution et normalisation de la casse. En l’absence de DOI concordant, comparer le titre normalisé, le premier auteur et l’année. Revoir manuellement les titres proches, les années différentes entre publication anticipée et numéro de revue, et les versions conférence, prépublication ou revue apparentées. Pour un doublon confirmé, conserver la notice de la version de revue et les provenances fusionnées. Garder distincts les articles qui apportent des contributions différentes.

Vérifier dans Zotero le titre, les auteurs, l’année, le titre de la revue, le DOI lorsqu’il existe et l’URL de référence. Lier les notices aux axes pertinents et aux décisions de tri. Les exports bibliographiques se limitent aux notices et aux champs utiles. Les exemplaires d’articles restent soumis à leurs conditions d’accès. Le choix du format des références de l’article relève de P4.5.

### Sélection des 20 articles

1. Consolider les exports et comptabiliser les doublons, puis trier les notices uniques sur titre et résumé avec les critères convenus.
2. Mohammed lit les textes intégraux retenus au premier tri. Il relève l’éligibilité, la question traitée, les axes couverts et un motif principal par exclusion. Lors d’une seconde passe, il réexamine les dossiers incertains et contrôle la liste proposée à partir des critères et des preuves consignées. Il motive chaque arbitrage et laisse en attente les dossiers dont l’éligibilité reste indéterminée. La liste est soumise à la validation académique finale du groupe.
3. Compter les articles éligibles vérifiés de 2022–2026. Si ce total est inférieur à 20 après le dépouillement prévu, consigner le déficit et lancer une recherche complémentaire de 2017 à 2021 avec les mêmes critères. Privilégier les articles récents à pertinence comparable.
4. Si plus de 20 articles sont éligibles, arbitrer selon la pertinence directe, la qualité et l’exploitabilité du protocole pour les questions retenues, puis la récence. Examiner la couverture des quatre axes et expliquer les déséquilibres résiduels. Un article peut servir plusieurs axes. Aucun quota fixe ne s’applique.
5. Rapprocher les volumes trouvés et exportés par requête, les doublons, les notices uniques filtrées, les textes intégraux examinés, les exclusions par motif et les 20 inclusions. Documenter les écarts liés aux exports ou aux chevauchements. Si la cible reste hors d’atteinte après l’extension, soumettre le déficit et les causes au groupe avant tout changement du protocole.

## 7. Vérification des quartiles

1. Identifier la revue par son **titre exact** et son **ISSN** imprimé ou électronique. Vérifier la correspondance avec la revue de publication.
2. Consulter **SCImago Journal & Country Rank (SJR)** en priorité. Utiliser **Journal Citation Reports (JCR)** en complément si la donnée applicable est indisponible dans SJR ou pour éclairer un écart documenté. Une vérification complémentaire ne remplace pas un classement SJR applicable au seul motif qu’il est défavorable.
3. Rechercher l’édition correspondant à l’année de publication. Avant le tri, le groupe approuve les catégories pertinentes pour les axes et la règle d’arbitrage si plusieurs catégories s’appliquent. Consigner les catégories consultées et le motif de celle retenue.
4. Pour un article de **2026** dont le classement annuel est indisponible, Mohammed relève le dernier classement disponible et son année réelle, avec le statut **provisoire**. Il compte l’article uniquement après approbation explicite de la règle de substitution par le groupe et après avoir vérifié et documenté son application au cas étudié. Pour tout autre cas d’année manquante ou de divergence non résolue, garder la décision en attente de validation.
5. Pour chaque vérification, consigner **titre exact, ISSN, quartile, source du classement, année du classement, catégorie disciplinaire, date de consultation, référence de la preuve et membre vérificateur**. Mohammed enregistre le lien direct vers l’entrée ou la référence d’une preuve conservée avec accès autorisé, puis s’y reporte pour contrôler la liste proposée. Ajouter le statut et la justification d’arbitrage si nécessaire.

## 8. Responsabilités et déclaration de l’IA

**Responsable de P4.** Mohammed Belefqih prend en charge les axes A (classification des textes), B (représentations vectorielles, similarité et clustering), C (LLM, assistants, RAG et agents) et D (Web Analytics, usages et confidentialité). Il tient le journal, recherche et sélectionne les 20 articles, vérifie les métadonnées et les quartiles, gère Zotero, lit les articles, renseigne la grille comparative, interprète les résultats, prépare l’état de l’art et gère la bibliographie. Hamza Outzmourte reste membre et coauteur du projet. Les tâches de recherche bibliographique relèvent de Mohammed. La validation académique finale du groupe reste à obtenir.

L’assistance IA de P4.1 porte sur la structuration des documents, la proposition de mots-clés et de requêtes à examiner, et les vérifications techniques du journal. Pour la suite de P4, elle peut faciliter l’organisation, la préparation des outils et les opérations répétitives. Déclarer la collaboration selon la Lecture 2 et l’énoncé. Pour chaque contribution, consigner l’outil, la date, la tâche, la nature de l’aide, le document concerné et la vérification réellement effectuée. Mohammed réalise la sélection, la lecture, l’extraction, le contrôle des quartiles, l’interprétation et la rédaction scientifique. Toute source scientifique retenue doit être citée.

**À soumettre par Mohammed à la validation du groupe avant la collecte définitive** — questions et périmètre, bases et requêtes après pilotage, critères et arbitrages, règle de catégorie, éventuelle substitution de classement et modalités de déclaration.

## 9. Application P11.2 du protocole

### 9.1 Réutilisation du repérage existant

La vérification P11.2 a repris les 20 candidats A1–D5 et la réserve C6 du rapport `codex_bibliographic_report.md`. Elle n'a pas reconstitué une campagne Scopus ou Web of Science et n'a attribué aucun volume à une recherche ancienne non journalisée.

Les opérations effectivement réalisées le 25 décembre 2026 sont consignées dans `search_log.csv` : vérification en lots des DOI et métadonnées, localisation des textes intégraux publics, extraction factuelle assistée, contrôle ciblé de C4/C5/C6, D2, D5 et B2/B3, ainsi qu'une recherche limitée de remplacement pour C5.

### 9.2 Sources de vérification réellement utilisées

- DOI.org et Crossref pour les métadonnées ;
- pages éditeur pour les notices publiées ;
- PubMed, Europe PMC et PubMed Central pour les textes publics ;
- OpenAlex pour le statut d'accès et les versions ;
- arXiv pour la version soumise de C4 ;
- liens SCImago déjà consignés par Codex.

La vérification directe des pages annuelles SCImago a été bloquée par HTTP 403. Les couples revue/année/catégorie ont ensuite été recoupés avec le panel institutionnel de Dorado et al. (West Visayas State University), déposé sur Zenodo sous le DOI `10.5281/zenodo.22954453`. Ce panel conserve le `source_id`, le nom et la somme de contrôle de l'export annuel SCImago, la catégorie, le quartile publié et le score SJR. Les valeurs sont documentées, mais aucune validation humaine n'est revendiquée.

### 9.3 Décision proposée sur C5, C6 et R1

Aucune copie intégrale publique et légale de C5 n'a été trouvée. La recherche n'est pas poursuivie. C5 est exclu de la liste proposée, sauf si Mohammed possède déjà un accès institutionnel autorisé.

C6 reste une réserve conceptuelle accessible sur les prompts, le RAG architectural et les garde-fous. Il ne fournit aucune évaluation empirique.

Le candidat ciblé R1, Kim et al. (2025), DOI `10.4258/hir.2025.31.2.136`, est proposé comme remplacement : texte intégral public, étude empirique RAG et classement documentaire SJR Q2 2025 dans Health Informatics. Sa sélection finale, ses limites et l'acceptation de la catégorie restent à valider humainement.

### 9.4 Livrables de vérification

- `articles_comparative_grid.csv` : faits préremplis et statuts ;
- `articles_verification.md` : preuves, anomalies et checklist humaine ;
- `state_of_the_art.md` : structure comparative en anglais, non définitive ;
- `../references.bib` : 20 références proposées plus le corrigendum D2.

### 9.5 Niveau de preuve et validation finale

Les statuts de la grille indiquent que les métadonnées et faits ont d'abord été recoupés à partir de sources publiques accessibles avec assistance IA. Mohammed Belefqih a ensuite communiqué le 25 décembre 2026 la validation humaine des lectures, des quartiles, de la sélection et de l'interprétation scientifique.

La sélection finale contient 20 articles, cinq par axe. C4 est conservé avec la version soumise consultée explicitement documentée ; C5 est exclu ; R1 est intégré ; C6 reste une réserve conceptuelle ; le corrigendum D2 et la double datation D5 sont conservés. Les anomalies des articles sources restent signalées comme limites.
