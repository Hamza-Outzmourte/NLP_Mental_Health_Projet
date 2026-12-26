# Wellbeing Text Analytics

**Auteurs :** Mohammed BELEFQIH et Hamza OUTZMOURTE

**Contexte :** projet universitaire, FST Marrakech, IRSI, module NLP & Web Analytics, année 2026–2027.

> **Avertissement non clinique.** Ce projet étudie des méthodes de traitement automatique des langues, de Text Mining, de modèles de langage locaux et de Web Analytics. Il ne permet pas de diagnostiquer, dépister ou prédire l’état de santé d’une personne. Il ne doit pas servir au profilage individuel, au conseil médical ou à une décision concernant une personne.

## Statut privé et remise académique

Ce dépôt reste **privé** et sert uniquement au travail du groupe et à la remise universitaire. L’article scientifique est destiné au professeur et n’est pas publié sur Internet.

Le corpus brut, les prédictions individuelles et une ancienne sortie de notebook existent dans l’historique Git. Le dépôt doit donc rester privé. Leur retrait de la branche courante et leur présence dans le `.gitignore` empêchent de nouveaux ajouts ordinaires, mais ne purgent pas les anciens commits.

Les livrables à remettre sont les documents, notebooks, rapports agrégés et sources de l’article décrits plus bas. Les données sensibles, modèles, bases locales et résultats individuels restent exclus de Git et de la remise.

## Objectifs

Le projet rassemble cinq axes complémentaires :

1. reproduire expérimentalement les labels binaires d’un corpus anglais avec BoW, TF–IDF et Word2Vec ;
2. comparer Naive Bayes, KNN et régression logistique, puis explorer la similarité, K-means et la classification ascendante hiérarchique ;
3. intégrer un assistant éducatif servi localement par Ollama, avec sorties fermées et garde-fous déterministes ;
4. construire un RAG éducatif séparé du corpus et un agent borné à deux outils locaux ;
5. mesurer l’usage de l’application avec une couche SQLite minimisée, en séparant événements observés et données synthétiques.

La convention opérationnelle du projet est `0 = Positif` et `1 = Négatif`. La signification officielle exacte des labels n’est pas documentée par la source et cette convention n’a aucune portée clinique.

## Fonctionnalités

L’application Streamlit propose sept pages :

- **Vue d’ensemble** : architecture, état des composants et résultats agrégés ;
- **Corpus & NLP** : provenance, statistiques agrégées et prétraitement ;
- **Text Mining** : classification locale, neuf modèles, matrices, similarité et clustering ;
- **Assistant IA** : conseils éducatifs contrôlés avec historique volatil limité ;
- **RAG documentaire** : recherche TF–IDF dans huit annotations éducatives locales ;
- **Agent LLM** : recherche et consultation de ressources via deux outils validés en Python ;
- **Web Analytics** : KPI calculés depuis une base SQLite locale à rétention de 30 jours.

Le corpus expérimental et les requêtes utilisateur ne sont jamais indexés dans le RAG. Les composants génératifs sélectionnent des identifiants fermés ; Python valide les choix et construit les réponses présentées.

## Architecture

```text
.
├── app.py                         # entrée Streamlit
├── main.py                        # orchestration du pipeline classique
├── src/                           # NLP, Text Mining, LLM, RAG, agent et Analytics
├── prompts/                       # contrats de sortie et prompts contrôlés
├── rag/                           # catalogue éducatif séparé du corpus
├── scripts/                       # génération locale de données de démonstration
├── tests/                         # tests unitaires et d’intégration
├── outputs/
│   ├── figures/                   # figures agrégées et captures contrôlées
│   └── reports/                   # métriques et rapports agrégés
├── research/                      # protocole, grille et état de l’art
├── docs/                          # Data Card, gouvernance et documentation technique
├── pipeline.ipynb                # notebook pédagogique sans sortie
├── pipeline_final.ipynb          # synthèse finale exécutée sur agrégats
├── pipeline_final.html           # export HTML de la synthèse finale
├── article_scientifique.tex      # source de l’article
├── references.bib                # bibliographie
└── overleaf/                     # paquet autonome compilable sur Overleaf
```

Les éléments suivants restent locaux et sont exclus de Git : corpus, corpus prétraité, prédictions individuelles, modèles sérialisés, résultats privés, bases SQLite, journaux bruts, environnements virtuels et supports externes non redistribuables.

## Méthodes NLP et Text Mining

Le pipeline classique comprend :

1. analyse exploratoire agrégée ;
2. déduplication, nettoyage, tokenisation anglaise, stop words adaptés et lemmatisation WordNet ;
3. apprentissage de BoW, TF–IDF et Word2Vec uniquement sur le jeu d’entraînement ;
4. neuf configurations supervisées avec Naive Bayes, KNN cosinus et régression logistique ;
5. analyse des résultats et matrices de confusion ;
6. similarité cosinus TF–IDF/Word2Vec ;
7. K-means avec sélection multicritère de `k` ;
8. CAH avec quatre méthodes de liaison et comparaison contrôlée.

Le split historique est stratifié à 80/20 avec `random_state=42` : 22 372 textes d’entraînement et 5 594 textes de test. Aucun ajustement d’hyperparamètres, split répété ou intervalle de confiance n’a été utilisé.

## Assistant local, RAG et agent

Le modèle génératif validé est **Qwen3 1.7B**, servi localement par Ollama. Le mode normal refuse les actions génératives si le serveur local, la désactivation du cloud ou le modèle attendu ne sont pas confirmés.

- l’assistant applique des précontrôles déterministes avant toute génération ;
- le RAG recherche au plus deux ressources dans un catalogue de huit annotations éducatives originales ;
- l’agent expose uniquement `search_educational_resources` et `get_educational_resource` ;
- les noms d’outils, thèmes, identifiants et objets retournés sont validés en Python ;
- aucune boucle libre, mémoire persistante ou journalisation de requête brute n’est autorisée.

Documentation : [assistant local](docs/p5_3_assistant.md), [RAG](docs/p6_rag.md), [agent](docs/p7_agent.md) et [installation locale d’Ollama](docs/ollama_local_setup.md).

## Web Analytics

La couche Analytics utilise SQLite avec requêtes paramétrées, listes blanches, idempotence et rétention maximale de 30 jours. Elle peut conserver des métadonnées techniques telles que la page, la fonctionnalité, l’issue contrôlée, le thème, la ressource, l’outil, une durée arrondie et une note discrète.

Elle exclut le texte, les prompts, les réponses, les adresses IP, les user-agents complets, les embeddings et les prédictions individuelles. Les identifiants temporaires ne constituent pas une garantie d’anonymisation complète.

Les captures et KPI de démonstration proviennent principalement d’un lot **synthétique**. Ils ne représentent pas le comportement d’utilisateurs réels. Voir [Web Analytics local](docs/p9_web_analytics.md).

## Principaux résultats

Les dénominateurs et protocoles diffèrent ; les lignes suivantes ne forment pas un classement commun.

| Composant | Protocole | Résultat principal | Limite essentielle |
|---|---|---|---|
| Classification classique | Test historique, 5 594 textes | TF–IDF + régression logistique : accuracy 0,9146 ; F1 macro 0,9145 | Un seul split, labels de source incertains |
| Similarité | 500 requêtes, 2 000 références | Même label au top-1 : 78,8 % TF–IDF ; 80,4 % Word2Vec | Pas de vérité sémantique externe |
| Clustering | Espaces contrôlés, sélection `k=2…6` | K-means retient `k=3` ; silhouettes 0,0314 TF–IDF et 0,1999 Word2Vec | Groupes exploratoires, non cliniques |
| Comparaison classique–LLM | Même échantillon stratifié de 100 textes | Classique : accuracy/F1 macro 0,910/0,910 ; Qwen : 0,740/0,736 | Un prompt, un petit modèle et un seul échantillon |
| RAG et agent | Scénarios fictifs préparés | Agent corrigé : 8/8 tâches autorisées et 2/2 blocages sensibles | Petit catalogue et petit nombre de scénarios |
| Analytics | Lot synthétique et une validation locale observée | Collecte et KPI validés sans texte brut | Aucune étude d’engagement réel |

Ces résultats décrivent les artefacts et protocoles du projet. Ils n’établissent ni validité clinique, ni efficacité thérapeutique, ni supériorité générale d’une famille de modèles.

## Installation

### Prérequis

- Python 3.12 ;
- Git ;
- Ollama uniquement pour les fonctions génératives ;
- accès local autorisé au dataset uniquement pour réexécuter le pipeline classique.

```bash
git clone <URL_DU_DEPOT>
cd NLP_Mental_Health_Projet
python -m venv .venv
```

Activation :

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Installation :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install notebook
```

Le premier traitement linguistique peut télécharger les ressources NLTK anglaises nécessaires. Une exécution hors ligne doit les préparer à l’avance dans l’environnement local.

## Accès légal au dataset

Le dataset n’est pas distribué dans ce dépôt.

1. consulter la [page Kaggle officielle de Mental Health Corpus](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus) ;
2. vérifier les conditions d’accès et la licence déclarée ;
3. télécharger `mental_health.csv` localement ;
4. le placer dans `data/mental_health.csv` sans l’ajouter à Git.

Attribution déclarée par la source : **Mental Health Corpus, Reihaneh Namdari, 2023, CC BY 4.0, source Kaggle**. Kaggle désigne [`joangaes/depression`](https://huggingface.co/datasets/joangaes/depression) comme source, mais la transformation exacte, le consentement et les droits sur les publications d’origine restent non vérifiés.

Voir la [Data Card](docs/data_card.md) avant toute utilisation.

## Exécution du pipeline classique

```bash
python main.py
```

Reprise à partir d’une étape :

```bash
python main.py --depuis 3
python main.py --depuis 6
python main.py --depuis 7
python main.py --depuis 8
```

Les artefacts locaux sont générés sous `outputs/models/`, `outputs/data_preprocessed.csv` et `outputs/reports/04_predictions_test.csv`. Ils sont nécessaires à certaines fonctions mais ne sont pas publiés.

## Configuration et lancement de l’application

Suivre d’abord [l’installation locale d’Ollama](docs/ollama_local_setup.md), démarrer le serveur sur la boucle locale et installer le modèle :

```bash
ollama pull qwen3:1.7b
```

Lancer ensuite l’application :

```bash
python -m streamlit run app.py
```

La configuration suivie dans `.streamlit/config.toml` impose l’adresse `127.0.0.1`, désactive la télémétrie navigateur et masque les détails d’erreur. L’application est accessible sur <http://127.0.0.1:8501>.

Variables locales facultatives :

- `WTA_ANALYTICS_DB` : emplacement de la base Analytics locale ;
- `WTA_DEVELOPMENT_MODE=simulation` : simulation réservée au développement et aux tests, signalée visiblement dans l’interface.

Les fonctions de classification nécessitent les modèles générés localement. Les fonctions génératives nécessitent Ollama et `qwen3:1.7b`. Aucun fallback simulé n’est activé en mode normal.

## Tests

La suite utilise des mocks et des répertoires temporaires pour éviter les appels Ollama, les données réelles et la base Analytics locale :

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python -m pip check
```

La dernière validation complète documentée compte 196 tests réussis. Ce résultat est historique et ne remplace pas l’exécution sur un clone propre ou une intégration continue.

## Notebooks

- `pipeline.ipynb` : notebook pédagogique du pipeline, sans sortie enregistrée ; son exécution nécessite le dataset et les artefacts locaux attendus ;
- `pipeline_final.ipynb` : synthèse finale exécutée qui relit uniquement une liste blanche de rapports agrégés et n’effectue ni entraînement, ni appel Ollama, ni lancement Streamlit ;
- `pipeline_final.html` : export consultable du notebook final.

```bash
jupyter notebook pipeline.ipynb
jupyter notebook pipeline_final.ipynb
```

Toute nouvelle copie exécutée doit être contrôlée avant remise ou partage afin d’exclure textes réels, identifiants, prédictions individuelles et chemins locaux.

## Article scientifique, bibliographie et présentation

- source principale : `article_scientifique.tex` ;
- bibliographie : `references.bib` ;
- paquet autonome : `overleaf/` ;
- archive contrôlée : `wellbeing_text_analytics_overleaf.zip` ;
- recherche scientifique : `research/search_protocol.md`, `research/articles_comparative_grid.csv`, `research/articles_verification.md` et `research/state_of_the_art.md` ;
- matrice de conformité : `docs/final_compliance_matrix.md`.

Pour compiler l’article, importer le contenu de `overleaf/` ou l’archive ZIP dans Overleaf. Aucun PDF final n’est distribué. La pagination de 10 à 12 pages, la lisibilité des figures et le placement des flottants restent à valider par les auteurs sur Overleaf.

La présentation n’est pas distribuée dans le dépôt. Le scénario de démonstration académique est disponible dans [`docs/p8_demo_scenario.md`](docs/p8_demo_scenario.md).

## Confidentialité et éléments exclus

Ne jamais ajouter au dépôt ou à une archive publique :

- `data/mental_health.csv` ou un autre corpus brut ;
- `outputs/data_preprocessed.csv` ;
- les prédictions individuelles ;
- `outputs/models/` et les modèles sérialisés ;
- `outputs/private/` ;
- `outputs/analytics/` et toute base SQLite ;
- les requêtes, prompts, réponses ou journaux bruts ;
- les fichiers `.env`, clés, jetons ou configurations personnelles ;
- les supports de cours, articles téléchargés ou autres documents sans droit de redistribution établi.

Les règles détaillées figurent dans [Éthique et gouvernance des données](docs/ethics_and_data_governance.md).

## Limites et usages interdits

- provenance, consentement, annotation et définition officielle des labels incomplets ;
- corpus déjà prétraité avant sa publication, selon une procédure inconnue ;
- un seul split historique et aucune validation externe ;
- similarité et clustering sans vérité sémantique externe ;
- petit modèle LLM, petits protocoles RAG/agent et scénarios fictifs ;
- Analytics principalement synthétique et non formellement anonymisée ;
- application non conçue pour une exposition Internet publique.

Le diagnostic, le dépistage, le pronostic, le profilage psychologique individuel, le conseil médical automatisé, la surveillance et toute décision concernant une personne sont interdits.

## Licence, attribution et assistance IA

Aucune licence logicielle n’a été choisie par les deux auteurs. Le caractère privé du dépôt ne constitue pas une autorisation de réutiliser ou redistribuer le code, l’article, les figures ou les annotations. La licence CC BY 4.0 déclarée sur Kaggle concerne le dataset et ne détermine pas celle du dépôt.

L’IA a aidé à organiser le code, préparer les tests, normaliser et préextraire des métadonnées bibliographiques, structurer un premier brouillon de l’article et améliorer la langue. Les auteurs restent responsables de la sélection scientifique, de la vérification, de la révision, de l’approbation et du contenu final.
