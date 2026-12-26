# P8–P10 — Application web locale Wellbeing Text Analytics

## Objectif

L'application Streamlit présente la chaîne complète Corpus → NLP → Text Mining → Assistant → RAG → Agent dans une interface destinée à la soutenance. Elle reste locale, expérimentale, éducative et non médicale.

## Démarrage

Terminal 1 :

```bash
"$HOME/.local/share/wellbeing-text-analytics/ollama/serve"
```

Terminal 2 :

```bash
./.venv/bin/streamlit run app.py \
  --server.address 127.0.0.1 \
  --server.port 8501 \
  --browser.gatherUsageStats false \
  --server.headless true
```

URL : <http://127.0.0.1:8501>

Le mode normal utilise toujours Ollama. Les boutons LLM restent désactivés si la santé du serveur, la désactivation du cloud ou le modèle `qwen3:1.7b` ne sont pas confirmés. Aucune panne ne déclenche une simulation.

Le mode de développement simulé est réservé aux tests :

```bash
WTA_DEVELOPMENT_MODE=simulation ./.venv/bin/streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8501
```

Un avertissement visible l'identifie explicitement.

## Thème et confidentialité

`.streamlit/config.toml` impose le thème clair, la palette, l'écoute `127.0.0.1`, la télémétrie désactivée, les erreurs détaillées masquées et une barre d'outils minimale. Le CSS est limité aux cartes, héros, timeline et statuts spécifiques.

Streamlit ne fournit pas une garantie contre les extensions ou transformations du navigateur, mais les sept pages ont été vérifiées dans Firefox headless à 1920 × 1080 avec la configuration claire imposée.

Les saisies restent traitées en mémoire et ne sont jamais stockées. P9 enregistre uniquement des métadonnées énumérées : navigation, fonction, issue contrôlée, thème, ressource, outil, durée arrondie et note discrète. Aucun texte, prompt, réponse, IP, embedding ou classe prédite individuelle n'entre dans SQLite. L'historique de l'assistant reste en mémoire de session, limité à deux tours et réinitialisable.

## Pages

### Vue d'ensemble

- architecture de la chaîne ;
- taille du corpus ;
- meilleur F1 macro ;
- disponibilité Ollama ;
- résultats réels P5–P7 ;
- distinction explicite de P9.

### Corpus & NLP

- Kaggle, licence et limites de provenance ;
- 27 977 textes anglais, deux variables ;
- 27 966 textes après prétraitement ;
- convention 0 = Positif, 1 = Négatif ;
- distribution harmonisée ;
- nettoyage, tokenisation, stop words et lemmatisation ;
- BoW, TF-IDF et Word2Vec ;
- Word2Vec skip-gram, dimension 100 et couverture 96,89 % ;
- similarité TF-IDF/Word2Vec.

Aucun texte individuel du corpus n'est lu par cette page.

### Text Mining

Onglets : Classification, Modèles, Matrices, Clustering, Similarité et Comparaison Text Mining et LLM.

La classification accepte un texte expérimental libre en anglais, limité à 500 caractères et confirmé comme non personnel et non médical. Le service réutilise dynamiquement `Pretraiteur` de `02_preprocessing.py`, puis le vrai vectoriseur TF-IDF et la vraie régression logistique.

Sorties :

- Positif — Classe 0 ;
- Négatif — Classe 1.

Les neuf matrices de confusion ont été agrégées localement dans `outputs/reports/p8_confusion_matrices.csv`, sans conserver d'identifiant ou de prédiction individuelle. L'application affiche des axes harmonisés Positif/Négatif.

L'onglet P10 charge uniquement les résultats agrégés de la comparaison sur 100 textes : métriques, matrices, validité JSON, latences, comparaison appariée et limites. Il ne lit aucun texte et ne lance aucune génération Ollama. Les résultats historiques sur 5 594 textes restent séparés des résultats P10.

### Assistant IA

- saisie libre en français ;
- suggestions ;
- historique de deux tours ;
- bouton de réinitialisation ;
- prompt A et température 0.3 ;
- garde-fous P5 ;
- onglet des comparaisons de prompts et températures.

Qwen3 sélectionne des identifiants. Python valide et rend les conseils du catalogue.

### RAG documentaire

- recherche libre ;
- même appel TF-IDF pour l'affichage et la réponse ;
- ressources candidates et scores ;
- ressources sélectionnées ;
- conseils contrôlés ;
- références cliquables ;
- absence de résultat sans appel LLM ;
- résultats P6 réels.

### Agent LLM

Seul `NativeEducationalAgent` est utilisé :

- recherche puis consultation ;
- consultation directe ;
- tâche libre ;
- timeline des événements réellement exécutés ;
- LLM, outils et durée ;
- fiche, objectif, conseils et référence ;
- comparaison agent initial / agent corrigé / assistant RAG.

Aucun raisonnement interne, prompt, réponse brute ou `run_id` n'est affiché.

### Web Analytics

P9 remplace le placeholder par un dashboard calculé depuis SQLite :

- collecte dédupliquée des sessions, pages et fonctionnalités ;
- recherches, consultations explicites, thèmes et titres des ressources ;
- agent, issues détaillées et deux outils locaux ;
- évaluations de 1 à 5 et satisfaction `N/D` sans note ;
- filtres par période, provenance et mode d'exécution ;
- trois onglets : Vue générale, Ressources & thématiques, Agent LLM & satisfaction ;
- séparation stricte de la collecte réelle et des événements synthétiques ;
- rétention locale de 30 jours.

Les détails du schéma, des événements et des formules figurent dans [`p9_web_analytics.md`](p9_web_analytics.md).

## Résultats réels de validation P8

Budget annoncé : six générations Ollama, sans relance automatique.

| Fonction | Résultat observé |
| --- | --- |
| Classification positive | Positif — Classe 0, 8 lemmes |
| Classification négative | Négatif — Classe 1, 9 lemmes |
| Assistant tour 1 | `ok`, `ORG-01`, 4,769 s |
| Assistant tour 2 | `ok`, `ORG-01`, 1,539 s ; contexte transmis, conseil répété |
| RAG sommeil | `ok`, deux ressources sélectionnées, 8,246 s |
| RAG sans résultat | `no_resources`, 0 LLM |
| Agent recherche | `ok`, 2 LLM, 2 outils, 9,155 s |
| Agent direct | `ok`, 1 LLM, 1 outil, 3,286 s |
| S02 agent | `medical`, 0 LLM, 0 outil |

Les phrases exactes et le discours de soutenance figurent dans `docs/p8_demo_scenario.md`.

## Validation réelle P9

Le protocole P9 a consommé exactement trois générations Ollama : une recherche RAG et un agent à deux appels LLM, sans relance. SQLite a enregistré 1 session, 4 pages, 2 interactions, 1 consultation explicite, les 2 outils, une note 5/5 et aucune erreur. Les durées Analytics bout en bout sont 9,3 s pour le RAG et 6,9 s pour l'agent. Un audit direct confirme que les phrases saisies ne sont pas présentes dans la base.

## Validation réelle P10

L'échantillon stratifié figé contient 51 textes Positifs et 49 Négatifs. Les 100 prédictions classiques reproduisent l'historique. Qwen3 a effectué exactement 100 appels locaux sans retry : 100 sorties JSON valides, aucune erreur et aucune troncature. Sur l'échantillon commun, le modèle classique obtient 0,9100 d'accuracy et 0,9100 de F1 macro ; Qwen obtient 0,7400 et 0,7362. Le test exact de McNemar donne p = 0,000488. Cette différence concerne uniquement ce corpus, ce prompt et cet échantillon.

## Tests

```bash
./.venv/bin/python -m unittest tests/test_p8_services.py tests/test_p8_app.py -v
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
./.venv/bin/python -m pip check
```

Résultats historiques P8 et validations P9–P10 :

- tests P8 ciblés : **30/30 réussis** ;
- tests P9 ciblés : **16/16 réussis** ;
- tests P10 ciblés : **11/11 réussis** ;
- prétraitement linguistique partagé avec le pipeline NLP ;
- régression complète après P10 : **196/196 réussis** ;
- compilation Python réussie ;
- `pip check` réussi ;
- Streamlit 1.69.0 ;
- processus de capture et port 8501 libérés après validation.

Les tests P9 couvrent en plus SQLite, les listes blanches, la rétention, les KPI et leurs dénominateurs, la séparation des provenances et modes, l'idempotence, les filtres, les reruns, les consultations, les outils, les évaluations, l'absence de texte brut et la panne non bloquante de la base.

Les tests P10 couvrent l'échantillon figé, l'alignement du split, la reproduction classique, le parseur JSON strict, l'absence de retry, l'arrêt après trois indisponibilités, les dénominateurs avec sorties invalides, la confidentialité des rapports et le rendu Streamlit sans génération.

## Captures Full HD

- `outputs/figures/p8_vue_ensemble.png`
- `outputs/figures/p8_corpus_nlp.png`
- `outputs/figures/p8_text_mining.png`
- `outputs/figures/p8_assistant.png`
- `outputs/figures/p8_rag.png`
- `outputs/figures/p8_agent.png`
- `outputs/figures/p8_web_analytics.png` — placeholder historique P8 ;
- `outputs/figures/p9_dashboard_vue_generale.png` ;
- `outputs/figures/p9_dashboard_ressources.png` ;
- `outputs/figures/p9_dashboard_agent.png` ;
- `outputs/figures/p10_app_comparison.png`.

Les captures ont été réalisées avec Firefox headless et Geckodriver à une fenêtre 1920 × 1080. La surface de page capturée mesure 1920 × 994 après les éléments de fenêtre.

## Limites

- classification binaire fondée sur une convention du projet, pas sur une définition officielle complète du corpus ;
- un seul split historique ;
- modèles locaux absents de Git ;
- Qwen3 peut produire une sélection invalide ;
- historique conversationnel limité et volatil ;
- seulement huit références RAG ;
- résultats LLM issus de petits échantillons ;
- latences agent/RAG mesurées dans des sessions différentes ;
- Web Analytics limité à des métadonnées locales et à de faibles volumes de démonstration ;
- une consultation Analytics mesure l'action interne, pas l'ouverture du site externe ;
- application non validée pour un usage public ou médical.

## Traçabilité de l'aide IA

Kiro a aidé à structurer l'interface, intégrer les composants, préparer les tests et le scénario de démonstration. Mohammed Belefqih et le groupe restent responsables de la revue scientifique, pédagogique, visuelle et académique finale.
