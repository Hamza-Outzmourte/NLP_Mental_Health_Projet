# P8 — Application web locale Wellbeing Text Analytics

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

Aucune saisie n'est écrite sur disque, envoyée à une API externe, placée dans le cache ou collectée par Analytics. L'historique de l'assistant reste en mémoire de session, limité à deux tours et réinitialisable.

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

Onglets : Classification, Modèles, Matrices, Clustering et Similarité.

La classification accepte un texte expérimental libre en anglais, limité à 500 caractères et confirmé comme non personnel et non médical. Le service réutilise dynamiquement `Pretraiteur` de `02_preprocessing.py`, puis le vrai vectoriseur TF-IDF et la vraie régression logistique.

Sorties :

- Positif — Classe 0 ;
- Négatif — Classe 1.

Les neuf matrices de confusion ont été agrégées localement dans `outputs/reports/p8_confusion_matrices.csv`, sans conserver d'identifiant ou de prédiction individuelle. L'application affiche des axes harmonisés Positif/Négatif.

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

Placeholder P9 uniquement. Aucune collecte ou base SQLite. La page distingue les futures statistiques d'usage des statistiques descriptives du corpus.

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

## Tests

```bash
./.venv/bin/python -m unittest tests/test_p8_services.py tests/test_p8_app.py -v
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
./.venv/bin/python -m pip check
```

Résultats :

- tests P8 ciblés : **30/30 réussis** ;
- prétraitement linguistique partagé avec le pipeline NLP ;
- régression complète : **169/169 réussis en 7,228 s** ;
- compilation Python réussie ;
- `pip check` réussi ;
- Streamlit 1.69.0 ;
- ports 8501 et 11434 libérés après validation.

Les tests couvrent les sept pages, le thème clair, la classification libre, les labels, le pipeline de prétraitement linguistique, la conversation, le reset, le RAG libre, les scores, les deux parcours agent, les garde-fous, les mocks de développement et l'absence de fallback.

## Captures Full HD

- `outputs/figures/p8_vue_ensemble.png`
- `outputs/figures/p8_corpus_nlp.png`
- `outputs/figures/p8_text_mining.png`
- `outputs/figures/p8_assistant.png`
- `outputs/figures/p8_rag.png`
- `outputs/figures/p8_agent.png`
- `outputs/figures/p8_web_analytics.png`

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
- Web Analytics non implémenté avant P9 ;
- application non validée pour un usage public ou médical.

## Traçabilité de l'aide IA

Kiro a aidé à structurer l'interface, intégrer les composants, préparer les tests et le scénario de démonstration. Mohammed Belefqih et le groupe restent responsables de la revue scientifique, pédagogique, visuelle et académique finale.
