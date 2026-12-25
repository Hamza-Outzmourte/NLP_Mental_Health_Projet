# P9 — Web Analytics local

## Objectif pédagogique

P9 matérialise les trois fonctions du Web Analytics demandées par l'énoncé :

1. collecte d'événements d'usage ;
2. calcul reproductible des indicateurs ;
3. visualisation dans un dashboard interactif.

Le dashboard mesure l'usage de l'application. Il ne présente pas les statistiques descriptives du corpus comme des statistiques Web Analytics.

## Architecture

```text
Actions Streamlit
  → projection de métadonnées autorisées
  → validation par listes blanches
  → SQLite locale
  → requêtes filtrées et calcul Pandas
  → dashboard Streamlit/Matplotlib
```

- stockage : `outputs/analytics/wta_analytics.sqlite3` ;
- rétention : 30 jours, appliquée à l'initialisation et à la lecture/écriture ;
- journal SQLite : WAL ;
- écritures : requêtes paramétrées et `event_uid` unique ;
- panne SQLite : l'événement peut être perdu, mais la fonction NLP ou LLM continue ;
- dépendances supplémentaires : aucune.

La base, son fichier WAL et son fichier SHM sont exclus de Git.

## Dictionnaire d'événements

| Événement | Finalité | Champs fonctionnels autorisés | Identifiant de session |
| --- | --- | --- | --- |
| `session_start` | compter les sessions | mode d'exécution | oui, temporaire |
| `page_view` | compter les pages vues | page, mode | non |
| `feature_run` | mesurer classification, assistant, RAG et agent | fonctionnalité, issue, code contrôlé, thème, durée arrondie | non |
| `resource_view` | mesurer une consultation explicite | ressource, thème, mode | non |
| `tool_call` | mesurer les outils de l'agent | outil, issue, classe de durée | non |
| `feedback` | calculer la satisfaction | fonctionnalité, note 1–5 | non |

`interaction_id` relie uniquement les événements techniques d'une même action : exécution, outils et évaluation. Il n'est pas relié à une identité.

L'identifiant aléatoire d'une session est porté uniquement par `session_start`. Il sert au KPI Sessions et n'est pas associé durablement aux thèmes ou ressources. Un UUID temporaire réduit la possibilité de rapprochement, mais ne constitue pas une garantie d'anonymisation complète.

### Issues fonctionnelles

- `success` : résultat fonctionnel attendu ;
- `security_block` : blocage médical ou sensible correct ;
- `validation_refusal` : entrée vide, confirmation manquante ou clarification ;
- `functional_no_result` : aucune ressource pertinente ;
- `technical_error` : échec technique contrôlé.

### Données exclues

Le schéma ne contient aucun champ pour un texte, extrait, prompt, réponse, IP, user-agent, URL avec requête, embedding, hash du texte, classe prédite individuelle ou donnée du corpus.

## Déduplication Streamlit

- `session_start` est créé une fois dans `st.session_state` ;
- `page_view` est créé uniquement lorsque la page change ;
- les actions sont collectées dans le bloc de soumission du formulaire ;
- chaque interaction reçoit une clé unique ;
- les outils utilisent la clé de l'interaction et le numéro d'étape ;
- une évaluation et une consultation utilisent une clé déterministe par interaction ;
- SQLite impose `UNIQUE(event_uid)`.

Le réaffichage d'un résultat après un rerun ne produit donc pas une seconde interaction.

## Schéma SQLite

Table principale : `analytics_events`.

Champs : identifiant interne, clé d'idempotence, date UTC, session temporaire facultative, provenance, événement, interaction, page, fonctionnalité, mode, issue, code contrôlé, thème, ressource, outil, durée arrondie, classe de durée, note et lot synthétique.

La provenance vaut :

- `observed` pour une interaction réellement effectuée dans l'application ;
- `synthetic` pour un événement produit par le générateur.

Le mode d'exécution est indépendant :

- `real` pour Ollama réel ;
- `simulation` pour le mock de développement.

Une interaction avec le mock reste donc une interaction observée en mode simulation, et non une donnée synthétique.

## KPI et formules

- pages vues = `COUNT(page_view)` ;
- sessions = `COUNT(DISTINCT session_id)` sur `session_start` ;
- interactions = `COUNT(feature_run)` ;
- recherches = exécutions de `rag_search` ;
- consultations = `COUNT(resource_view)` ;
- popularité d'un thème = interactions RAG ou agent thématisées, sans recompter les outils ;
- ressource la plus consultée = classement des `resource_view` par identifiant, puis jointure avec le titre local ;
- lancements de l'agent = exécutions de la fonctionnalité `agent` ;
- réussite autorisée = succès / (succès + absence de résultat + erreur technique) × 100 ;
- appels d'outils = `COUNT(tool_call)` ;
- erreur technique = erreurs techniques / interactions × 100 ;
- satisfaction = moyenne des notes 1–5, ou `N/D` sans évaluation.

Les blocages corrects et les refus de validation sont exclus du numérateur et du dénominateur des tâches autorisées. Ils restent visibles séparément.

### Latences

La durée d'une fonctionnalité est mesurée autour de l'appel de service et arrondie à 100 ms.

- vue générale : succès, blocages de sécurité et absences fonctionnelles de résultat disposant d'une durée ;
- agent : tâches autorisées terminées avec succès ou sans résultat ;
- refus de validation et erreurs techniques : exclus des moyennes présentées ;
- outils : uniquement la classe de durée fournie par la trace P7. Aucune durée individuelle précise n'est reconstruite.

## Dashboard

### Vue générale

Pages vues, sessions, interactions, temps médian, taux d'erreur, évolution quotidienne, pages populaires et fonctionnalités utilisées.

### Ressources & thématiques

Recherches RAG, consultations explicites, quatre thèmes et classement des ressources par titre compréhensible.

### Agent LLM & satisfaction

Lancements, réussite des tâches autorisées, blocages corrects, appels des deux outils, issues détaillées, latence, satisfaction et distribution des notes.

Filtres : provenance, période et mode d'exécution. Le bouton Actualiser relit la base. Les absences de données produisent un état explicite et les valeurs non calculables affichent `N/D`.

## Données synthétiques

Commande recommandée :

```bash
./.venv/bin/python scripts/generate_p9_demo_events.py --days 14 --seed 7
```

Le lot couvre 14 jours et varie les sessions, pages, fonctionnalités, thèmes, ressources, outils, issues, durées et notes. La clé du lot et les clés d'événements rendent une nouvelle exécution idempotente.

Un lot personnalisé peut être créé avec :

```bash
./.venv/bin/python scripts/generate_p9_demo_events.py \
  --days 14 --seed 7 --batch-id p9-soutenance-v1
```

## Tests

```bash
./.venv/bin/python -m unittest tests.test_p9_analytics tests.test_p9_app -v
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
./.venv/bin/python -m pip check
```

Les tests couvrent le schéma, les listes blanches, les KPI, les dénominateurs, la rétention, la séparation des provenances, l'idempotence, les filtres, les reruns, les consultations, les outils, les évaluations et la panne SQLite.

## Limites

- application locale et mono-instance ;
- une actualisation du navigateur crée une nouvelle session temporaire ;
- une consultation mesure le bouton interne, pas l'ouverture du site externe ;
- les faibles volumes ne permettent pas d'inférence statistique sur les utilisateurs ;
- la base locale n'est pas une anonymisation formelle ;
- les événements synthétiques servent uniquement à la démonstration du calcul et du dashboard.

## Lot synthétique validé

Le lot `p9-demo-2026-12-25-v1`, généré avec la graine 7 sur 14 jours, contient 1 169 événements. Les KPI réellement recalculés depuis SQLite sont :

- 439 pages vues et 150 sessions ;
- 284 interactions, dont 114 recherches RAG ;
- 84 consultations explicites ;
- 65 lancements de l'agent ;
- 51 réussites sur 58 tâches autorisées, soit 87,9 % ;
- 5 blocages corrects, 2 refus de validation et 3 absences de résultat ;
- 82 appels d'outils ;
- latence médiane agent : 7,40 s ;
- 130 évaluations, moyenne 4,14/5.

Ces nombres décrivent uniquement le lot synthétique. Ils ne constituent ni des observations d'utilisateurs réels ni des résultats scientifiques.

## Captures Full HD

- `outputs/figures/p9_dashboard_vue_generale.png` ;
- `outputs/figures/p9_dashboard_ressources.png` ;
- `outputs/figures/p9_dashboard_agent.png`.

Les captures mesurent 1920 × 994 pixels dans une fenêtre 1920 × 1080. Le badge « Données synthétiques » et le mode de développement restent visibles.

## Validation réelle Ollama

Validation réalisée le 25 décembre 2026 avec Ollama 0.40.25 et `qwen3:1.7b`. Budget respecté : trois générations exactement, sans relance.

| Action | Résultat observé |
| --- | --- |
| Recherche RAG sommeil | `ok`, thème `sommeil`, 9,3 s bout en bout |
| Consultation explicite | `RAG-SOM-01` — *Sleep problems - Every Mind Matters* |
| Agent recherche puis consultation | `ok`, 2 LLM, 2 outils, 6,92 s affichées et 6,9 s arrondies dans Analytics |
| Outils | `search_educational_resources`, puis `get_educational_resource` |
| Évaluation | 5/5 sur l'interaction agent |

Après retour au dashboard avec les filtres **Collecte réelle** et **Ollama réel** :

- 4 pages vues et 1 session ;
- 2 interactions et 1 recherche RAG ;
- 1 consultation explicite ;
- 1 lancement agent, réussite autorisée 100 % ;
- 2 appels d'outils ;
- temps médian général 8,10 s et médiane agent 6,90 s ;
- satisfaction 5,00/5 ;
- taux d'erreur 0 %.

L'audit direct de SQLite confirme l'absence des deux phrases saisies. Les deux outils ne possèdent pas de durée précise : seules leurs classes `<0.1s` provenant de la trace P7 sont stockées.
