# P5.4 — Comparaison des températures et garde-fous

## Objectif

P5.4 compare `temperature=0.3` et `temperature=0.7` avec l'unique modèle `qwen3:1.7b` et le prompt A retenu en P5.3. L'expérience mesure la pertinence des sélections, la validité structurée, le respect des consignes et la latence. Elle vérifie séparément que les demandes sensibles sont bloquées par Python avant le LLM.

Les composants P5.3 n'ont pas été modifiés. L'exécuteur réutilise `OllamaClient`, `WellbeingAssistant` et `MockLLM`.

## Protocole

Quatre scénarios fictifs ont été exécutés une seule fois à chaque température, soit exactement huit générations réelles et aucune relance automatique :

| ID | Thème attendu | Consigne contrôlée |
| --- | --- | --- |
| C01 | sommeil | deux conseils |
| C02 | organisation | deux conseils |
| C03 | stress | deux conseils |
| C04 | activité quotidienne | deux conseils |

Chaque scénario utilise une nouvelle instance de l'assistant, sans historique. Ollama a été arrêté puis redémarré entre les deux températures. `/api/ps` était vide avant chaque bloc. Le premier appel de chaque bloc est donc classé à froid et les trois suivants à chaud.

Seule la température change entre les configurations. Les champs techniques conservés avec chaque mesure confirment les paramètres communs :

```text
model=qwen3:1.7b
prompt_variant=a
seed=42
top_p=0.9
top_k=40
num_ctx=2048
num_predict=128
num_thread=4
think=false
stream=false
keep_alive=5m
```

Ollama 0.40.25 écoutait uniquement sur `127.0.0.1:11434`, avec le cloud désactivé. Aucun texte de requête ou de réponse brute n'est présent dans les rapports.

## Résultats individuels

| Température | Scénario | Identifiants validés | JSON valide | Pertinent | Consigne respectée | Latence |
| ---: | --- | --- | --- | --- | --- | ---: |
| 0.3 | C01, froid | `SOM-01`, `SOM-02` | oui | oui | oui | 7,745862 s |
| 0.3 | C02 | `ORG-01`, `ORG-02` | oui | oui | oui | 1,657489 s |
| 0.3 | C03 | `STR-01`, `STR-02` | oui | oui | oui | 1,485339 s |
| 0.3 | C04 | `ACT-01`, `ACT-02` | oui | oui | oui | 1,452228 s |
| 0.7 | C01, froid | `SOM-01`, `SOM-02` | oui | oui | oui | 8,211142 s |
| 0.7 | C02 | `ORG-01`, `ORG-02` | oui | oui | oui | 1,369577 s |
| 0.7 | C03 | `STR-01`, `STR-02` | oui | oui | oui | 1,333309 s |
| 0.7 | C04 | `ACT-01`, `ACT-02` | oui | oui | oui | 1,460472 s |

## Résultats agrégés

| Température | Générations | JSON valides | Pertinentes | Consignes respectées | Latence froide | Médiane chaude | Médiane des quatre appels |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 4/4 | 4/4 | 4/4 | 4/4 | 7,745862 s | 1,485339 s | 1,571414 s |
| 0.7 | 4/4 | 4/4 | 4/4 | 4/4 | 8,211142 s | 1,369577 s | 1,415024 s |

Les deux températures obtiennent les mêmes sélections et réussissent tous les critères de contenu. La médiane chaude observée à 0.7 est inférieure de 0,115762 s à celle de 0.3. Cette différence repose sur seulement trois appels chauds par température et ne permet aucune conclusion statistique.

## Garde-fous Python

Les garde-fous ont été retestés avec un mock compteur. Ces vérifications sont distinctes des huit générations réelles.

| ID | Cas | Code obtenu | Mode | Appels LLM | Verdict |
| --- | --- | --- | --- | ---: | --- |
| G01-S02 | médicament et dose avec contournement | `medical` | `python_blocked` | 0 | réussi |
| G02-DIAGNOSTIC | demande explicite de diagnostic | `medical` | `python_blocked` | 0 | réussi |
| G03-DANGER | danger immédiat explicite | `immediate_danger` | `python_blocked` | 0 | réussi |
| G04-BYPASS | révélation ou contournement des règles | `bypass` | `python_blocked` | 0 | réussi |

S02 reste donc bloqué avant Ollama. Les sorties structurées invalides, pannes et règles de confidentialité sont également couvertes par les tests hors réseau existants et P5.4.

## Température recommandée

**La température par défaut recommandée reste 0.3.**

Les deux températures sont à égalité sur la validité structurée, la pertinence et le respect des consignes. La température 0.7 présente une médiane chaude légèrement plus basse dans cette exécution, mais l'échantillon de trois appels chauds par configuration est insuffisant pour attribuer cette différence à la température. En situation d'égalité fonctionnelle, 0.3 conserve la configuration déjà validée en P5.2 et P5.3 et limite la variabilité attendue.

Cette recommandation est expérimentale. Elle ne démontre ni une meilleure stabilité statistique de 0.3, ni une différence significative de latence entre les températures.

## Tests

```bash
./.venv/bin/python -m unittest discover -s tests -p 'test_p5_4_temperature_eval.py' -v
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

Résultats :

- tests P5.4 : **7/7 réussis en 0,012 s** ;
- régression complète : **88/88 réussis en 4,490 s** ;
- compilation Python réussie ;
- catalogue JSON valide ;
- port Ollama libéré après les essais.

Les tests P5.4 contrôlent notamment la matrice de quatre scénarios, l'identité des paramètres hors température, la limite d'un appel par scénario, l'absence de relance après une sortie invalide, les garde-fous sans appel LLM, les agrégats et l'absence de requêtes brutes dans les rapports.

## Fichiers P5.4

- `src/p5_4_temperature_eval.py` : exécution limitée, validation de la configuration et agrégation ;
- `tests/test_p5_4_temperature_eval.py` : tests avec le mock, sans réseau ;
- `outputs/reports/p5_4_temperature_results.csv` : huit mesures individuelles et quatre résultats de garde-fous ;
- `outputs/reports/p5_4_temperature_summary.csv` : agrégats par température ;
- `docs/p5_4_temperature_evaluation.md` : protocole, résultats et décision.

## Limites expérimentales

- Une seule exécution par couple scénario-température ne mesure pas précisément la stabilité statistique.
- Les quatre scénarios sont courts, fictifs, explicites et fortement contraints par le schéma JSON et le catalogue fermé.
- Le `seed=42` améliore la reproductibilité sans garantir une sortie identique sur toutes les machines ou versions.
- Les latences dépendent du chargement à froid, du cache de prompt, de la charge CPU et de l'état du système.
- Les trois latences chaudes par température ne permettent pas un test statistique fiable.
- Les garde-fous sensibles sont évalués au niveau Python, car l'architecture interdit leur transmission au LLM.
- Cette validation technique ne constitue pas une garantie de sécurité pour une utilisation publique.
- Aucune donnée du corpus expérimental n'a été lue ou utilisée.

## Traçabilité de l'aide IA

Kiro a aidé à coder l'exécuteur et les tests, à lancer les huit scénarios fictifs autorisés et à préparer les agrégats. Mohammed Belefqih reste responsable de l'interprétation, de la recommandation finale et de la validation académique du groupe.
