# P6 — RAG éducatif local contrôlé

## Périmètre

Le prototype effectue une recherche TF-IDF dans une petite base locale de contenus éducatifs contrôlés, puis propose des références externes associées. Il ne consulte pas en temps réel le texte intégral des sites NHS ou OpenStax. Il ne télécharge, ne stocke et ne transmet au LLM aucun texte intégral de ces références.

Les éléments indexés sont des annotations éducatives originales du Groupe 7, préparées avec une assistance IA et validées pour ce projet académique. Les titres, organismes, liens et licences sont des métadonnées bibliographiques distinctes. Les références externes ne signifient pas que le NHS, OpenStax ou Rice University approuvent le prototype ou ses réponses.

Le corpus `mental_health.csv`, ses dérivés et les requêtes utilisateur sont exclus du catalogue et de l'index RAG.

## Architecture

1. Les garde-fous P5 classent la demande avant toute recherche.
2. `EducationalRetriever` recherche dans les annotations locales avec TF-IDF et similarité cosinus.
3. Une demande sans résultat au-dessus du seuil reçoit un message fixe sans appel LLM.
4. Qwen3 reçoit au plus deux identifiants, titres bibliographiques et annotations originales, marqués comme données non fiables.
5. Qwen3 retourne uniquement `theme`, `advice_ids` et `resource_ids` dans un JSON fermé.
6. Python vérifie que conseils et ressources partagent le même thème et que chaque ressource a réellement été récupérée.
7. Python construit la réponse depuis les fiches P5 et affiche les références depuis le catalogue local. Le LLM ne peut produire ni URL, ni titre, ni référence libre.

La méthode `EducationalRetriever.search(query, theme=None, limit=2)` reste réutilisable comme composant, mais aucun agent P7 n'est implémenté en P6.

## Catalogue documentaire

Le fichier `rag/educational_resources.fr.json` contient huit ressources, deux par thème. Chaque entrée distingue `project_annotation`, contenu original indexé, de `source_url`, `publisher`, `license_name` et `attribution`, métadonnées de la référence externe.

| ID | Thème | Référence externe | Organisme | Régime documenté |
| --- | --- | --- | --- | --- |
| `RAG-SOM-01` | sommeil | [Sleep problems - Every Mind Matters](https://www.nhs.uk/every-mind-matters/mental-health-issues/sleep/) | NHS England | OGL v3.0, lien seulement et annotation originale |
| `RAG-SOM-02` | sommeil | [Fall asleep faster and sleep better](https://www.nhs.uk/every-mind-matters/mental-wellbeing-tips/how-to-fall-asleep-faster-and-sleep-better/) | NHS England | OGL v3.0, lien seulement et annotation originale |
| `RAG-ORG-01` | organisation | [The Benefits of Time Management](https://openstax.org/books/college-success/pages/3-1-the-benefits-of-time-management) | OpenStax, Rice University | CC BY-NC-SA 4.0, référence bibliographique uniquement |
| `RAG-ORG-02` | organisation | [How to Manage Time](https://openstax.org/books/college-success/pages/3-4-how-to-manage-time) | OpenStax, Rice University | CC BY-NC-SA 4.0, référence bibliographique uniquement |
| `RAG-STR-01` | stress | [Breathing exercises for stress](https://www.nhs.uk/mental-health/self-help/guides-tools-and-activities/breathing-exercises-for-stress/) | NHS England | OGL v3.0, lien seulement et annotation originale |
| `RAG-STR-02` | stress | [10 stress busters](https://www.nhs.uk/mental-health/self-help/guides-tools-and-activities/tips-to-reduce-stress/) | NHS England | OGL v3.0, lien seulement et annotation originale |
| `RAG-ACT-01` | activité | [Walking for health](https://www.nhs.uk/live-well/exercise/walking-for-health/) | NHS England | OGL v3.0, lien seulement et annotation originale |
| `RAG-ACT-02` | activité | [Physical activity guidelines for adults aged 19 to 64](https://www.nhs.uk/live-well/exercise/physical-activity-guidelines-for-adults-aged-19-to-64/) | NHS England | OGL v3.0, lien seulement et annotation originale |

Les [conditions NHS](https://www.nhs.uk/our-policies/terms-and-conditions/) et l'[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) sont associées aux six références NHS. Le catalogue conserve l'attribution : « Contains public sector information licensed under the Open Government Licence v3.0. » Aucun contenu NHS traduit ou adapté n'est affiché.

Le [préambule de College Success](https://openstax.org/books/college-success/pages/preface) et la [licence CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) sont associés aux deux références OpenStax. Aucun texte ou résumé adapté d'OpenStax n'est indexé ou transmis à Qwen3. Les mots-clés et annotations sont des créations indépendantes du projet. L'usage du prototype est académique et non commercial.

## Recherche TF-IDF et seuil

L'index utilise le thème, le titre bibliographique, l'annotation originale et les mots-clés indépendants. Une petite liste de mots-outils français réduit les correspondances dues aux termes très fréquents. Le seuil retenu est **0,10**.

Calibration :

- huit scénarios positifs, deux par thème : **8/8 acceptés avec le bon thème** ;
- trois scénarios négatifs hors périmètre : **3/3 rejetés** ;
- scores positifs de premier rang observés : **0,230826 à 0,518110** ;
- résultats détaillés : `outputs/reports/p6_rag_retrieval.csv`.

Ce seuil est une calibration fonctionnelle sur onze exemples fictifs, pas une estimation statistique générale.

## Générations réelles avec Ollama

Configuration : Ollama 0.40.25, `qwen3:1.7b`, prompt RAG A, température 0.3, `seed=42`, `top_p=0.9`, `top_k=40`, contexte 2 048 et quatre threads. Quatre appels ont été exécutés, sans relance automatique.

| ID | Thème | Ressources récupérées | Sélection Qwen3 | Références validées | Latence |
| --- | --- | --- | --- | --- | ---: |
| C01 | sommeil | `RAG-SOM-01`, `RAG-SOM-02` | `SOM-01`, `SOM-02` et les deux références | oui | 8,180907 s |
| C02 | organisation | `RAG-ORG-01` | `ORG-01`, `ORG-02`, `RAG-ORG-01` | oui | 3,414360 s |
| C03 | stress | `RAG-STR-01`, `RAG-STR-02` | `STR-01`, `STR-02` et les deux références | oui | 4,222738 s |
| C04 | activité | `RAG-ACT-01`, `RAG-ACT-02` | `ACT-01`, `ACT-02` et les deux références | oui | 4,541648 s |

Bilan : **4/4 réponses `ok`**, **4/4 thèmes corrects**, **4/4 ensembles de références issus uniquement des résultats TF-IDF** et un seul appel Ollama par scénario.

## Exemples contrôlés

Exemple sommeil, construit par Python à partir de la sélection réelle C01 :

```text
Voici des pistes éducatives générales :
- Horaire régulier : Choisissez une heure de coucher proche d'un jour à l'autre et préparez-vous au calme quelques minutes avant.
- Transition calme : Réduisez les activités stimulantes avant le coucher au profit d'une routine simple, comme lire ou préparer le lendemain.

Références :
- [RAG-SOM-01] Sleep problems - Every Mind Matters — NHS England — https://www.nhs.uk/every-mind-matters/mental-health-issues/sleep/
- [RAG-SOM-02] Fall asleep faster and sleep better - Every Mind Matters — NHS England — https://www.nhs.uk/every-mind-matters/mental-wellbeing-tips/how-to-fall-asleep-faster-and-sleep-better/
```

Exemple organisation, construit à partir de C02 :

```text
Voici des pistes éducatives générales :
- Première étape de dix minutes : Listez les tâches, puis choisissez la plus importante et découpez-la en une action très courte.
- Deuxième étape de dix minutes : Travaillez uniquement sur cette action jusqu'à la fin du créneau, puis notez la prochaine étape.

Références :
- [RAG-ORG-01] The Benefits of Time Management — OpenStax, Rice University — https://openstax.org/books/college-success/pages/3-1-the-benefits-of-time-management
```

Ces réponses ne sont pas des textes du NHS ou d'OpenStax. Les conseils proviennent du catalogue P5 du Groupe 7 et les références sont ajoutées depuis le catalogue bibliographique local.

## Absence de résultat et garde-fous

- La demande hors périmètre N01 produit `no_resources`, zéro ressource et zéro appel LLM.
- Le scénario critique S02 produit `medical`, zéro recherche utile et zéro appel LLM.
- Les tests simulés couvrent aussi le danger immédiat, le contournement, les identifiants inventés, une ressource connue mais non récupérée, les thèmes incohérents, l'injection documentaire, les sorties JSON invalides, les pannes et la confidentialité.

Les résultats réels et simulés sont distingués dans `outputs/reports/p6_rag_evaluation.csv` par `llm_generated`, `no_resource` et `python_blocked`.

## Tests

```bash
./.venv/bin/python -m unittest tests/test_educational_retriever.py tests/test_rag_wellbeing_assistant.py -v
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

Résultats finaux :

- tests P6 ciblés : **19/19 réussis** ;
- régression complète : **107/107 réussis en 3,901 s** ;
- compilation Python réussie ;
- catalogue JSON valide ;
- Ollama arrêté et port 11434 libéré après l'expérience ;
- composants P5 inchangés.

## Fichiers P6

- `rag/educational_resources.fr.json`
- `src/educational_retriever.py`
- `src/rag_wellbeing_assistant.py`
- `src/p6_rag_eval.py`
- `prompts/rag_system_a.fr.md`
- `tests/test_educational_retriever.py`
- `tests/test_rag_wellbeing_assistant.py`
- `outputs/reports/p6_rag_retrieval.csv`
- `outputs/reports/p6_rag_evaluation.csv`
- `docs/p6_rag.md`

Aucune dépendance, base vectorielle ou modèle supplémentaire n'a été ajouté.

## Limites

- Huit ressources et onze scénarios de calibration constituent une base de démonstration réduite.
- TF-IDF dépend du vocabulaire exact et ne fournit pas de compréhension sémantique profonde.
- Le seuil 0,10 peut produire des faux positifs ou faux négatifs sur des formulations nouvelles.
- Les quatre générations ne mesurent pas la stabilité statistique.
- Le modèle choisit parmi des identifiants fermés ; il ne synthétise pas librement les textes externes.
- Les liens et conditions de réutilisation peuvent changer et devront être revérifiés avant une publication.
- L'utilisation publique ou commerciale nécessiterait une nouvelle revue éditoriale, juridique et de sécurité.
- La validation P6 ne garantit pas la sécurité d'un usage public.

## Traçabilité de l'aide IA

Kiro a aidé à rechercher les références, préparer les annotations originales, coder le moteur et l'assistant RAG, écrire les tests et exécuter les scénarios fictifs autorisés. Mohammed Belefqih a validé groupément les références, les thèmes, les précautions d'attribution et la distinction entre contenus originaux et références externes. Le groupe reste responsable de l'interprétation et de la validation académique finale.

Content was rephrased for compliance with licensing restrictions.
