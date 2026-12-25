# P10 — Comparaison expérimentale Text Mining classique et Qwen3 1.7B

## Objectif

Comparer la concordance avec les labels historiques du corpus pour deux systèmes appliqués aux mêmes documents :

- TF-IDF + régression logistique, déjà entraîné et réutilisé sans `fit` ;
- Qwen3 1.7B, exécuté localement avec Ollama.

Convention opérationnelle interne : **0 = Positif, 1 = Négatif**. Cette convention n'est pas une définition officielle vérifiée des labels, un diagnostic, un dépistage ou une évaluation de l'état d'une personne.

## Intégrité préalable

- commit de départ : `c4ed368da06ab53f0d6ece68f1e4803bcc760eca` (P9) ;
- jeu de test historique : 5 594 identifiants uniques ;
- train/test disjoints ;
- ordre des identifiants identique entre `split_ids.joblib` et `04_predictions_test.csv` ;
- empreinte du test : `14f507a78b9eeef32546d1cc23574b5edbf4b89e6fdf7c3db85a8ba6ee26f6a6` ;
- labels du corpus local alignés avec `y_vrai` ;
- dimensions du vectoriseur et du classifieur compatibles ;
- prédictions classiques de l'échantillon reproduites : 100/100 ;
- aucun modèle réentraîné.

Une première différence d'empreinte a été détectée pendant l'implémentation. L'ordre des 5 594 identifiants était strictement identique ; la différence venait uniquement de la sérialisation utilisée pour le calcul SHA-256 (lignes séparées contre représentation CSV compacte). La méthode historique CSV a été restaurée avant toute génération.

## Échantillon figé

- méthode : `StratifiedShuffleSplit` ;
- `n_splits=1` ;
- `test_size=100` ;
- `random_state=42` ;
- classe 0, Positif : 51 textes ;
- classe 1, Négatif : 49 textes ;
- empreinte ordonnée : `6086d37585a1171551ab0997c996124571b083195641974b91de5e241e32731d`.

Le tirage reçoit uniquement `id_origine` et `y_vrai`. Il ne connaît aucune prédiction, erreur historique, longueur ou difficulté. Le manifeste complet et les résultats individuels restent dans `outputs/private/p10/`, ignoré par Git.

## Entrées des systèmes

Les deux systèmes utilisent les mêmes documents sous-jacents :

- le pipeline classique applique son prétraitement validé, TF-IDF et la régression logistique ;
- Qwen reçoit le texte anglais original en mémoire avec un prompt zéro-shot distinct.

Aucun texte n'est enregistré dans les rapports, les logs, l'interface ou Web Analytics.

## Qwen3

- modèle : `qwen3:1.7b` ;
- Ollama : local sur `127.0.0.1` ;
- cloud Ollama : désactivé ;
- température : 0.3 ;
- seed : 42 ;
- `top_p=0.9`, `top_k=40` ;
- `num_ctx=2048`, `num_predict=128` ;
- timeout : 45 secondes ;
- `think=false` ;
- une tentative par document ;
- aucun retry et aucun fallback ;
- budget : 100 ;
- appels réellement effectués : 100.

Le prompt définit explicitement les labels comme une convention opérationnelle du projet, non comme une définition officielle ou clinique. Le format demandé est un objet JSON fermé contenant uniquement l'entier `label` dans `{0,1}`.

## Contexte et troncature

- longueur maximale observée : 3 429 caractères ;
- seuil conservateur : 6 000 caractères ;
- textes tronqués : 0 ;
- rejets de contexte : 0.

## Résultats historiques séparés

Sur le jeu de test complet de 5 594 textes :

| Système | N | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| TF-IDF + régression logistique | 5 594 | 0,9146 | 0,9150 | 0,9144 | 0,9145 |

Ces résultats historiques ne partagent pas le même dénominateur que P10.

## Résultats sur l'échantillon commun

| Système | N | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| TF-IDF + régression logistique | 100 | 0,9100 | 0,9100 | 0,9102 | 0,9100 |
| Qwen3 1.7B | 100 | 0,7400 | 0,7499 | 0,7379 | 0,7362 |

Écart observé sur cet échantillon :

- accuracy : 17,0 points en faveur du modèle classique ;
- F1 macro : environ 17,38 points en faveur du modèle classique.

## Résultats par classe

| Système | Classe | Support | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|
| Classique | Positif (0) | 51 | 0,9200 | 0,9020 | 0,9109 |
| Classique | Négatif (1) | 49 | 0,9000 | 0,9184 | 0,9091 |
| Qwen3 | Positif (0) | 51 | 0,7049 | 0,8431 | 0,7679 |
| Qwen3 | Négatif (1) | 49 | 0,7949 | 0,6327 | 0,7045 |

Qwen présente dans cette exécution un rappel plus faible pour la classe Négatif. Cette observation porte sur 49 textes et ne doit pas être généralisée hors de l'échantillon.

## Matrices de confusion

### TF-IDF + régression logistique

| Classe réelle | Prédit 0 | Prédit 1 | Invalide/erreur |
|---|---:|---:|---:|
| Positif (0) | 46 | 5 | 0 |
| Négatif (1) | 4 | 45 | 0 |

### Qwen3 1.7B

| Classe réelle | Prédit 0 | Prédit 1 | Invalide/erreur |
|---|---:|---:|---:|
| Positif (0) | 43 | 8 | 0 |
| Négatif (1) | 18 | 31 | 0 |

## Validité des sorties Qwen

- valides : 100/100 ;
- JSON invalides : 0/100 ;
- erreurs techniques : 0/100 ;
- rejets de contexte : 0/100.

Le protocole conserve néanmoins ces catégories dans les rapports et les inclut dans le dénominateur principal si elles apparaissent lors d'une autre exécution.

## Comparaison appariée

| Résultat apparié | Nombre |
|---|---:|
| Corrects pour les deux | 71 |
| Correct uniquement pour le classique | 20 |
| Correct uniquement pour Qwen | 3 |
| Incorrects pour les deux | 6 |

Test exact de McNemar : **p = 0,00048828125**.

Les désaccords favorisent nettement le système classique sur cet échantillon. Ce test ne démontre pas une supériorité universelle : il dépend du corpus, du prompt, du petit modèle local et du tirage de 100 textes.

## Temps d'inférence

### TF-IDF + régression logistique

- chargement des artefacts lors de la reconstruction finale : environ 0,117 s ;
- total des 100 inférences mesurées : 2,542 s ;
- moyenne incluant la première initialisation linguistique : 25,419 ms ;
- première inférence : 2,456 s ;
- médiane après initialisation : environ 0,743 ms ;
- médiane globale : environ 0,746 ms ;
- p95 : environ 1,804 ms.

### Qwen3 1.7B

- total : 123,171 s ;
- moyenne : 1,232 s ;
- médiane : 0,878 s ;
- p95 : 3,075 s ;
- première requête : 4,154 s ;
- médiane après la première requête : 0,862 s.

Les architectures et leurs coûts de chargement diffèrent. Ces temps décrivent cette machine et cette exécution locale, pas un benchmark général.

## Lecture scientifique provisoire

Sur l'échantillon figé, TF-IDF + régression logistique reproduit presque exactement sa performance historique et dépasse Qwen3 1.7B sur les métriques demandées. Qwen respecte parfaitement le contrat JSON, mais concorde moins souvent avec les labels, surtout pour le rappel de la classe Négatif.

Plusieurs mécanismes peuvent contribuer à cet écart :

- le classifieur classique a été entraîné directement sur la convention du corpus ;
- Qwen utilise une définition opérationnelle zéro-shot et n'a pas été adapté aux annotations ;
- la définition officielle des labels reste incomplète ;
- le corpus peut contenir des régularités lexicales favorables à TF-IDF ;
- Qwen3 1.7B est un petit modèle local généraliste.

Le résultat mesure la concordance avec les labels du corpus. Il ne mesure aucune validité clinique et ne permet pas d'évaluer une personne.

## Limites

- provenance, collecte, annotation et consentement incomplètement documentés ;
- déduplication et suppression des contradictions avant le split ;
- possibilité de quasi-doublons sémantiques ;
- un seul échantillon de 100 textes ;
- une seule tentative Qwen par texte ;
- un seul prompt zéro-shot ;
- variabilité possible d'Ollama et du matériel ;
- absence de validation externe ;
- résultats non cliniques.

## Commandes

Préparer et contrôler le manifeste sans Ollama :

```bash
./.venv/bin/python src/p10_classical_llm_comparison.py prepare
```

Exécuter uniquement les identifiants jamais tentés :

```bash
./.venv/bin/python src/p10_classical_llm_comparison.py run
```

Reconstruire les agrégats sans appel Ollama :

```bash
./.venv/bin/python src/p10_classical_llm_comparison.py summarize
```

Tests :

```bash
./.venv/bin/python -m unittest tests.test_p10_comparison tests.test_p10_app -v
./.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

## Capture Full HD

La section Streamlit a été capturée à 1920 × 994 pixels dans une fenêtre 1920 × 1080 :

- `outputs/figures/p10_app_comparison.png`.

La capture montre le protocole, les cartes Accuracy/F1, la couverture Qwen et le début du graphique agrégé, sans texte du corpus ni prédiction individuelle.
