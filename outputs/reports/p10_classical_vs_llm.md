# P10 — Comparaison TF-IDF + régression logistique et Qwen3 1.7B

> Étude expérimentale de concordance avec les labels du corpus. Convention interne : 0 = Positif, 1 = Négatif. Cette convention n'est ni une définition clinique vérifiée ni un diagnostic.

## Protocole

- Jeu de test historique : 5 594 textes.
- Échantillon commun : 100 textes, stratifié 51/49, `random_state=42`.
- Empreinte ordonnée : `6086d37585a1171551ab0997c996124571b083195641974b91de5e241e32731d`.
- Classifieur classique réutilisé sans entraînement.
- Qwen3 1.7B local, température 0.3, une tentative par document, aucun retry.
- Textes tronqués : 0.

## Résultats sur l'échantillon commun

| Système | N | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| TF-IDF + régression logistique | 100 | 0.9100 | 0.9100 | 0.9102 | 0.9100 |
| Qwen3 1.7B | 100 | 0.7400 | 0.7499 | 0.7379 | 0.7362 |

## Couverture Qwen

- Sorties valides : 100/100.
- Sorties JSON invalides : 0/100.
- Erreurs techniques : 0/100.
- Rejets de contexte sans troncature : 0/100.

Les sorties invalides et erreurs restent dans le dénominateur principal de 100.

## Comparaison appariée

- Corrects pour les deux : 71.
- Correct uniquement pour le classique : 20.
- Correct uniquement pour Qwen : 3.
- Incorrects pour les deux : 6.
- Test exact de McNemar : p = 0.000488.

## Latences

- Classique, médiane par document : 0.000746 s.
- Première inférence classique (initialisation linguistique) : 2.455703 s.
- Médiane classique après la première inférence : 0.000743 s.
- Qwen, médiane par tentative mesurée : 0.878 s.
- Première requête Qwen : 4.153631055000005 s.
- Médiane Qwen après la première requête : 0.861751747004746 s.

Les architectures et coûts de chargement diffèrent ; ces latences décrivent uniquement cette exécution locale.

## Résultats historiques séparés

Le meilleur modèle historique atteint 0,9146 d'accuracy et 0,9145 de F1 macro sur les 5 594 textes. Ces valeurs ne partagent pas le même dénominateur que la comparaison commune sur 100 textes.

## Limites

- provenance, annotation et définition officielle des labels incomplètement documentées ;
- définition du prompt opérationnelle au projet ;
- un seul échantillon de 100 textes ;
- une seule tentative Qwen par texte ;
- résultats non cliniques et non généralisables à une personne ;
- comparaison de latence dépendante du matériel et de l'état chaud/froid du modèle.
