# Données locales

Ce répertoire ne contient volontairement aucune donnée dans le dépôt Git. Le dépôt reste privé, mais le corpus et ses dérivés ne doivent pas être versionnés ni inclus dans la remise académique.

Pour exécuter le pipeline classique :

1. télécharger **Mental Health Corpus** depuis la [page Kaggle de Reihaneh Namdari](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus) ;
2. vérifier les conditions d’accès et la licence déclarée sur la page source ;
3. placer localement le fichier sous `data/mental_health.csv` ;
4. ne pas ajouter ce fichier, ses dérivés, les prédictions individuelles ou les modèles entraînés à Git.

Le corpus peut contenir des témoignages liés à la santé mentale. Il doit rester local et ne doit pas servir au diagnostic, au profilage individuel, à une décision concernant une personne ou à l’entraînement d’un service externe.

La provenance, les limites et les utilisations interdites sont détaillées dans [`docs/data_card.md`](../docs/data_card.md) et [`docs/ethics_and_data_governance.md`](../docs/ethics_and_data_governance.md).
