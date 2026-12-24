# Règles de travail du Groupe 7

## Autorisations

- Travailler une tâche à la fois. Avant chaque implémentation, présenter l’objectif, le plan, les choix techniques, les fichiers concernés, les vérifications, les critères d’acceptation, les risques et les interventions humaines. Attendre l’autorisation explicite de Mohammed Belefqih.
- Après l’implémentation, exécuter les vérifications prévues et rendre compte des modifications, des résultats, des limites et de l’état Git. Attendre la validation finale. Créer un commit local uniquement sur autorisation explicite et communiquer son hash et son message.
- Attendre une nouvelle autorisation avant de commencer la tâche suivante.

## Git et travaux existants

- Travailler sur `feature/llm-web-analytics` et protéger `main`. Aucun push, aucun changement du dépôt distant, aucun merge sans autorisation et aucune réécriture de l’historique.
- Préserver les fichiers et travaux préexistants. Interdire `git reset --hard`, `git clean` et les suppressions non autorisées. Sélectionner précisément les fichiers à indexer. Ne jamais utiliser `git add .`.
- Exclure des commits le corpus brut ou prétraité, les prédictions individuelles, les modèles locaux et toute donnée sensible. Obtenir une validation avant toute modification de la problématique, des labels ou des prédictions.

## Données et usages

- Traiter localement le corpus et ses dérivés. Exclure leur transfert externe et l’affichage de témoignages bruts. Utiliser des résultats agrégés et des exemples fictifs dans les rapports et démonstrations.
- Garder la documentation éducative du RAG séparée du corpus expérimental. Exclure le corpus et les requêtes utilisateur de l’index RAG. Ne conserver aucune requête utilisateur brute.
- Exclure le diagnostic, le profilage individuel et le conseil médical automatisé. Respecter les règles de minimisation et d’anonymisation pour les événements d’usage.

## Politique académique et références

- Appliquer l’[énoncé](assets/Enonce_De_Projet.pdf) et la politique de la [Lecture 2, page 5](assets/cours/Lecture%202%20-%20NLP.pdf). Déclarer les collaborations et l’aide de l’IA, préserver l’originalité du travail et citer les sources utilisées.
- Mohammed Belefqih est responsable de P4 et des quatre axes bibliographiques. Il réalise la sélection et la lecture des articles, l’extraction, le contrôle des quartiles, l’interprétation et la rédaction de la synthèse. Hamza Outzmourte reste membre et coauteur. Les travaux sont soumis à la validation académique finale du groupe. L’IA aide à l’organisation, au codage et à la préparation des outils dans le périmètre approuvé.
- Consulter le [README](README.md), la [Data Card](docs/data_card.md), la [politique de gouvernance](docs/ethics_and_data_governance.md) et le [protocole bibliographique](research/search_protocol.md). Le fichier [agent.md](agent.md) décrit le cadre historique du pipeline.
