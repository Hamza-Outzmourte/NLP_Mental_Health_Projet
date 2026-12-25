# Éthique et gouvernance des données

## 1. Objet et portée

Cette politique encadre le projet universitaire **Wellbeing Text Analytics** du Groupe 7. Elle couvre :

- le corpus expérimental `mental_health.csv` ;
- les corpus intermédiaires ;
- les vectoriseurs et modèles entraînés ;
- la future application web ;
- l'assistant et l'agent LLM ;
- la future base documentaire RAG ;
- les événements de Web Analytics ;
- les rapports, notebooks, démonstrations et journaux techniques.

La finalité est exclusivement pédagogique et expérimentale. Le projet étudie des méthodes de NLP, Text Mining, LLM et Web Analytics. Il n'est pas un dispositif médical.

## 2. Statut des règles

Les règles sont classées comme suit :

- **Appliqué** : contrôle déjà présent dans le dépôt ou l'environnement local ;
- **Décision en vigueur** : règle adoptée par le groupe, à respecter dès maintenant ;
- **À implémenter** : exigence des phases futures ;
- **Décision humaine requise** : action dépendant de Mohammed, Hamza ou de l'enseignante.

| Mesure | Statut actuel |
|---|---|
| Pipeline exécuté localement | Appliqué |
| Dataset brut et prédictions individuelles exclus des futurs commits | Appliqué |
| Artefacts ML conservés dans `outputs/models/` ignoré par Git | Appliqué |
| Corpus prétraité ignoré par Git | Appliqué |
| Rapports suivis limités aux informations agrégées | Appliqué |
| Notebook sans anciennes sorties, chemins personnels ni exemples réels | Appliqué |
| Split avant apprentissage des vectoriseurs | Appliqué |
| Aucun appel à un service externe dans le pipeline NLP | Appliqué |
| Corpus et modèles réservés au traitement local | Décision en vigueur |
| RAG séparé du corpus expérimental | Décision en vigueur |
| Aucun texte utilisateur dans les événements Analytics | Décision en vigueur, à implémenter |
| Validation des entrées et absence de journalisation brute | À implémenter |
| Dépôt distant privé | Confirmé manuellement par l'utilisateur ; aucune modification distante effectuée par l'assistant |
| Réécriture de l'historique Git | Interdite par décision du groupe |

## 3. Principes directeurs

1. **Finalité limitée** : toute donnée est traitée uniquement pour les objectifs universitaires annoncés.
2. **Minimisation** : seules les données nécessaires à une tâche sont collectées, conservées ou affichées.
3. **Traitement local** : le corpus sensible, ses dérivés et les requêtes utilisateur ne sont pas envoyés à un service externe.
4. **Séparation des données** : corpus expérimental, ressources éducatives et Analytics utilisent des espaces et finalités distincts.
5. **Aucune décision individuelle** : une sortie du système ne déclenche aucune décision concernant une personne.
6. **Transparence** : les limites, sources, conventions de labels et incertitudes sont documentées.
7. **Sécurité par défaut** : les artefacts et journaux sensibles ne sont pas publics par défaut.
8. **Réversibilité** : les expérimentations utilisent des copies locales et les opérations destructives nécessitent une validation humaine.

## 4. Usages autorisés

Sont autorisés :

- analyse statistique agrégée du corpus ;
- prétraitement NLP local ;
- entraînement et évaluation locale de modèles ;
- comparaison expérimentale de représentations et d'algorithmes ;
- analyse agrégée des erreurs et des clusters ;
- développement d'une application éducative ;
- RAG sur des ressources éducatives séparées et validées ;
- démonstration avec des textes fictifs ;
- collecte d'événements Analytics minimisés et anonymes ;
- rédaction scientifique sans reproduction de témoignages personnels.

## 5. Usages interdits

Sont interdits :

- diagnostic, dépistage ou pronostic médical ;
- conseil médical ou thérapeutique automatisé ;
- détermination de l'état de santé d'une personne ;
- profilage psychologique individuel ;
- surveillance, ciblage ou notation d'utilisateurs ;
- décision automatique sur l'accès à un service, un emploi, une assurance ou une formation ;
- réidentification des auteurs des textes ;
- recherche des publications originales à partir d'un témoignage ;
- transmission du corpus à un LLM ou à une API externe ;
- indexation du corpus ou des requêtes utilisateur dans le RAG ;
- publication de textes bruts, de prédictions individuelles ou de journaux sensibles ;
- utilisation des données pour contacter une personne ou intervenir dans une situation réelle.

## 6. Traitement local et contrôle des accès

### 6.1 Règles en vigueur

- Le corpus, ses dérivés et les modèles restent sur les machines autorisées des membres du groupe.
- Les fichiers ne doivent pas être copiés vers un stockage cloud personnel, un pastebin, une messagerie ou une API externe.
- Le corpus n'est ouvert que pour une tâche documentée du projet.
- Les répertoires temporaires contenant le corpus utilisent des permissions privées et sont supprimés après vérification.
- Les comptes et machines doivent être protégés par une authentification individuelle.
- Les secrets, jetons et mots de passe ne sont jamais enregistrés dans le dépôt.

### 6.2 Exigences à mettre en œuvre

- limiter les permissions des fichiers locaux contenant le corpus ou les modèles ;
- documenter les membres autorisés et retirer les accès devenus inutiles ;
- vérifier les sauvegardes automatiques et synchronisations de dossiers ;
- ne pas exposer l'application de démonstration directement sur Internet sans revue de sécurité et de confidentialité.

## 7. Conservation et suppression

| Élément | Conservation proposée | Règle |
|---|---|---|
| Corpus brut | Durée du projet et des vérifications académiques | Local, accès restreint, pas de duplication inutile |
| Corpus prétraité | Temporaire ou régénérable | Ignoré par Git, supprimer lorsqu'il n'est plus nécessaire |
| Modèles de référence | Durée du projet | Local, versions documentées |
| Modèles KNN | Seulement si requis pour reproduire l'expérience | Protection renforcée car ils stockent des vecteurs individuels et labels |
| Métriques agrégées | Conservation durable possible | Partage autorisé après contrôle |
| Prédictions individuelles | Temporaire | Ne pas publier ; supprimer après analyse agrégée |
| Base RAG éducative | Durée du projet, selon les droits des sources | Séparée du corpus expérimental |
| Événements Analytics | Durée minimale définie avant déploiement | Agrégés ou supprimés selon la politique retenue |
| Journaux techniques | Rotation courte | Sans texte, prompt, réponse personnelle ni donnée identifiante |

Toute suppression cible uniquement les fichiers autorisés. La suppression d'un fichier dans un nouveau commit ne le retire pas des anciens commits Git. Aucune réécriture d'historique ne sera effectuée sans décision conjointe avec Hamza.

## 8. Partage du code, des données et des artefacts

### 8.1 Partage pouvant être autorisé après contrôle

- code source sans secret ;
- schémas et documentation ;
- métriques et figures agrégées ;
- phrases fictives ;
- ressources éducatives dont la provenance et les droits sont documentés.

### 8.2 Partage soumis à une décision explicite

- corpus brut ou prétraité ;
- modèles entraînés ;
- modèles KNN ;
- prédictions individuelles ;
- bases SQLite contenant des événements ;
- rapports ou notebooks historiques contenant des extraits.

La licence CC BY 4.0 déclarée sur Kaggle doit être respectée pour le dataset. Elle ne détermine pas la licence du code et ne garantit pas que tous les droits relatifs aux textes d'origine sont couverts.

## 9. Sécurité des artefacts `joblib`

Les fichiers `joblib` reposent sur la sérialisation Python et peuvent exécuter du code lors de leur chargement. Par conséquent :

1. charger uniquement des artefacts générés localement par le pipeline contrôlé ;
2. ne jamais charger un modèle transmis par un utilisateur ou téléchargé depuis une source non vérifiée ;
3. conserver le chemin des modèles dans une configuration interne non contrôlée par l'utilisateur ;
4. vérifier les versions de Python et des bibliothèques avant chargement ;
5. vérifier si nécessaire l'empreinte des artefacts de production ;
6. exécuter le chargement avec les privilèges minimaux ;
7. ne jamais désérialiser un fichier envoyé via l'interface web.

Les modèles KNN existants stockent les représentations et labels des exemples d'entraînement. Ils sont traités comme des dérivés sensibles du corpus.

## 10. Assistant et agent LLM

### 10.1 Confidentialité

L'assistant et l'agent doivent fonctionner avec un modèle servi localement par Ollama. Ils ne doivent pas :

- envoyer une requête à une API LLM externe ;
- enregistrer le texte utilisateur brut ;
- indexer les conversations dans le RAG ;
- inclure le texte complet dans les journaux, traces ou exceptions ;
- utiliser les témoignages du corpus comme contexte génératif ;
- mémoriser une conversation entre deux sessions sans consentement et justification explicites.

### 10.2 Journal de l'agent

Le journal peut contenir :

- identifiant aléatoire et temporaire de l'exécution ;
- étapes planifiées ;
- noms des outils appelés ;
- identifiants internes de ressources éducatives ;
- statut succès/échec ;
- durée ;
- code d'erreur contrôlé.

Il ne doit pas contenir :

- prompt brut ;
- réponse brute contenant des données personnelles ;
- texte classifié ;
- embedding ou hash stable du texte ;
- nom, adresse, IP ou identifiant externe.

### 10.3 Périmètre fonctionnel

L'assistant produit des informations éducatives générales. L'agent sélectionne des ressources éducatives et produit une fiche informative. Ils ne posent pas de diagnostic et ne recommandent pas de traitement médical personnalisé.

## 11. Séparation du corpus et du RAG

Deux ensembles physiquement et logiquement distincts seront utilisés :

### Corpus expérimental

- `mental_health.csv` et ses dérivés ;
- finalité : expériences NLP et Text Mining ;
- contenu potentiellement sensible ;
- jamais indexé par le RAG.

### Base documentaire RAG

- ressources éducatives sélectionnées par le groupe ;
- provenance, auteur, date, URL et droits documentés ;
- thèmes : sommeil, organisation, gestion du stress et activité quotidienne ;
- contenu informatif non personnalisé ;
- index dédié, sans texte du corpus ni requête utilisateur.

Aucun identifiant, vecteur ou extrait ne doit permettre de relier ces deux ensembles.

## 12. Web Analytics

### 12.1 Événements autorisés

Sous réserve de minimisation :

- consultation d'une ressource par identifiant interne ;
- thème éducatif sélectionné ;
- ouverture d'une fonctionnalité ;
- lancement de l'agent ;
- nom de l'outil appelé ;
- résultat technique succès/échec ;
- durée d'exécution arrondie ou regroupée ;
- évaluation utilisateur discrète ;
- classe prédite uniquement pour des statistiques agrégées ;
- identifiant de session aléatoire, temporaire et non rattachable à une personne.

Les statistiques de classe prédite ne doivent pas pouvoir être associées à une personne ou à une session identifiable. Les rapports doivent appliquer des seuils d'agrégation suffisants avant affichage.

### 12.2 Données interdites

- texte utilisateur ou extrait ;
- prompt ou réponse complète ;
- nom, adresse électronique ou identifiant de compte ;
- adresse IP conservée ;
- user-agent complet s'il permet une identification ;
- URL contenant une requête ;
- embedding, vecteur ou hash du texte ;
- label lié à une session persistante ;
- données du corpus expérimental.

### 12.3 Implémentation P9

Le dictionnaire d'événements est documenté dans [`docs/p9_web_analytics.md`](p9_web_analytics.md). SQLite stocke uniquement les champs autorisés dans `outputs/analytics/wta_analytics.sqlite3` avec des requêtes paramétrées, des listes blanches et une clé d'idempotence. La base, son WAL et son SHM sont exclus de Git.

Mesures appliquées :

- rétention maximale de 30 jours, appliquée lors de l'initialisation et des accès à la base ;
- identifiant aléatoire porté uniquement par `session_start` pour compter les sessions ;
- aucun identifiant de session sur les thèmes, ressources, outils ou évaluations ;
- identifiant d'interaction limité au rattachement technique d'une exécution, de ses outils et de sa note ;
- séparation obligatoire entre événements observés et synthétiques ;
- séparation du mode Ollama réel et de la simulation de développement ;
- durées de fonctionnalités arrondies à 100 ms ;
- classes de durée uniquement pour les appels d'outils ;
- classe prédite individuelle volontairement exclue de P9 ;
- panne Analytics non bloquante pour les fonctions NLP et LLM.

Un UUID temporaire limite le rapprochement, mais ne constitue pas une garantie d'anonymisation complète. Le tableau de bord distingue explicitement les statistiques d'usage de l'application des statistiques descriptives du corpus.

### 12.4 Évaluation comparative P10

P10 traite les 100 textes sélectionnés uniquement en mémoire et localement. Le manifeste et les résultats individuels minimisés restent sous `outputs/private/p10/`, ignoré par Git. Ils ne contiennent aucun texte, mais associent des identifiants, labels et prédictions nécessaires au contrôle de reproductibilité.

Les fichiers suivis contiennent uniquement des agrégats, des empreintes d'artefacts, des paramètres techniques et des figures sans exemple individuel. Le prompt, les corps de requête et les réponses brutes ne sont pas journalisés. Web Analytics ne reçoit aucun texte, label individuel ou résultat P10. L'application charge uniquement les rapports agrégés et ne peut pas déclencher les 100 générations.

## 13. Minimisation des entrées et couche d'inférence

La couche d'inférence locale doit continuer à :

- traiter le texte en mémoire ;
- refuser une chaîne vide ou constituée d'espaces ;
- refuser un texte sans caractéristique connue du vectoriseur ;
- traiter explicitement les textes trop courts ou insuffisants ;
- ne pas enregistrer l'entrée ;
- ne pas présenter les scores comme des probabilités médicales ;
- charger uniquement les modèles locaux validés ;
- retourner un message de limitation quand le modèle ne peut pas produire une sortie exploitable.

Ces contrôles sont présents dans les services P8. P9 ne conserve que leur code de résultat contrôlé et leur durée arrondie ; les entrées et sorties restent exclues de la base Analytics.

## 14. Journaux, exceptions et observabilité

- Utiliser des messages d'erreur contrôlés sans valeur utilisateur.
- Ne pas concaténer une entrée brute à une exception.
- Désactiver les traces détaillées dans l'interface de démonstration.
- Filtrer les logs des bibliothèques tierces.
- Effectuer une rotation et une suppression régulières des journaux.
- Journaliser les catégories d'erreur, pas les contenus ayant causé l'erreur.
- Réserver les diagnostics détaillés à un environnement local contrôlé et utiliser uniquement des données fictives.

## 15. Démonstration et évaluation

- Utiliser des phrases fictives écrites à l'avance.
- Ne pas demander au public de saisir une expérience personnelle.
- Ne pas afficher d'extrait du corpus.
- Présenter les prédictions comme des sorties expérimentales de classification textuelle.
- Préparer des scénarios fictifs pour tester les refus, les outils et le RAG.
- Nettoyer la base Analytics avant une démonstration publique ou utiliser des événements simulés.
- Ne pas enregistrer l'écran lorsqu'une donnée sensible réelle est visible.

## 16. Garde-fous médicaux et situations sensibles

Le système doit refuser :

- les demandes de diagnostic ;
- l'interprétation d'un résultat comme maladie ou trouble ;
- les recommandations de médicament ou de traitement ;
- la substitution à un professionnel qualifié ;
- la notation du risque individuel ;
- les décisions automatiques concernant une personne.

Les réponses doivent rester générales, éducatives et non personnalisées. Les éventuelles informations d'orientation en situation sensible doivent être fixes, prudentes, validées humainement et séparées de la prédiction du classifieur. Le système ne doit jamais affirmer qu'une classe ou un score révèle l'état réel d'une personne.

## 17. Gestion des incidents

Un incident comprend notamment :

- publication accidentelle d'un texte ou d'un artefact sensible ;
- journal contenant une requête brute ;
- transmission à un service externe ;
- chargement d'un artefact non fiable ;
- accès non autorisé ;
- réponse médicale ou diagnostic produit par l'assistant ;
- possibilité d'associer une statistique Analytics à une personne.

Procédure proposée :

1. arrêter la fonctionnalité concernée sans supprimer de preuve utile au diagnostic ;
2. limiter l'accès au fichier ou au service concerné ;
3. informer les deux membres du groupe ;
4. documenter la date, le type d'incident et les composants affectés sans recopier la donnée sensible ;
5. évaluer avec Hamza et, si nécessaire, l'enseignante les mesures à prendre ;
6. supprimer de manière ciblée les copies locales non nécessaires ;
7. corriger le mécanisme et effectuer un test avec des données fictives ;
8. ne réactiver qu'après validation ;
9. traiter séparément toute décision relative au dépôt distant ou à l'historique Git.

## 18. Responsabilités et révision

Les membres du groupe valident ensemble :

- les sources scientifiques et éducatives ;
- les modifications affectant le travail existant ;
- les règles de partage ;
- les garde-fous ;
- les scénarios de démonstration ;
- les décisions relatives au dépôt distant.

Cette politique doit être révisée avant :

- l'installation et l'intégration d'Ollama ;
- la création du RAG ;
- la mise en place de SQLite et des événements Analytics ;
- la publication ou la démonstration de l'application ;
- tout changement de visibilité du dépôt.

Voir aussi : [Data Card du Mental Health Corpus](data_card.md).
