# Matrice finale de conformité — Wellbeing Text Analytics

**Référence :** énoncé officiel du module NLP & Web Analytics, 7 pages, et politique d’utilisation de l’IA de la Lecture 2, page 5.

**Date de l’audit :** 25 décembre 2026.

**Portée :** audit documentaire ; aucune expérience, aucun entraînement et aucun test technique n’ont été relancés pendant cet audit.

Statuts : **CONFORME**, **CONFORME AVEC LIMITATION**, **NON CONFORME**, **NON APPLICABLE**.

## 1. Cadrage et exigences propres au Groupe 7

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Application intelligente et article scientifique | Application + article | `app.py`; `article_scientifique.tex` | Application intégrée et article anglais complet | CONFORME | Version typographiquement optimisée à compiler sur Overleaf ; pagination finale non confirmée |
| Intégrer recherche, NLP, Text Mining, LLM et Web Analytics | Chaîne complète | `pipeline_final.ipynb`; article, Experimental Study | P0–P10 couverts et résultats agrégés reliés | CONFORME | Le notebook final restitue les agrégats sans réentraîner |
| Classification thématique Word2Vec propre au Groupe 7 | Classification | Rapports P3; article | Classification binaire autorisée par l’enseignante ; quatre thèmes traités par RAG/agent | NON APPLICABLE | L’autorisation enseignante communiquée remplace l’exigence thématique initiale ; aucun justificatif signé dans le dépôt |
| Interface de classification, assistant et exploration des ressources | Application web | `src/p8_pages.py`; captures P8/P9 | Pages Classification, Assistant, RAG, Agent et Analytics | CONFORME AVEC LIMITATION | Non relancée pendant l’audit |
| Agent produisant des fiches et refusant diagnostic/conseil médical | Agent | `docs/p7_agent.md`; rapports P7 | Deux outils ; 8/8 tâches autorisées et 2/2 blocages documentés | CONFORME AVEC LIMITATION | Dix scénarios fictifs seulement |
| Aucun diagnostic, profilage ou conseil médical automatisé | Gouvernance | `docs/ethics_and_data_governance.md`; article | Garde-fous, données fictives et avertissements non cliniques | CONFORME AVEC LIMITATION | Le corpus expérimental reste potentiellement sensible |

## 2. Recherche scientifique et état de l’art

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Mots-clés selon tâche, données, méthodes et application | Protocole | `research/search_protocol.md`, sections 2–3 | Quatre axes et vocabulaire anglais | CONFORME | — |
| Requêtes booléennes AND/OR/NOT consignées | Protocole + article | Protocole section 4 ; article, State of the Art | Quatre familles de requêtes finales désormais présentes dans l’article | CONFORME | Campagne ciblée, non revue systématique exhaustive |
| 20 articles de revues Q1–Q3 | Grille et bibliographie | `articles_comparative_grid.csv`; `references.bib` | 20 articles : 18 Q1 et 2 Q2, cinq par axe | CONFORME | Quartiles validés selon catégories/années retenues |
| Articles récents 2022–2026 | Sélection | Grille comparative | 2022=2, 2023=5, 2024=8, 2025=5 | CONFORME | Aucun article 2026, non obligatoire |
| Bases reconnues et recherche documentée | Journal | `research/search_log.csv` | Crossref, PubMed, PMC, éditeurs, OpenAlex, SJR/Zenodo consignés | CONFORME AVEC LIMITATION | Ensemble candidat initial réutilisé ; pas de campagne Scopus/WoS reconstituée |
| Volumes trouvés, doublons, exclusions et inclusions | Journal de sélection | `search_log.csv`; `articles_verification.md` | Décisions C4/C5/C6/R1 et vérifications par lot documentées | NON CONFORME | Funnel initial complet absent ; aucun volume historique inventé |
| Gestion des références | BibTeX | `references.bib` | 20 articles, corrigendum D2 et référence technique Kaggle | CONFORME | Aucun export Zotero, outil seulement recommandé |
| Extraction : référence, quartile, objectif, corpus, algorithmes, résultats, innovation, limites | Grille | `articles_comparative_grid.csv` | 20 lignes et 22 champs complets | CONFORME | Anomalies des sources conservées comme limites |
| Synthèse comparative selon les quatre axes | État de l’art | Article ; `state_of_the_art.md`; notebook final | Comparaison transversale, lacunes et positionnement | CONFORME | Ne constitue pas une méta-analyse |
| Tableau comparatif de 20 articles | Article | `tab:literature` | 20 lignes avec auteurs, années et citations numériques | CONFORME | Version condensée ; grille CSV plus détaillée |
| Vérification annuelle SJR/JCR | Vérification | `articles_verification.md`, section SJR | Année, catégorie, quartile, score, source ID et validation humaine communiquée | CONFORME AVEC LIMITATION | Accès direct automatisé SJR bloqué ; panel annuel traçable utilisé |

## 3. Corpus, NLP et Text Mining

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Source, taille, langue, structure, classes et statistiques | Data Card/EDA | `docs/data_card.md`; rapport 01 ; article | 27 977 textes, anglais, deux variables, distribution | CONFORME AVEC LIMITATION | Provenance, consentement et sens officiel des labels incomplets |
| Nettoyage, tokenisation, stop words et lemmatisation/stemming | Pipeline NLP | `src/02_preprocessing.py` | HTML/URL/mentions/chiffres, tokenizer, stop words, WordNet | CONFORME | — |
| BoW, TF-IDF et Word2Vec | Vectorisation | `src/03_vectorization.py`; rapports | Trois représentations apprises sur le train | CONFORME | Word2Vec appris sur un corpus modeste |
| Similarité textuelle | Rapport P3 | Rapport 06 et figures 06 | Cosinus TF-IDF/Word2Vec, couverture, accord et Jaccard | CONFORME | Pas de vérité sémantique externe |
| K-means, CAH, visualisation et interprétation | Rapports P3 | Rapports 07/08 ; figures | K=2–6, linkages, dendrogrammes, projections et métriques | CONFORME AVEC LIMITATION | Silhouettes faibles ; groupes non cliniques |
| Naive Bayes et KNN avec train/test | Classification | Script 04 ; rapports | NB, KNN cosinus, split 80/20 | CONFORME | Régression logistique ajoutée comme extension |
| Accuracy, précision, rappel, F1 et matrices | Évaluation | CSV 04/05 ; matrices | Neuf configurations et matrices de confusion | CONFORME AVEC LIMITATION | Split unique, sans intervalle de confiance |
| Échantillonnage si coût élevé | CAH | Rapport 08 | Échantillon commun de 2 000 documents | CONFORME | Permission de l’énoncé correctement justifiée |

## 4. LLM, RAG et agent

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Ollama, prompts, génération et assistant spécialisé | P5 | Documentation et code P5 | Qwen3 local, prompts A/B, sorties fermées, garde-fous | CONFORME AVEC LIMITATION | Modèle sélectionne surtout des identifiants fermés |
| Comparaison des températures | P5.4 | CSV et documentation | 0.3 vs 0.7 sur quatre scénarios chacune | CONFORME AVEC LIMITATION | Trop peu d’essais pour une conclusion statistique |
| RAG lorsque pertinent | P6 | Catalogue et rapports P6 | 8 ressources, TF-IDF, seuil 0.10, références validées | CONFORME AVEC LIMITATION | Petit catalogue et quatre générations réelles |
| Agent servi par Ollama avec appels d’outils | P7 | Agent natif et client outils | Appels natifs Ollama `/api/chat` | CONFORME | LangChain n’était qu’un exemple de technologie |
| Au moins deux outils | P7 | `agent_tools.py` | Recherche et consultation de ressource | CONFORME | Deux outils exactement |
| Étapes : planification, outil, vérification, réponse | P7 | `NativeEducationalAgent.run` | Parcours recherche/consultation, validation Python, fiche finale | CONFORME AVEC LIMITATION | Agent volontairement borné, sans boucle libre |
| Garde-fous et données fictives/anonymisées | P5–P7 | Gouvernance et tests | Refus médical, danger et contournement avant LLM | CONFORME AVEC LIMITATION | Formulations adversariales inédites possibles |
| Journal des étapes et outils | Trace agent | P7 et timeline P8 | Trace minimisée : outil, IDs, statut, code, durée | CONFORME AVEC LIMITATION | Pas de journal brut persistant, par minimisation |
| Au moins 10 scénarios et comparaison sans agent | P7 | CSV corrigés | 10 scénarios ; agent corrigé et RAG direct 10/10 | CONFORME AVEC LIMITATION | Petit échantillon, latences non répétées |
| Agent intégré et événements Analytics | P8/P9 | Pages et Analytics | `feature_run`, `tool_call`, `feedback` | CONFORME AVEC LIMITATION | Validation observée sur une seule session |

## 5. Application et Web Analytics

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Interface fonctionnelle exploitant modèles et agent | Streamlit | `app.py`; pages/services | Sept pages et onglet P10 | CONFORME AVEC LIMITATION | Dépend d’artefacts locaux et d’Ollama |
| Événements, KPI et dashboard | P9 | Analytics SQLite et dashboard | Événements allowlistés, formules, filtres, rétention | CONFORME | — |
| Consultation et popularité des thèmes | P9 | Dashboard ressources | Ressources, thèmes, outils et feedback | CONFORME AVEC LIMITATION | Minimisation, pas anonymisation formelle |
| Données anonymes ou simulées et séparation du corpus | P9 | Générateur et dashboard | 1 169 événements synthétiques séparés des observés | CONFORME | Données synthétiques non présentées comme usage réel |
| Démonstration fonctionnelle | Scénario et présentation | `docs/p8_demo_scenario.md`; communication utilisateur | Présentation, discours et démonstration déclarés terminés | CONFORME AVEC LIMITATION | Aucun enregistrement ou fichier PowerPoint dans le dépôt audité |

## 6. Article scientifique

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Titre, abstract, keywords | Article | En-tête LaTeX | Contexte, méthode, résultats et limites | CONFORME | — |
| Introduction avant état de l’art | Article | Introduction | Contexte, problème, objectifs et contributions | CONFORME AVEC LIMITATION | Plan de l’article seulement implicite |
| State of the Art et 20 articles | Article | State of the Art ; tableau 1 | Méthode de recherche, quatre axes, lacunes et 20 références identifiables | CONFORME | Revue ciblée, non exhaustive |
| Experimental Study complet | Article | Experimental Study | Corpus, NLP, modèles, clustering, LLM, RAG, agent, app, Analytics, P10 | CONFORME | Classification thématique remplacée par protocole autorisé |
| Results and Discussion | Article | Résultats | Classique, clustering, P10, RAG, agent, Analytics et limites | CONFORME AVEC LIMITATION | Hybride évalué sur des scénarios distincts, pas la tâche binaire P10 |
| Conclusion and Perspectives | Article | Conclusion | Bilan et trois perspectives non implémentées | CONFORME | — |
| Références numériques et citations | BibTeX | `references.bib` | 20 articles, corrigendum D2, dataset Kaggle | CONFORME | Validation visuelle finale à refaire sur Overleaf |
| Article idéalement en anglais | Article | Fichier complet | Anglais académique | CONFORME | — |
| Longueur indicative 6–12 pages | PDF Overleaf | Compilation utilisateur | Version typographiquement optimisée pour réduire les espaces blancs et mieux répartir les flottants | CONFORME AVEC LIMITATION | Pagination finale de 10–12 pages à confirmer sur Overleaf |
| Figures/tableaux numérotés et référencés | Article | Environnements LaTeX | Captions, labels, `cleveref`, quatre figures | CONFORME AVEC LIMITATION | Placement final à contrôler après recompilation |

## 7. Livrables et reproductibilité

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Article scientifique remplaçant le rapport | Article/Overleaf | `.tex`, `.bib`, ZIP | Paquet autonome synchronisé après optimisation typographique | CONFORME AVEC LIMITATION | PDF et pagination finale à valider manuellement sur Overleaf |
| Grille des 20 articles et requêtes | Recherche | Grille et protocole | Grille complète, quatre requêtes | CONFORME | Funnel initial absent, signalé plus haut |
| Notebook exécuté et commenté | Notebook final | `pipeline_final.ipynb/html` | 40 cellules, 19 code exécutées, état de l’art intégré | CONFORME AVEC LIMITATION | Notebook de synthèse sur agrégats, sans réentraînement |
| Code de l’application | Code | `app.py`, `src/` | Application et services | CONFORME | Non relancée pendant cet audit |
| Agent : code, prompts, journal, évaluation | P7 | Code, prompts, rapports | Initial/corrigé, trace minimisée, comparaisons | CONFORME | Pas de journal brut persistant |
| Tableau comparatif des modèles | P3/article | CSV, rapport, tableau 3 | Neuf configurations | CONFORME | Un split |
| Dashboard Web Analytics | P9 | Application et captures | Trois vues, filtres et KPI | CONFORME AVEC LIMITATION | Base locale non versionnée |
| Présentation PowerPoint et démonstration | Présentation | Déclaration utilisateur ; scénario Markdown | Présentation et démonstration déclarées terminées | CONFORME AVEC LIMITATION | Aucun PPTX/PDF de présentation dans le dépôt |
| Dépendances et reproduction | README/requirements | Versions et commandes | Versions épinglées et protocoles documentés | CONFORME AVEC LIMITATION | Corpus et modèles volontairement hors Git |
| Tests et garde-fous | Suite de tests | `tests/`, README | 196/196 succès documentés | CONFORME AVEC LIMITATION | Non relancés pendant l’audit final |

## 8. Politique académique et assistance IA

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Travail original, sans copie directe | Code et déclaration | Article et documentation | Aucune copie directe revendiquée ; sources citées | CONFORME AVEC LIMITATION | Originalité totale non prouvable par audit local |
| Collaboration et aide IA déclarées | Déclaration | Article, section AI Assistance | Organisation du code, tests, bibliographie, premier brouillon et langue déclarés | CONFORME | — |
| Analyse et validation sous responsabilité humaine | Déclaration | Article et recherche | Auteurs responsables de vérification, révision et approbation | CONFORME | Degré exact d’assistance non mesurable rétrospectivement |
| Toute source utilisée doit être citée | Citations | Article et BibTeX | Toutes les clés scientifiques et techniques utilisées sont citées | CONFORME | — |

## 9. Extensions recommandées ou facultatives

| Exigence | Livrable | Fichier / section | Preuve de réalisation | Statut | Limitation |
|---|---|---|---|---|---|
| Privilégier CAH, K-means, NB et KNN | P3 | Rapports et article | Quatre méthodes présentes | CONFORME | LR ajoutée comme extension |
| Environnement proposé (liste indicative) | Environnement | `requirements.txt`, code | Python, Jupyter, NLTK, Gensim, scikit-learn, Ollama, Streamlit, SQLite | CONFORME AVEC LIMITATION | spaCy, LangChain, ChromaDB et Plotly non nécessaires |
| Comparer classique, LLM et hybride si pertinent | P10/P6/P7 | Article | Comparaison appariée classique–LLM ; RAG/agent hybrides évalués séparément | CONFORME AVEC LIMITATION | Pas de troisième système sur la même tâche P10 |
| Planning cinq semaines | Gestion | Historique des phases | Phases P0–P11 documentées | NON APPLICABLE | Planning indicatif, non auditable rétrospectivement |

## Synthèse des écarts

### NON CONFORME

1. Le funnel complet de la campagne bibliographique initiale n’est pas reconstructible : volumes initiaux, doublons et exclusions par étape ne sont pas disponibles. Le dépôt refuse explicitement d’inventer ces nombres.

### CONFORME AVEC LIMITATION — principaux points

- provenance, consentement et annotation du corpus incomplets ;
- un seul split historique ;
- clustering exploratoire à faible silhouette ;
- petits protocoles LLM/RAG/agent ;
- Analytics principalement synthétique ;
- validation observée sur une seule session ;
- présentation déclarée terminée mais absente du dépôt ;
- version typographiquement optimisée de l’article, pagination finale de 10–12 pages à confirmer sur Overleaf ;
- modification indépendante de `src/p8_pages.py` préservée.

Aucun de ces points ne doit être masqué dans la remise finale.
