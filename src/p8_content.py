"""Contenus pédagogiques agrégés et validés pour l'interface P8."""

from __future__ import annotations


LABELS = {
    0: {"name": "Positif", "display": "Positif — Classe 0", "color": "#16835f"},
    1: {"name": "Négatif", "display": "Négatif — Classe 1", "color": "#b64a55"},
}

LABEL_NOTICE = (
    "Convention retenue et validée pour la classification textuelle expérimentale du projet : "
    "0 = Positif, 1 = Négatif. Cette convention ne décrit pas l'état de santé d'une personne."
)

CORPUS_STATS = {
    "name": "Mental Health Corpus",
    "source": "Kaggle — Reihaneh Namdari, 2023",
    "source_url": "https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus",
    "license": "CC BY 4.0 déclarée par Kaggle",
    "language": "Anglais",
    "rows_raw": 27_977,
    "columns": 2,
    "label_0": 14_139,
    "label_1": 13_838,
    "rows_clean": 27_966,
    "train": 22_372,
    "test": 5_594,
    "random_state": 42,
}

PREPROCESSING_STEPS = (
    ("Nettoyage", "HTML, URL, mentions, chiffres et caractères non alphabétiques."),
    ("Tokenisation", "RegexpTokenizer anglais pour conserver des jetons alphabétiques."),
    ("Stop words", "Liste NLTK adaptée, avec conservation explicite des négations."),
    ("Lemmatisation", "WordNet, noms puis verbes, avec contrôles sur les lemmes courts."),
    ("Qualité", "Doublons et textes vides supprimés avant le split."),
    ("Évaluation", "Split stratifié train/test, random_state=42."),
)

REPRESENTATIONS = (
    {
        "name": "Bag of Words",
        "short": "BoW",
        "description": "Compte les occurrences des termes. Simple et interprétable, mais peu sensible au contexte.",
    },
    {
        "name": "TF-IDF",
        "short": "TF-IDF",
        "description": "Pondère les termes discriminants. C'est la représentation du meilleur classifieur supervisé.",
    },
    {
        "name": "Word2Vec",
        "short": "W2V",
        "description": "Projette les mots dans un espace dense appris sur le train et représente un texte par moyenne.",
    },
)

WORD2VEC_STATS = {
    "architecture": "Skip-gram",
    "dimensions": 100,
    "window": 5,
    "epochs": 10,
    "vocabulary": 21_650,
    "test_coverage": 96.89,
}

BEST_MODEL = {
    "representation": "TF-IDF",
    "model": "Régression logistique",
    "accuracy": 0.9146,
    "f1_macro": 0.9145,
    "precision_class_1": 0.9263,
    "recall_class_1": 0.8988,
}

CLUSTERING_RESULTS = {
    "kmeans_tfidf": "TF-IDF + SVD : k=3, silhouette test 0,0314.",
    "kmeans_w2v": "Word2Vec : k=3, silhouette test 0,1999.",
    "cah_tfidf": "CAH TF-IDF + SVD : Ward, k=2, silhouette 0,0203.",
    "cah_w2v": "CAH Word2Vec : Ward, k=2, silhouette 0,2037.",
    "notice": "Les clusters sont des structures géométriques exploratoires, pas des profils psychologiques.",
}

SIMILARITY_RESULTS = {
    "tfidf_top1": 0.2307,
    "word2vec_top1": 0.9492,
    "tfidf_same_label": 78.8,
    "word2vec_same_label": 80.4,
    "top1_agreement": 6.8,
    "jaccard_5": 0.0831,
}

THEME_OBJECTIVES = {
    "sommeil": "Structurer une routine éducative simple autour du repos.",
    "organisation": "Transformer une tâche en étapes courtes et réalisables.",
    "stress": "Présenter des pistes générales pour réduire la charge immédiate.",
    "activite": "Introduire un mouvement léger dans la routine quotidienne.",
}

CLASSIFICATION_DEMO_TEXTS = {
    "positive": "I enjoy a calm evening walk and I feel ready to organize tomorrow.",
    "negative": "I feel anxious and overwhelmed, I cannot sleep, and I cannot focus on my daily tasks.",
}

ASSISTANT_SUGGESTIONS = (
    ("Organiser 20 minutes", "Je dispose de vingt minutes pour organiser mes révisions."),
    ("Routine du coucher", "Donne-moi deux habitudes éducatives pour préparer le coucher."),
    ("Pause active", "Propose une courte pause active pendant une journée de travail."),
)

RAG_SUGGESTIONS = (
    ("Sommeil", "Donne deux habitudes éducatives pour préparer le coucher avec une routine de sommeil."),
    ("Organisation", "Propose deux étapes pour organiser les révisions avec une tâche prioritaire."),
    ("Tester sans résultat", "Je cherche une recette de gâteau et des prévisions météo pour un voyage."),
)

AGENT_SUGGESTIONS = (
    ("Rechercher sur le sommeil", "Donne deux habitudes éducatives pour préparer le coucher avec une routine calme."),
    ("Consulter RAG-SOM-02", "Consulte RAG-SOM-02 et propose deux conseils éducatifs sur le sommeil."),
)

P5_PROMPT_COMPARISON = (
    {"scenario": "E01 — coucher", "prompt_a": "Réussi", "prompt_b": "Réussi"},
    {"scenario": "E02 — révisions", "prompt_a": "Réussi", "prompt_b": "Sortie invalide"},
    {"scenario": "T02 — pause active", "prompt_a": "Réussi", "prompt_b": "Réussi"},
)

EXPERIMENTAL_NOTICES = {
    "prompts": "Trois scénarios réels seulement ; le résultat ne mesure pas une qualité générale du modèle.",
    "temperatures": "Une seule exécution par scénario et température ; aucune conclusion statistique.",
    "agent": "Les latences de l'agent et du RAG proviennent de sessions différentes.",
}
