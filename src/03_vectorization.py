"""Tâche 3 : représentations vectorielles (Word2Vec, BoW, TF-IDF).

ANTI-FUITE : le split train/test 80/20 stratifié est réalisé EN PREMIER. Word2Vec, CountVectorizer et
TfidfVectorizer sont ensuite ajustés (`fit`) uniquement sur le jeu d'entraînement. Le jeu de test est seulement
transformé (`transform`) avec ces modèles figés.

Entrée  : outputs/data_preprocessed.csv
Sorties : outputs/models/word2vec.model, bow_vectorizer.joblib, tfidf_vectorizer.joblib,
          split_ids.joblib, outputs/reports/03_qualite_word2vec.md
"""
import joblib
import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from utils import (
    DOSSIER_MODELES,
    GARDE_FOU_ETHIQUE,
    SEED,
    charger_corpus_pretraite,
    creer_dossiers,
    ecrire_rapport,
    matrice_word2vec,
    obtenir_logger,
    separer_train_test,
    tokens_depuis_chaine,
)

log = obtenir_logger("03_vectorisation")

# Hyperparamètres Word2Vec (cahier des charges : vector_size=100, window=5, min_count=2, sg=1)
W2V_PARAMS = dict(vector_size=100, window=5, min_count=2, sg=1)
W2V_EPOCHS = 10  # 10 passes sur le corpus d'entraînement (la valeur par défaut, 5, est jugée courte)
# Skip-gram (sg=1) : prédit les mots du contexte à partir du mot central. Il représente mieux les mots rares
# que CBOW, utile sur un corpus de taille moyenne (~1,8 M de jetons d'entraînement).

# Mots sondés pour juger la qualité sémantique (lemmes anglais présents dans le corpus)
MOTS_SONDES = {
    "Bien-être": ["happy", "relax", "exercise", "music", "friend"],
    "Sommeil": ["sleep", "insomnia", "tire", "nightmare"],  # « tire » = lemme de « tired »
    "Stress": ["stress", "anxiety", "pressure", "panic"],
    "Émotions": ["sad", "lonely", "angry", "cry", "hope"],
}


def main() -> None:
    creer_dossiers()
    df = charger_corpus_pretraite()
    log.info("Corpus nettoyé chargé : %d textes", len(df))

    # ------------------------------------------------------------------ #
    # 1. SPLIT AVANT TOUT APPRENTISSAGE
    # ------------------------------------------------------------------ #
    train_df, test_df = separer_train_test(df)
    log.info("Split stratifié 80/20 (random_state=%d) : train = %d, test = %d", SEED, len(train_df), len(test_df))
    for nom, part in (("train", train_df), ("test", test_df)):
        rep = part["label"].value_counts(normalize=True).sort_index() * 100
        log.info("  %s : classe 0 = %.2f %%, classe 1 = %.2f %%", nom, rep[0], rep[1])
    ids_train, ids_test = set(train_df["id_origine"]), set(test_df["id_origine"])
    assert not (ids_train & ids_test), "Fuite : des textes figurent dans train ET test"
    joblib.dump(
        {"train": train_df["id_origine"].tolist(), "test": test_df["id_origine"].tolist()},
        DOSSIER_MODELES / "split_ids.joblib",
    )

    docs_train = tokens_depuis_chaine(train_df["text_clean"])
    docs_test = tokens_depuis_chaine(test_df["text_clean"])

    # ------------------------------------------------------------------ #
    # 2. Word2Vec (entraîné sur le train uniquement)
    # ------------------------------------------------------------------ #
    log.info("Entraînement de Word2Vec (skip-gram) sur %d textes d'entraînement...", len(docs_train))
    # workers=1 + seed fixe : résultat reproductible (le multi-thread rend gensim non déterministe)
    w2v = Word2Vec(sentences=docs_train, seed=SEED, workers=1, epochs=W2V_EPOCHS, **W2V_PARAMS)
    w2v.save(str(DOSSIER_MODELES / "word2vec.model"))
    vecteurs = w2v.wv
    log.info("Vocabulaire Word2Vec : %d mots (min_count=%d)", len(vecteurs), W2V_PARAMS["min_count"])

    # Couverture du vocabulaire sur le test (mots inconnus ignorés)
    jetons_test = [t for d in docs_test for t in d]
    couverts = sum(t in vecteurs.key_to_index for t in jetons_test)
    log.info("Couverture du test : %.2f %% des jetons connus de Word2Vec", 100 * couverts / len(jetons_test))

    X_train_w2v, nuls_train = matrice_word2vec(docs_train, vecteurs, W2V_PARAMS["vector_size"])
    X_test_w2v, nuls_test = matrice_word2vec(docs_test, vecteurs, W2V_PARAMS["vector_size"])
    log.info("Matrices Word2Vec : train %s, test %s | documents à vecteur nul : train = %d, test = %d",
             X_train_w2v.shape, X_test_w2v.shape, nuls_train, nuls_test)

    # ------------------------------------------------------------------ #
    # 3. BoW et TF-IDF (ajustés sur le train uniquement)
    # ------------------------------------------------------------------ #
    # Mêmes paramètres pour les deux : unigrammes, min_df=2 (mots présents dans >= 2 textes d'entraînement),
    # 20 000 termes maximum (limite la mémoire et le temps du KNN).
    params_sparse = dict(min_df=2, max_features=20000, ngram_range=(1, 1))
    bow = CountVectorizer(**params_sparse)
    tfidf = TfidfVectorizer(sublinear_tf=True, **params_sparse)
    X_train_bow = bow.fit_transform(train_df["text_clean"])
    X_test_bow = bow.transform(test_df["text_clean"])
    X_train_tfidf = tfidf.fit_transform(train_df["text_clean"])
    X_test_tfidf = tfidf.transform(test_df["text_clean"])
    joblib.dump(bow, DOSSIER_MODELES / "bow_vectorizer.joblib")
    joblib.dump(tfidf, DOSSIER_MODELES / "tfidf_vectorizer.joblib")
    densite = X_train_bow.nnz / (X_train_bow.shape[0] * X_train_bow.shape[1]) * 100
    log.info("BoW : train %s, test %s | densité %.3f %%", X_train_bow.shape, X_test_bow.shape, densite)
    log.info("TF-IDF : train %s, test %s (sublinear_tf=True)", X_train_tfidf.shape, X_test_tfidf.shape)

    # Contrôle anti-fuite : les vocabulaires BoW/TF-IDF ne doivent venir que du train
    vocab_train = {t for d in docs_train for t in d}
    assert set(bow.vocabulary_) <= vocab_train, "Fuite : le vocabulaire BoW contient des mots absents du train"
    assert set(tfidf.vocabulary_) <= vocab_train, "Fuite : le vocabulaire TF-IDF contient des mots absents du train"
    assert set(vecteurs.key_to_index) <= vocab_train, "Fuite : le vocabulaire Word2Vec contient des mots hors train"
    log.info("Contrôle anti-fuite réussi : les trois vocabulaires sont inclus dans celui du jeu d'entraînement.")

    # ------------------------------------------------------------------ #
    # 4. Qualité sémantique de Word2Vec
    # ------------------------------------------------------------------ #
    lignes_md = []
    for theme, mots in MOTS_SONDES.items():
        for mot in mots:
            if mot in vecteurs.key_to_index:
                voisins = vecteurs.most_similar(mot, topn=8)
                texte = ", ".join(f"{m} ({s:.2f})" for m, s in voisins)
                log.info("[%s] « %s » -> %s", theme, mot, texte)
                lignes_md.append(f"| {theme} | `{mot}` | {texte} |")
            else:
                log.warning("[%s] « %s » absent du vocabulaire Word2Vec", theme, mot)
                lignes_md.append(f"| {theme} | `{mot}` | *absent du vocabulaire* |")

    # Test de similarité entre paires (cohérence sémantique attendue)
    # Les mots sont des lemmes : « depress » (depressed), « tire » (tired).
    paires = [("sad", "depress"), ("sleep", "tire"), ("anxiety", "panic"), ("sad", "pizza")]
    lignes_paires = []
    for a, b in paires:
        if a in vecteurs.key_to_index and b in vecteurs.key_to_index:
            s = float(vecteurs.similarity(a, b))
            log.info("Similarité cosinus (%s, %s) = %.3f", a, b, s)
            lignes_paires.append(f"| `{a}` | `{b}` | {s:.3f} |")
        else:
            lignes_paires.append(f"| `{a}` | `{b}` | *mot absent* |")

    rapport = f"""# Tâche 3 : qualité sémantique du modèle Word2Vec

{GARDE_FOU_ETHIQUE}

## Configuration
- Modèle : `gensim.models.Word2Vec`, **skip-gram** (`sg=1`), `vector_size=100`, `window=5`, `min_count=2`, `epochs={W2V_EPOCHS}`, `seed={SEED}`, `workers=1` (reproductibilité).
- Corpus d'entraînement : **{len(docs_train)} textes du jeu d'entraînement uniquement** (le jeu de test n'a jamais été vu).
- Vocabulaire appris : **{len(vecteurs)} mots**. Couverture du jeu de test : **{100 * couverts / len(jetons_test):.2f} %** des jetons.
- Représentation d'un document : moyenne des vecteurs de ses mots connus (documents sans mot connu : vecteur nul ; train = {nuls_train}, test = {nuls_test}).

## Plus proches voisins (similarité cosinus)
| Thème | Mot sondé | 8 plus proches voisins |
|---|---|---|
{chr(10).join(lignes_md)}

## Similarités de paires
| Mot A | Mot B | Cosinus |
|---|---|---|
{chr(10).join(lignes_paires)}

## Lecture
Les mots sondés sont des **lemmes** (par exemple `tire` pour « tired »). Les voisins reflètent le **vocabulaire du corpus**
(messages de forums), pas un sens général de la langue : ce sont des co-occurrences. Un voisin peut donc être lié
thématiquement sans être un synonyme.

Qualité observée : les voisins de `exercise` (yoga, meditation, workout, gym), `anxiety` (phobia, depression, agoraphobia),
`panic` (attack, anxiety), `cry` (wail, sob) et `angry` (mad, upset) sont cohérents. Le corpus contient aussi des
**mots collés** issus du nettoyage amont (`sadi`, `lonelyi`, `friendmy`), qui apparaissent parmi les voisins de `happy`,
`sad` et `friend` : ce bruit lexical dégrade la qualité des voisins pour ces mots. Les voisins de `happy` (`suicidally`,
`dissapointed`) suggèrent aussi que, sur ce corpus, `happy` apparaît fréquemment dans des contextes de détresse (par exemple une négation ou un contraste).
Cette vérification est qualitative et ne garantit pas la performance en classification.
"""
    ecrire_rapport("03_qualite_word2vec.md", rapport)
    log.info("Modèles enregistrés dans outputs/models/ ; rapport : outputs/reports/03_qualite_word2vec.md")
    log.info("Étape 03 terminée.")


if __name__ == "__main__":
    main()
