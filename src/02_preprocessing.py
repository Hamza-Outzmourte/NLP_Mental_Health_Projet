"""Tâche 2 : nettoyage, déduplication, tokenisation, stop words, lemmatisation.

Les ressources linguistiques sont ANGLAISES (le corpus est en anglais) ; les logs sont en français.

Entrée  : mental_health.csv
Sortie  : outputs/data_preprocessed.csv  (colonnes : id_origine, text_original, text_clean, label, nb_tokens)
"""
import re

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

from utils import (
    CHEMIN_PRETRAITE,
    SEED,
    assurer_ressources_nltk,
    creer_dossiers,
    localiser_dataset,
    obtenir_logger,
)

log = obtenir_logger("02_preprocessing")

# --------------------------------------------------------------------------- #
# Expressions régulières de nettoyage (appliquées dans cet ordre)
# --------------------------------------------------------------------------- #
RE_HTML_BALISE = re.compile(r"<[^>]+>")
RE_HTML_ENTITE = re.compile(r"&[a-z]+;|&#\d+;")
# Doubles sauts de ligne HTML (<br><br>) dont les chevrons ont été perdus : « skillsbr br when ».
# Le premier « br » est collé au mot précédent ; on supprime toute la séquence « br br ».
RE_BR_COLLES = re.compile(r"br(?:\s+br)+\b")
# URL commençant par http/https/www jusqu'au prochain espace. Dans ce corpus, la ponctuation a déjà été
# supprimée : les URL sont souvent collées au mot précédent (« lookhttpsimgurcom... »). On coupe donc
# à partir de « http » même au milieu d'un mot.
RE_URL = re.compile(r"(?:https?|www)\S*")
RE_MENTION = re.compile(r"@\w+")
RE_CHIFFRES = re.compile(r"\d+")
RE_NON_LETTRES = re.compile(r"[^a-z\s]")
RE_ESPACES = re.compile(r"\s+")

# Résidus HTML laissés sous forme de simples mots (« br », « amp », « nbsp ») une fois les chevrons perdus.
TOKENS_ARTEFACTS_HTML = {"br", "amp", "nbsp"}


def construire_stopwords() -> set[str]:
    """Stop words anglais NLTK, adaptés au corpus et en CONSERVANT les négations.

    Choix documentés :
    - Le corpus n'a plus d'apostrophes (« dont », « cant », « im ») : on ajoute aux stop words les
      variantes sans apostrophe des mots vides NLTK (« i'm » -> « im »), sauf pour les négations.
    - Les négations (no, nor, not, never, dont, cant, ...) sont CONSERVÉES : elles portent du sens
      pour distinguer « je vais bien » de « je ne vais pas bien ».
    """
    base = set(stopwords.words("english"))
    negations = {
        "no", "nor", "not", "never", "cannot", "cant", "dont", "doesnt", "didnt", "wont", "wouldnt",
        "couldnt", "shouldnt", "isnt", "arent", "wasnt", "werent", "hasnt", "havent", "hadnt",
        "neednt", "mustnt", "mightnt", "shant", "aint", "nothing", "none", "nobody", "neither",
    }
    sans_apostrophe = {w.replace("'", "") for w in base if "'" in w}
    supplementaires = {"im", "ive", "youre", "youve", "theyre", "theyve", "thats", "hes", "shes", "weve", "theres"}
    # Fragments issus du découpage des contractions par NLTK (« don't » -> « don », « t »)
    fragments = {"don", "t", "s", "d", "ll", "m", "o", "re", "ve", "y"}
    stop = (base | sans_apostrophe | supplementaires | fragments) - negations
    # On retire aussi « against » et « nothing » du filtrage (déjà ôté pour nothing) : sens utile
    stop.discard("against")
    # « ill » (i'll) peut aussi signifier « malade » : on le conserve. « id » (i'd) reste un mot vide car, dans ce
    # corpus sans apostrophes, il provient presque toujours de « i'd ».
    for ambigu in ("ill", "hed", "wed", "shed"):
        stop.discard(ambigu)
    return stop


class Pretraiteur:
    """Pipeline : nettoyage regex -> tokenisation -> stop words -> lemmatisation."""

    def __init__(self) -> None:
        self.stop = construire_stopwords()
        self.lemmatiseur = WordNetLemmatizer()
        self.tokeniseur = RegexpTokenizer(r"[a-z]+")
        self._cache: dict[str, str] = {}

    def nettoyer(self, texte: str) -> str:
        """Nettoyage : minuscules, balises HTML, URL, mentions, chiffres, caractères spéciaux."""
        texte = texte.lower()
        texte = RE_HTML_BALISE.sub(" ", texte)
        texte = RE_BR_COLLES.sub(" ", texte)
        texte = RE_HTML_ENTITE.sub(" ", texte)
        texte = RE_URL.sub(" ", texte)
        texte = RE_MENTION.sub(" ", texte)
        texte = RE_CHIFFRES.sub(" ", texte)
        texte = RE_NON_LETTRES.sub(" ", texte)
        return RE_ESPACES.sub(" ", texte).strip()

    def lemmatiser(self, mot: str) -> str:
        """Lemmatisation WordNet : nom d'abord ; verbe seulement si le nom ne change rien.

        Garde-fous : les mots en « -ss » (ass, class, miss) sont conservés, et un lemme de moins de
        3 lettres issu d'un mot plus long est rejeté (évite « was » -> « wa »).
        """
        if mot in self._cache:
            return self._cache[mot]
        if mot.endswith("ss"):
            lemme = mot
        else:
            lemme = self.lemmatiseur.lemmatize(mot, pos="n")
            if lemme == mot:
                lemme = self.lemmatiseur.lemmatize(mot, pos="v")
            if len(lemme) < 3 <= len(mot):
                lemme = mot
        self._cache[mot] = lemme
        return lemme

    def transformer(self, texte: str) -> list[str]:
        """Retourne la liste de lemmes d'un texte brut."""
        propre = self.nettoyer(texte)
        if not propre:
            return []
        # Après nettoyage, le texte ne contient plus que des lettres et des espaces. On utilise un
        # RegexpTokenizer NLTK plutôt que word_tokenize, qui scinde « gonna » en « gon » + « na ».
        jetons = self.tokeniseur.tokenize(propre)
        resultat = []
        for jeton in jetons:
            if len(jeton) < 2 or jeton in self.stop or jeton in TOKENS_ARTEFACTS_HTML:
                continue
            lemme = self.lemmatiser(jeton)
            if lemme in self.stop or lemme in TOKENS_ARTEFACTS_HTML:
                continue
            resultat.append(lemme)
        return resultat


def choisir_exemples(df: pd.DataFrame) -> list[int]:
    """Choisit 3 exemples illustratifs et reproductibles : balise HTML, URL, négation."""
    longueur = df["text"].str.split().str.len()
    court = df[(longueur >= 12) & (longueur <= 45)]
    criteres = [
        ("résidu HTML", court["text"].str.contains(r"\bbr br\b|br br", regex=True)),
        ("URL collée", court["text"].str.contains(r"http", regex=True)),
        ("négations", court["text"].str.contains(r"\b(?:dont|cant|never|not)\b", regex=True) & (court["label"] == 1)),
    ]
    indices = []
    for _, masque in criteres:
        candidats = court[masque & ~court.index.isin(indices)]
        if len(candidats):
            indices.append(int(candidats.sample(1, random_state=SEED).index[0]))
    return indices


def main() -> None:
    creer_dossiers()
    assurer_ressources_nltk(log)
    chemin = localiser_dataset(log)
    brut = pd.read_csv(chemin, keep_default_na=False)
    brut["id_origine"] = brut.index
    log.info("Corpus brut : %d lignes", len(brut))

    # 1. Suppression des doublons exacts (avant tout split)
    avant = len(brut)
    df = brut.drop_duplicates(subset=["text", "label"], keep="first").copy()
    log.info("Doublons exacts supprimés : %d (reste %d lignes)", avant - len(df), len(df))

    # 2. Pipeline de prétraitement
    pre = Pretraiteur()
    log.info("Stop words anglais : %d mots (négations conservées, variantes sans apostrophe ajoutées)", len(pre.stop))
    df["tokens"] = df["text"].map(pre.transformer)
    df["nb_tokens"] = df["tokens"].map(len)

    # 3. Suppression des textes vides après nettoyage
    vides = df["nb_tokens"] == 0
    log.info("Textes vides après nettoyage supprimés : %d (classe 0 : %d, classe 1 : %d)",
             int(vides.sum()), int((vides & (df.label == 0)).sum()), int((vides & (df.label == 1)).sum()))
    df = df[~vides].copy()

    # 4. Doublons créés par le nettoyage : un même contenu ne doit pas se retrouver dans train ET test
    df["text_clean"] = df["tokens"].map(" ".join)
    n_clean_dup = int(df.duplicated(subset=["text_clean"], keep=False).sum())
    conflits = int((df.groupby("text_clean")["label"].nunique() > 1).sum())
    log.info("Textes dont la version nettoyée est dupliquée : %d lignes (dont %d contenus à étiquettes contradictoires)",
             n_clean_dup, conflits)
    # Contenus contradictoires : suppression de toutes leurs occurrences (étiquette non fiable)
    contradictoires = df.groupby("text_clean")["label"].transform("nunique") > 1
    df = df[~contradictoires]
    avant_dedup = len(df)
    df = df.drop_duplicates(subset=["text_clean"], keep="first")
    log.info("Après nettoyage : %d doublons supprimés, %d lignes contradictoires supprimées",
             avant_dedup - len(df), int(contradictoires.sum()))

    # 5. Statistiques
    df = df.reset_index(drop=True)
    vocab_avant = len({m for t in brut["text"] for m in t.split()})
    vocab_apres = len({m for t in df["tokens"] for m in t})
    log.info("Vocabulaire : %d mots distincts avant, %d lemmes distincts après", vocab_avant, vocab_apres)
    log.info("Longueur moyenne : %.1f mots avant -> %.1f lemmes après",
             brut["text"].str.split().str.len().mean(), df["nb_tokens"].mean())
    log.info("Répartition finale : %s", df["label"].value_counts().sort_index().to_dict())

    # 6. Exemples Avant / Après
    for rang, i in enumerate(choisir_exemples(df.assign(text=df["text"])), start=1):
        log.info("--- Exemple %d (classe %d, id_origine=%d) ---", rang, df.loc[i, "label"], df.loc[i, "id_origine"])
        log.info("AVANT : %s", " ".join(df.loc[i, "text"].split())[:400])
        log.info("APRÈS : %s", df.loc[i, "text_clean"][:400])

    # 7. Sauvegarde
    sortie = df[["id_origine", "text", "text_clean", "label", "nb_tokens"]].rename(columns={"text": "text_original"})
    sortie.to_csv(CHEMIN_PRETRAITE, index=False, encoding="utf-8")
    log.info("Corpus nettoyé enregistré : %s (%d lignes)", CHEMIN_PRETRAITE.name, len(sortie))
    log.info("Étape 02 terminée.")


if __name__ == "__main__":
    main()
