"""Tâche 1 : présentation du corpus et statistiques descriptives.

Entrée  : mental_health.csv (racine, data/ ou archive/)
Sorties : outputs/figures/01_distribution_classes.png
          outputs/figures/01_longueur_textes.png
          outputs/reports/01_presentation_dataset.md
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils import (
    GARDE_FOU_ETHIQUE,
    NOMS_CLASSES,
    SEED,
    creer_dossiers,
    ecrire_rapport,
    extrait,
    localiser_dataset,
    obtenir_logger,
    sauvegarder_figure,
    tableau_markdown,
)

log = obtenir_logger("01_eda")
np.random.seed(SEED)

# Indicateurs lexicaux (heuristique) d'un texte de type « enquête / recrutement »,
# hors-sujet par rapport à une publication de détresse. Ce n'est PAS une vérité terrain.
MOTIFS_ENQUETE = re.compile(
    r"\b(?:survey|questionnaire|research study|recruiting participants|participants)\b"
)

# Jetons-artefacts de collecte : résidus HTML (<br>, &amp;, &nbsp;) et marqueur « redflag ».
ARTEFACTS = ["br", "amp", "nbsp", "redflag"]


def statistiques_longueur(serie: pd.Series) -> dict:
    """Min, médiane, moyenne, écart-type, max et P95 d'une série numérique."""
    return {
        "min": serie.min(),
        "médiane": serie.median(),
        "moyenne": serie.mean(),
        "écart-type": serie.std(),
        "max": serie.max(),
        "P95": serie.quantile(0.95),
    }


def main() -> None:
    creer_dossiers()
    chemin = localiser_dataset(log)
    df = pd.read_csv(chemin, keep_default_na=False)

    # ------------------------------------------------------------------ #
    # 1. Structure générale
    # ------------------------------------------------------------------ #
    log.info("Dimensions : %d lignes x %d colonnes", *df.shape)
    types = df.dtypes.astype(str).to_dict()
    log.info("Colonnes et types : %s", types)
    # Valeurs manquantes : NaN natifs + chaînes vides ou blanches
    manquantes = pd.read_csv(chemin).isna().sum().to_dict()
    vides = int((df["text"].str.strip() == "").sum())
    log.info("Valeurs manquantes (NaN) : %s | textes vides ou blancs : %d", manquantes, vides)

    # ------------------------------------------------------------------ #
    # 2. Doublons
    # ------------------------------------------------------------------ #
    masque_surplus = df.duplicated(keep="first")
    nb_doublons = int(masque_surplus.sum())
    groupes = df[df.duplicated(keep=False)].groupby(["text", "label"]).size().reset_index(name="occurrences")
    conflits = int((df.groupby("text")["label"].nunique() > 1).sum())
    log.info("Doublons exacts (lignes en surplus) : %d | groupes concernés : %d", nb_doublons, len(groupes))
    log.info("Textes identiques avec étiquettes contradictoires : %d", conflits)

    # ------------------------------------------------------------------ #
    # 3. Distribution des classes
    # ------------------------------------------------------------------ #
    effectifs = df["label"].value_counts().sort_index()
    pourcents = effectifs / len(df) * 100
    for classe in effectifs.index:
        log.info("Classe %s : %d textes (%.2f %%)", NOMS_CLASSES[classe], effectifs[classe], pourcents[classe])
    ecart = abs(pourcents[0] - pourcents[1])
    log.info("Écart entre classes : %.2f points de pourcentage", ecart)

    # ------------------------------------------------------------------ #
    # 4. Longueur des textes par classe
    # ------------------------------------------------------------------ #
    df["nb_caracteres"] = df["text"].str.len()
    df["nb_mots"] = df["text"].str.split().str.len()
    lignes = []
    for classe in (0, 1):
        sous = df[df["label"] == classe]
        for unite, colonne in (("caractères", "nb_caracteres"), ("mots", "nb_mots")):
            lignes.append({"classe": NOMS_CLASSES[classe], "unité": unite, **statistiques_longueur(sous[colonne])})
    for unite, colonne in (("caractères", "nb_caracteres"), ("mots", "nb_mots")):
        lignes.append({"classe": "Ensemble", "unité": unite, **statistiques_longueur(df[colonne])})
    stats = pd.DataFrame(lignes)
    log.info("Statistiques de longueur :\n%s", stats.round(1).to_string(index=False))
    log.info("Textes de 0 mot : %d", int((df["nb_mots"] == 0).sum()))

    # ------------------------------------------------------------------ #
    # 5. Langue et caractères
    # ------------------------------------------------------------------ #
    non_ascii = int(df["text"].str.contains(r"[^\x00-\x7f]", regex=True).sum())
    avec_url = int(df["text"].str.contains(r"http|www", regex=True).sum())
    stop_en = {"the", "and", "to", "of", "is", "that", "it", "in", "my", "have"}
    echantillon = df["text"].sample(2000, random_state=SEED).str.split()
    part_stop = float(np.mean([sum(m in stop_en for m in mots) / max(len(mots), 1) for mots in echantillon]))
    log.info(
        "Langue : %d textes avec caractères non ASCII, %d avec URL ; part moyenne de mots vides "
        "anglais courants sur 2000 textes : %.1f %%", non_ascii, avec_url, part_stop * 100,
    )

    # ------------------------------------------------------------------ #
    # 6. Bruit d'étiquetage (heuristique)
    # ------------------------------------------------------------------ #
    df["marqueur_enquete"] = df["text"].str.contains(MOTIFS_ENQUETE)
    bruit = df.groupby("label")["marqueur_enquete"].agg(["sum", "size"])
    bruit["part_%"] = bruit["sum"] / bruit["size"] * 100
    log.info("Textes à marqueurs d'enquête/recherche par classe :\n%s", bruit.round(3).to_string())
    exemples_bruit = df[(df["label"] == 1) & df["marqueur_enquete"]].head(6)

    def contexte(texte: str) -> str:
        """Extrait ~70 caractères autour du premier marqueur d'enquête."""
        m = MOTIFS_ENQUETE.search(texte)
        return "..." + texte[max(0, m.start() - 70): m.end() + 70] + "..."

    # ------------------------------------------------------------------ #
    # 6 bis. Artefacts de collecte fortement liés à l'étiquette
    # ------------------------------------------------------------------ #
    lignes_art = []
    for jeton in ARTEFACTS:
        presence = df["text"].str.contains(rf"\b{jeton}\b", regex=True)
        n0 = int((presence & (df["label"] == 0)).sum())
        n1 = int((presence & (df["label"] == 1)).sum())
        lignes_art.append({"jeton": jeton, "textes classe 0": n0, "textes classe 1": n1,
                           "part classe 1 (%)": 100 * n1 / max(n0 + n1, 1)})
    artefacts = pd.DataFrame(lignes_art)
    url_presence = df["text"].str.contains(r"http", regex=True)
    n_url0 = int((url_presence & (df["label"] == 0)).sum())
    n_url1 = int((url_presence & (df["label"] == 1)).sum())
    log.info("Artefacts de collecte :\n%s", artefacts.round(1).to_string(index=False))
    log.info("Textes avec URL collée (« http ») : classe 0 = %d, classe 1 = %d", n_url0, n_url1)

    # ------------------------------------------------------------------ #
    # 7. Figures
    # ------------------------------------------------------------------ #
    sns.set_theme(style="whitegrid")
    couleurs = ["#2a9d8f", "#e76f51"]
    etiquettes = [NOMS_CLASSES[0], NOMS_CLASSES[1]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    barres = axes[0].bar(etiquettes, effectifs.values, color=couleurs)
    for barre, n, p in zip(barres, effectifs.values, pourcents.values):
        axes[0].text(barre.get_x() + barre.get_width() / 2, n, f"{n:,}\n({p:.2f} %)".replace(",", " "),
                     ha="center", va="bottom", fontsize=10)
    axes[0].set_ylim(0, effectifs.max() * 1.18)
    axes[0].set_title("Effectifs par classe")
    axes[0].set_ylabel("Nombre de textes")
    axes[1].pie(effectifs.values, labels=etiquettes, colors=couleurs, autopct="%1.2f %%", startangle=90,
                wedgeprops={"edgecolor": "white"})
    axes[1].set_title("Répartition des classes")
    fig.suptitle("Distribution des classes du corpus (jeu complet, avant déduplication)", fontsize=13)
    sauvegarder_figure(fig, "01_distribution_classes.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for j, (colonne, unite) in enumerate((("nb_mots", "mots"), ("nb_caracteres", "caractères"))):
        borne = df[colonne].quantile(0.99)  # on coupe l'affichage au P99 pour la lisibilité
        for classe in (0, 1):
            valeurs = df.loc[(df["label"] == classe) & (df[colonne] <= borne), colonne]
            axes[0, j].hist(valeurs, bins=60, alpha=0.6, color=couleurs[classe], label=NOMS_CLASSES[classe])
        axes[0, j].set_title(f"Longueur en {unite} (affichage limité au P99)")
        axes[0, j].set_xlabel(f"Nombre de {unite}")
        axes[0, j].set_ylabel("Nombre de textes")
        axes[0, j].legend()
        sns.boxplot(data=df[df[colonne] <= borne], x="label", y=colonne, hue="label", palette=couleurs,
                    legend=False, ax=axes[1, j], showfliers=False)
        axes[1, j].set_xticks([0, 1], etiquettes)
        axes[1, j].set_xlabel("Classe")
        axes[1, j].set_ylabel(f"Nombre de {unite}")
        axes[1, j].set_title(f"Boîtes à moustaches : longueur en {unite}")
    fig.suptitle("Longueur des textes par classe", fontsize=13)
    fig.tight_layout()
    sauvegarder_figure(fig, "01_longueur_textes.png")

    # ------------------------------------------------------------------ #
    # 8. Rapport Markdown
    # ------------------------------------------------------------------ #
    lignes_types = "\n".join(f"| `{c}` | `{t}` | {manquantes.get(c, 0)} |" for c, t in types.items())
    bruit_md = tableau_markdown(
        bruit.reset_index().rename(columns={"label": "classe", "sum": "textes à marqueurs", "size": "total",
                                            "part_%": "part (%)"}), decimales=3)
    exemples_md = "\n".join(f"- *(classe 1)* « {contexte(t)} »" for t in exemples_bruit["text"])
    artefacts_md = tableau_markdown(artefacts, decimales=1)
    doublons_md = tableau_markdown(groupes.assign(text=groupes["text"].map(lambda t: extrait(t, 80))))
    rapport = f"""# Tâche 1 : Présentation du jeu de données `mental_health.csv`

{GARDE_FOU_ETHIQUE}

## 1. Source et nature du corpus
- Corpus de publications informelles en **anglais**, de type forums / réseaux sociaux (style Reddit).
- Fichier lu : `{chemin.name}` ; texte déjà en minuscules, sans ponctuation, sans caractères non ASCII.
- Tâche : classification **binaire** de textes. `0` = publications ordinaires (bien-être / neutre),
  `1` = publications exprimant une détresse émotionnelle.

## 2. Structure
- **Dimensions :** {df.shape[0]:,} lignes × {df.shape[1]} colonnes (hors colonnes ajoutées par ce script).
- **Textes vides ou blancs :** {vides}. **Textes de 0 mot :** {int((df['nb_mots'] == 0).sum())}.

| Colonne | Type | Valeurs manquantes |
|---|---|---|
{lignes_types}

## 3. Doublons
- **{nb_doublons} doublons exacts** (lignes en surplus) répartis dans {len(groupes)} groupes de textes identiques.
- Textes identiques avec étiquettes contradictoires : **{conflits}**.
- Ces doublons sont supprimés dans `02_preprocessing.py`, avant la séparation train/test, pour éviter qu'un même
  texte figure à la fois dans l'entraînement et dans le test.

{doublons_md}

## 4. Distribution des classes
| Classe | Effectif | Part |
|---|---|---|
| {NOMS_CLASSES[0]} | {effectifs[0]:,} | {pourcents[0]:.2f} % |
| {NOMS_CLASSES[1]} | {effectifs[1]:,} | {pourcents[1]:.2f} % |

Écart de {ecart:.2f} point de pourcentage : le corpus est quasi équilibré. Aucun rééchantillonnage n'est nécessaire.

![Distribution des classes](../figures/01_distribution_classes.png)

## 5. Longueur des textes
{tableau_markdown(stats, decimales=1)}

![Longueur des textes](../figures/01_longueur_textes.png)

## 6. Langue
- Aucun caractère non ASCII ({non_ascii}) ; {avec_url} textes contiennent encore « http » ou « www ».
- Le vocabulaire dominant est anglais (`like`, `want`, `know`, `feel`, `life`, `people`, ...).
- Les mots vides anglais très courants (`the`, `and`, `to`, `of`, `is`, `that`, `it`, `in`, `my`, `have`) ne représentent que
  {part_stop * 100:.1f} % des mots sur un échantillon de 2 000 textes, ce qui est très bas pour de l'anglais brut
  (les mots vides y forment normalement une part importante du texte). Le corpus a donc **déjà subi un nettoyage partiel en amont** (minuscules, ponctuation retirée,
  une partie des mots vides filtrée). Des mots vides subsistent (`it`, `me`, `not`, `im`, `dont`) : le filtrage reste utile.
- Conséquence : le prétraitement utilise des ressources NLTK **anglaises** ; l'analyse reste en français.

## 7. Bruit d'étiquetage
Le scraping introduit quelques publications hors-sujet sous le label `1` (par exemple des enquêtes
universitaires publiées dans un forum de soutien). Il n'existe pas de vérité terrain pour mesurer ce bruit.
Un repérage **heuristique** par mots-clés (`survey`, `questionnaire`, `research study`, `participants`, ...) donne :

{bruit_md}

Ce repérage est approximatif : un mot-clé peut apparaître dans un texte légitime, et un texte hors-sujet peut ne contenir
aucun de ces mots. La liste ci-dessous montre des textes de classe `1` qui contiennent un marqueur
(certains sont hors-sujet, d'autres sont de vraies publications de détresse) :

{exemples_md}

Les textes d'enquête ou de recrutement de recherche existent bel et bien dans la classe `1` (par exemple des
études recrutant des participants sur un forum de prévention du suicide). Le mot-clé seul reste toutefois un
indicateur faible : la classe `0` en contient aussi. Les erreurs de classification seront ré-examinées dans
`05_analyse_resultats.md`.

## 8. Artefacts de collecte liés à l'étiquette
Des jetons laissés par le scraping sont fortement associés à une classe :

{artefacts_md}

- `br`, `amp`, `nbsp` sont des **résidus HTML** (`<br>`, `&amp;`, `&nbsp;`). Ils sont supprimés dans
  `02_preprocessing.py` (le cahier des charges demande de retirer les balises HTML).
- `redflag` provient d'un marqueur de collecte (presque exclusivement en classe `1`). Il n'est **pas** supprimé :
  l'écarter relèverait d'un choix de modélisation non demandé. Il constitue une **limite méthodologique** : un classifieur
  peut s'en servir comme raccourci. Son effet sera discuté dans l'analyse des résultats.
- {n_url0 + n_url1} textes contiennent une URL collée au texte voisin, sans espace ni ponctuation
  (classe `0` : {n_url0}, classe `1` : {n_url1}). Elles sont retirées au prétraitement.
- Les contractions n'ont plus d'apostrophe (`dont`, `cant`, `im`, `ive`) : la liste standard de mots vides NLTK
  (`don't`, `i'm`) ne les reconnaît pas. Le prétraitement en tient compte.
"""
    ecrire_rapport("01_presentation_dataset.md", rapport)
    log.info("Rapport écrit : outputs/reports/01_presentation_dataset.md")
    log.info("Étape 01 terminée.")


if __name__ == "__main__":
    main()
