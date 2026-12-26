"""Tâche 6 : comparaison des modèles et rapport d'interprétation (en français).

Tous les chiffres du rapport sont calculés à partir de outputs/reports/04_metriques_brutes.csv et
04_predictions_test.csv : aucune valeur n'est saisie à la main.

Sorties : outputs/reports/comparaison_modeles.csv
          outputs/figures/05_comparaison_performances.png
          outputs/reports/05_analyse_resultats.md
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from utils import (
    DOSSIER_RAPPORTS,
    GARDE_FOU_ETHIQUE,
    SEED,
    charger_corpus_pretraite,
    creer_dossiers,
    ecrire_rapport,
    obtenir_logger,
    sauvegarder_figure,
    separer_train_test,
    tableau_markdown,
)

log = obtenir_logger("05_analyse")
MOTIFS_ENQUETE = re.compile(r"\b(?:survey|questionnaire|research study|recruiting participants|participants)\b")
COLONNES_SCORES = ["Accuracy", "Precision (classe 1)", "Precision (macro)", "Recall (classe 1)",
                   "Recall (macro)", "F1 (classe 1)", "F1 (macro)"]


def classement(serie: pd.Series) -> str:
    """Phrase « A (0.9000) > B (0.8800) > ... » à partir d'une série triée."""
    triee = serie.sort_values(ascending=False)
    return " > ".join(f"{nom} ({valeur:.4f})" for nom, valeur in triee.items())


def main() -> None:
    creer_dossiers()
    met = pd.read_csv(DOSSIER_RAPPORTS / "04_metriques_brutes.csv")
    pred = pd.read_csv(DOSSIER_RAPPORTS / "04_predictions_test.csv")
    log.info("Métriques chargées : %d combinaisons", len(met))

    # ------------------------------------------------------------------ #
    # 1. Tableau comparatif CSV
    # ------------------------------------------------------------------ #
    comp = met.copy()
    comp["Combinaison"] = comp["Représentation"] + " x " + comp["Modèle"]
    comp["Rang (F1 macro)"] = comp["F1 (macro)"].rank(ascending=False, method="min").astype(int)
    colonnes = ["Rang (F1 macro)", "Représentation", "Modèle"] + COLONNES_SCORES + \
               ["Temps entraînement (s)", "Temps prédiction (s)"]
    comp = comp.sort_values("Rang (F1 macro)")[colonnes]
    comp.round(4).to_csv(DOSSIER_RAPPORTS / "comparaison_modeles.csv", index=False, encoding="utf-8-sig")
    log.info("Tableau comparatif :\n%s", comp[["Rang (F1 macro)", "Représentation", "Modèle", "Accuracy",
                                             "F1 (classe 1)", "F1 (macro)"]].round(4).to_string(index=False))

    # ------------------------------------------------------------------ #
    # 2. Graphique comparatif
    # ------------------------------------------------------------------ #
    sns.set_theme(style="whitegrid")
    modeles_ordre = ["Bayes naïf", "KNN (k=5, cosinus)", "Régression logistique"]
    met["Famille"] = met["Modèle"].map(lambda m: "Bayes naïf" if "NB" in m else m)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, score in zip(axes.ravel(), ["Accuracy", "F1 (macro)", "Precision (classe 1)", "Recall (classe 1)"]):
        tab = met.pivot(index="Représentation", columns="Famille", values=score)[modeles_ordre]
        tab = tab.loc[["BoW", "TF-IDF", "Word2Vec"]]
        tab.plot(kind="bar", ax=ax, rot=0, width=0.8, color=["#8ecae6", "#219ebc", "#023047"])
        for conteneur in ax.containers:
            ax.bar_label(conteneur, fmt="%.3f", fontsize=8, padding=2)
        ax.set_ylim(max(0.0, tab.values.min() - 0.08), min(1.0, tab.values.max() + 0.05))
        ax.set_title(score)
        ax.set_xlabel("Représentation vectorielle")
        ax.set_ylabel("Score (jeu de test)")
        poignees, etiquettes_leg = ax.get_legend_handles_labels()
        ax.get_legend().remove() if ax.get_legend() else None
    # Légende unique sous les graphiques (évite de masquer les étiquettes de valeurs)
    fig.legend(poignees, etiquettes_leg, title="Modèle", loc="lower center", ncol=3, fontsize=10)
    fig.suptitle("Comparaison des performances : représentations x modèles (axes tronqués pour la lisibilité)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    sauvegarder_figure(fig, "05_comparaison_performances.png")

    # ------------------------------------------------------------------ #
    # 3. Agrégats pour l'interprétation
    # ------------------------------------------------------------------ #
    moy_repr = met.groupby("Représentation")["F1 (macro)"].mean()
    moy_modele = met.groupby("Famille")["F1 (macro)"].mean()
    meilleur = met.loc[met["F1 (macro)"].idxmax()]
    pire = met.loc[met["F1 (macro)"].idxmin()]
    cle_meilleur = f"{meilleur['Représentation']} | {meilleur['Modèle']}"
    lr = met[met["Famille"] == "Régression logistique"].set_index("Représentation")["F1 (macro)"]
    nb = met[met["Famille"] == "Bayes naïf"].set_index("Représentation")["F1 (macro)"]
    knn = met[met["Famille"] == "KNN (k=5, cosinus)"].set_index("Représentation")
    log.info("Meilleure combinaison : %s (F1 macro = %.4f)", cle_meilleur, meilleur["F1 (macro)"])

    # ------------------------------------------------------------------ #
    # 4. Analyse des erreurs du meilleur modèle
    # ------------------------------------------------------------------ #
    df = charger_corpus_pretraite()
    _, test_df = separer_train_test(df)
    assert test_df["id_origine"].tolist() == pred["id_origine"].tolist(), "Prédictions non alignées avec le test"
    ev = test_df.copy()
    ev["y_pred"] = pred[cle_meilleur].to_numpy()
    ev["erreur"] = ev["y_pred"] != ev["label"]
    ev["type"] = np.select([(ev.label == 0) & (ev.y_pred == 1), (ev.label == 1) & (ev.y_pred == 0)],
                           ["faux positif", "faux négatif"], "correct")
    n_fp, n_fn = int((ev.type == "faux positif").sum()), int((ev.type == "faux négatif").sum())
    log.info("Erreurs du meilleur modèle : %d faux positifs, %d faux négatifs", n_fp, n_fn)

    ev["redflag"] = ev["text_clean"].str.contains("redflag")
    ev["enquete"] = ev["text_original"].str.contains(MOTIFS_ENQUETE)
    ev["quartile_longueur"] = pd.qcut(ev["nb_tokens"], 4, labels=["Q1 (plus courts)", "Q2", "Q3", "Q4 (plus longs)"])
    erreur_longueur = ev.groupby("quartile_longueur", observed=True).agg(
        bornes_min=("nb_tokens", "min"), bornes_max=("nb_tokens", "max"), n=("erreur", "size"),
        taux_erreur=("erreur", "mean")).reset_index()
    erreur_longueur["taux_erreur"] *= 100
    erreur_longueur = erreur_longueur.rename(columns={
        "quartile_longueur": "Quartile de longueur", "bornes_min": "min lemmes", "bornes_max": "max lemmes",
        "n": "textes", "taux_erreur": "taux d'erreur (%)"})

    # Résumé agrégé uniquement : aucun texte individuel n'est publié dans le rapport.
    resume_erreurs = ev[ev["erreur"]].groupby("type").agg(
        effectif=("erreur", "size"),
        longueur_mediane=("nb_tokens", "median"),
        longueur_moyenne=("nb_tokens", "mean"),
        marqueurs_enquete=("enquete", "sum"),
        marqueur_redflag=("redflag", "sum"),
    ).reset_index().rename(columns={
        "type": "Type d'erreur", "effectif": "Effectif", "longueur_mediane": "Longueur médiane (lemmes)",
        "longueur_moyenne": "Longueur moyenne (lemmes)", "marqueurs_enquete": "Marqueurs d'enquête",
        "marqueur_redflag": "Marqueur redflag",
    })

    rf = ev[ev.redflag]
    sans_rf = ev[~ev.redflag]
    taux_rf = 100 * rf["erreur"].mean() if len(rf) else float("nan")
    taux_sans = 100 * sans_rf["erreur"].mean()
    part_rf_c1 = 100 * ev[(ev.label == 1)]["redflag"].mean()
    part_rf_c0 = 100 * ev[(ev.label == 0)]["redflag"].mean()
    fn_rf = int(((ev.type == "faux négatif") & ev.redflag).sum())
    fp_rf = int(((ev.type == "faux positif") & ev.redflag).sum())
    fp_enq = int(((ev.type == "faux positif") & ev.enquete).sum())
    fn_enq = int(((ev.type == "faux négatif") & ev.enquete).sum())
    enq_c1 = int(((ev.label == 1) & ev.enquete).sum())
    enq_c1_err = int(((ev.label == 1) & ev.enquete & ev.erreur).sum())

    # Ablation : TF-IDF + régression logistique SANS le jeton « redflag » (ajusté sur le train uniquement)
    train_df, _ = separer_train_test(df)
    retirer = lambda s: s.str.replace(r"\S*redflag\S*", " ", regex=True)  # noqa: E731
    vec_abl = TfidfVectorizer(min_df=2, max_features=20000, sublinear_tf=True)
    X_tr = vec_abl.fit_transform(retirer(train_df["text_clean"]))
    X_te = vec_abl.transform(retirer(test_df["text_clean"]))
    lr_abl = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr, train_df["label"])
    p_abl = lr_abl.predict(X_te)
    acc_abl, f1_abl = accuracy_score(test_df["label"], p_abl), f1_score(test_df["label"], p_abl, average="macro")
    ref = met[(met["Représentation"] == "TF-IDF") & (met["Modèle"] == "Régression logistique")].iloc[0]
    log.info("Ablation sans « redflag » : accuracy %.4f (réf. %.4f), F1 macro %.4f (réf. %.4f)",
             acc_abl, ref["Accuracy"], f1_abl, ref["F1 (macro)"])

    log.info("Rapport d'erreurs : publication d'agrégats uniquement, aucun texte individuel.")

    # ------------------------------------------------------------------ #
    # 5. Rapport Markdown
    # ------------------------------------------------------------------ #
    tab_complet = tableau_markdown(comp.round(4), decimales=4)
    ecart_nb_lr = {r: lr[r] - nb[r] for r in lr.index}
    ordre_repr = moy_repr.sort_values(ascending=False).index.tolist()
    temps_knn = ", ".join(f"{r} : {knn.loc[r, 'Temps prédiction (s)']:.1f} s" for r in knn.index)

    rapport = f"""# Tâche 6 : analyse des résultats et interprétation

{GARDE_FOU_ETHIQUE}

Tous les chiffres ci-dessous proviennent de l'exécution réelle du pipeline (`04_classification_eval.py`).
Jeu de test : **{len(test_df)} textes** (split stratifié 80/20, `random_state={SEED}`), une seule évaluation par
combinaison (pas de validation croisée) : les différences de moins d'environ 1 point sont à interpréter avec prudence.

## 1. Tableau comparatif (trié par F1 macro)
{tab_complet}

![Comparaison des performances](../figures/05_comparaison_performances.png)

Meilleure combinaison : **{meilleur['Représentation']} x {meilleur['Modèle']}** (F1 macro = {meilleur['F1 (macro)']:.4f},
accuracy = {meilleur['Accuracy']:.4f}). Moins bonne : **{pire['Représentation']} x {pire['Modèle']}**
(F1 macro = {pire['F1 (macro)']:.4f}, accuracy = {pire['Accuracy']:.4f}).

## 2. Comparaison des représentations : Word2Vec, TF-IDF, BoW
F1 macro moyen sur les trois modèles : {classement(moy_repr)}.

| Modèle | BoW | TF-IDF | Word2Vec |
|---|---|---|---|
| Bayes naïf | {nb['BoW']:.4f} | {nb['TF-IDF']:.4f} | {nb['Word2Vec']:.4f} |
| KNN | {knn.loc['BoW', 'F1 (macro)']:.4f} | {knn.loc['TF-IDF', 'F1 (macro)']:.4f} | {knn.loc['Word2Vec', 'F1 (macro)']:.4f} |
| Régression logistique | {lr['BoW']:.4f} | {lr['TF-IDF']:.4f} | {lr['Word2Vec']:.4f} |

*(F1 macro par combinaison)*

- **TF-IDF vs BoW.** TF-IDF pondère les mots par leur rareté et atténue les mots très fréquents. Avec le Bayes naïf, l'écart
  TF-IDF - BoW est de {nb['TF-IDF'] - nb['BoW']:+.4f} ; avec le KNN, de {knn.loc['TF-IDF', 'F1 (macro)'] - knn.loc['BoW', 'F1 (macro)']:+.4f} ;
  avec la régression logistique, de {lr['TF-IDF'] - lr['BoW']:+.4f}.
- **Word2Vec vs représentations creuses.** Word2Vec résume chaque texte en 100 dimensions (moyenne des vecteurs de mots) :
  l'ordre des mots et la longueur sont perdus et la moyenne dilue les mots rares mais décisifs. En contrepartie, la
  représentation est dense et compacte. Avec le Bayes naïf gaussien, l'écart Word2Vec - TF-IDF est de
  {nb['Word2Vec'] - nb['TF-IDF']:+.4f} ; avec le KNN, de {knn.loc['Word2Vec', 'F1 (macro)'] - knn.loc['TF-IDF', 'F1 (macro)']:+.4f} ;
  avec la régression logistique, de {lr['Word2Vec'] - lr['TF-IDF']:+.4f}.
- **Lecture.** Le gain apporté par le vecteur dense dépend du modèle : le KNN profite de la proximité cosinus entre vecteurs
  denses (comparer à BoW : {knn.loc['Word2Vec', 'F1 (macro)'] - knn.loc['BoW', 'F1 (macro)']:+.4f}), alors que `GaussianNB` suppose des
  dimensions indépendantes et gaussiennes, hypothèse peu réaliste pour des moyennes de vecteurs Word2Vec.

## 3. Comparaison des modèles : Naïve Bayes, KNN, régression logistique
F1 macro moyen sur les trois représentations : {classement(moy_modele)}.

- **Régression logistique** : écart avec le Bayes naïf de {ecart_nb_lr['BoW']:+.4f} (BoW), {ecart_nb_lr['TF-IDF']:+.4f} (TF-IDF),
  {ecart_nb_lr['Word2Vec']:+.4f} (Word2Vec) en F1 macro. Un modèle linéaire apprend un poids par mot (ou par dimension), sans
  hypothèse d'indépendance entre variables.
- **Naïve Bayes** : entraînement quasi instantané, mais l'hypothèse d'indépendance conditionnelle des mots est forte.
  `MultinomialNB` suppose des comptes (BoW, TF-IDF) ; `GaussianNB` est utilisé sur Word2Vec car les composantes sont négatives.
- **KNN** (k=5, cosinus, recherche exhaustive) : pas d'entraînement, mais chaque prédiction compare le texte à tous les
  textes d'entraînement. Temps de prédiction sur le test : {temps_knn}. Le KNN subit la malédiction de la dimension sur les
  matrices creuses de 20 000 termes au maximum (BoW, TF-IDF), où les distances deviennent peu discriminantes. Dans cette
  expérience, le KNN est le moins bon en BoW (F1 macro {knn.loc['BoW', 'F1 (macro)']:.4f}) et gagne {knn.loc['TF-IDF', 'F1 (macro)'] - knn.loc['BoW', 'F1 (macro)']:+.4f} avec la pondération TF-IDF.

## 4. Analyse des erreurs du meilleur modèle ({meilleur['Représentation']} x {meilleur['Modèle']})
Sur {len(ev)} textes de test : **{n_fp} faux positifs** (texte de classe `0` prédit `1`) et **{n_fn} faux négatifs**
(texte de classe `1` prédit `0`), soit un taux d'erreur de {100 * ev['erreur'].mean():.2f} %.

### 4.1 Erreurs selon la longueur du texte
{tableau_markdown(erreur_longueur, decimales=2)}

Le taux d'erreur est de {erreur_longueur.iloc[0, -1]:.2f} % pour le quartile des textes les plus courts et de
{erreur_longueur.iloc[-1, -1]:.2f} % pour celui des plus longs. Les textes courts fournissent peu de mots pour décider, ce qui
est une explication plausible (non vérifiée par une expérience dédiée). Rappel (cf. EDA) : la classe `1` est plus longue en médiane
que la classe `0`, donc la longueur est elle-même corrélée à l'étiquette.

### 4.2 Synthèse agrégée par type d'erreur
{tableau_markdown(resume_erreurs, decimales=2)}

Pour protéger la confidentialité, aucun faux positif ou faux négatif individuel n'est reproduit dans ce rapport.
Les effectifs et longueurs agrégées permettent de comparer les types d'erreurs sans exposer les textes.

### 4.3 Limites de l'interprétation des erreurs
Sans annotation experte complémentaire, il est impossible de déterminer si une erreur résulte d'une frontière
sémantique ambiguë, d'un bruit d'étiquetage ou d'une limite du modèle. L'analyse qualitative doit donc s'appuyer
sur des protocoles agrégés ou sur des exemples entièrement fictifs, jamais sur la publication de témoignages.

### 4.4 Bruit d'étiquetage et artefacts de collecte
- **Textes d'enquête / recrutement** (repérage heuristique par mots-clés, cf. EDA) : {enq_c1} textes de test de classe `1` en
  contiennent, dont {enq_c1_err} sont mal classés par ce modèle. Parmi les erreurs, {fn_enq} faux négatifs et {fp_enq} faux positifs
  portent un marqueur. Les échantillons étant petits, aucune conclusion statistique n'est possible : ce repérage ne prouve ni
  n'écarte l'effet du bruit d'étiquetage.
- **Jeton `redflag`** : présent dans {part_rf_c1:.1f} % des textes de test de classe `1` et {part_rf_c0:.1f} % de ceux de classe `0`.
  Taux d'erreur du modèle : {taux_rf:.2f} % sur les {len(rf)} textes contenant `redflag`, contre {taux_sans:.2f} % sur les
  {len(sans_rf)} autres. Il y a {fn_rf} faux négatifs et {fp_rf} faux positifs contenant `redflag`.
- **Ablation (TF-IDF x régression logistique sans le jeton `redflag`, vectoriseur ré-ajusté sur le train)** :
  accuracy {acc_abl:.4f} (référence avec le jeton : {ref['Accuracy']:.4f}), F1 macro {f1_abl:.4f}
  (référence : {ref['F1 (macro)']:.4f}), soit {acc_abl - ref['Accuracy']:+.4f} d'accuracy et {f1_abl - ref['F1 (macro)']:+.4f} de F1 macro.
  Le retrait du jeton change le F1 macro de {f1_abl - ref['F1 (macro)']:+.4f} : le modèle l'utilise donc, mais il n'explique qu'une
  petite part de sa performance. Cette mesure vaut pour ce modèle et ce split uniquement. Elle ne modifie pas le tableau principal.

## 5. Limites méthodologiques
1. **Un seul split 80/20** : pas de validation croisée ni d'intervalle de confiance ; les écarts faibles ne sont pas significatifs.
2. **Pas d'optimisation d'hyperparamètres** : valeurs imposées ou par défaut (`k=5`, `max_iter=1000`, `max_features=20000`,
   `epochs=10` pour Word2Vec). Les classements peuvent évoluer avec un réglage.
3. **Word2Vec entraîné sur ~22 000 textes** : corpus de taille modeste ; des vecteurs pré-entraînés sur un grand corpus
   pourraient changer la comparaison avec TF-IDF. La moyenne des vecteurs ignore l'ordre des mots.
4. **Corpus déjà pré-nettoyé en amont** (minuscules, ponctuation retirée, apostrophes supprimées) : certaines contractions et
   mots collés (`sadi`, `lonelyi`) n'ont pas pu être restaurés et polluent le vocabulaire.
5. **Étiquettes issues de la provenance des publications** (forum de détresse ou non) et non d'une annotation experte : le
   modèle peut apprendre des marqueurs de source (style, longueur, jeton `redflag`, thèmes) plutôt qu'une « détresse » au sens
   clinique. Les scores élevés ne démontrent donc pas une capacité à évaluer l'état d'une personne.
6. **Résidus HTML supprimés** (`br`, `amp`, `nbsp`) : presque exclusivement présents en classe `0`, ils auraient constitué un
   raccourci artificiel. `redflag` a été conservé (choix documenté) et son effet est mesuré en 4.4.
7. **Usage** : étude expérimentale de classification de textes. Aucun diagnostic, profilage individuel ni conseil médical
   automatisé ne doit en être tiré.
"""
    ecrire_rapport("05_analyse_resultats.md", rapport)
    log.info("Rapport écrit : outputs/reports/05_analyse_resultats.md")
    log.info("Étape 05 terminée.")


if __name__ == "__main__":
    main()
