"""Section Streamlit P10 — lecture exclusive de résultats agrégés."""

from __future__ import annotations

import json
from math import floor, log10
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
FIGURES = ROOT / "outputs" / "figures"
SUMMARY_PATH = REPORTS / "p10_comparison_summary.csv"
CLASS_METRICS_PATH = REPORTS / "p10_class_metrics.csv"
STATUS_PATH = REPORTS / "p10_status_summary.csv"
CONFUSION_PATH = REPORTS / "p10_confusion_matrices.csv"
PAIRED_PATH = REPORTS / "p10_paired_comparison.csv"
REPRODUCIBILITY_PATH = REPORTS / "p10_reproducibility.json"
METRICS_FIGURE = FIGURES / "p10_metrics_comparison.png"
CONFUSION_FIGURE = FIGURES / "p10_confusion_matrices.png"
LATENCY_FIGURE = FIGURES / "p10_latency_comparison.png"

REQUIRED_PATHS = (
    SUMMARY_PATH,
    CLASS_METRICS_PATH,
    STATUS_PATH,
    CONFUSION_PATH,
    PAIRED_PATH,
    REPRODUCIBILITY_PATH,
    METRICS_FIGURE,
    CONFUSION_FIGURE,
    LATENCY_FIGURE,
)


class P10DisplayError(RuntimeError):
    """Rapport agrégé P10 absent ou incohérent."""


def _load_results() -> dict[str, object]:
    missing = [path.name for path in REQUIRED_PATHS if not path.is_file()]
    if missing:
        raise P10DisplayError("Résultats P10 absents : " + ", ".join(missing))
    try:
        summary = pd.read_csv(SUMMARY_PATH)
        class_metrics = pd.read_csv(CLASS_METRICS_PATH)
        status = pd.read_csv(STATUS_PATH)
        confusion = pd.read_csv(CONFUSION_PATH)
        paired = pd.read_csv(PAIRED_PATH)
        reproducibility = json.loads(REPRODUCIBILITY_PATH.read_text(encoding="utf-8"))
    except Exception:
        raise P10DisplayError("Les résultats agrégés P10 sont illisibles.") from None
    if len(summary) != 3 or len(paired) != 1 or int(reproducibility.get("sample_size", 0)) != 100:
        raise P10DisplayError("Les résultats agrégés P10 sont incomplets.")
    forbidden = {
        column
        for frame in (summary, class_metrics, status, confusion, paired)
        for column in frame.columns
        if any(token in column.casefold() for token in ("text", "prompt", "id_origine"))
    }
    if forbidden:
        raise P10DisplayError("Un rapport P10 contient une colonne interdite.")
    return {
        "summary": summary,
        "class_metrics": class_metrics,
        "status": status,
        "confusion": confusion,
        "paired": paired,
        "reproducibility": reproducibility,
    }


def _percentage(value: float) -> str:
    return f"{value * 100:.1f} %"


def _scientific_notation(value: float) -> str:
    if value == 0:
        return "0"
    exponent = floor(log10(abs(value)))
    mantissa = value / (10**exponent)
    superscript = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa:.2f}".replace(".", ",") + f" × 10{superscript}"


def render_p10_comparison() -> None:
    st.markdown("### Comparaison Text Mining et LLM")
    st.markdown(
        '<div class="wta-note"><strong>Question expérimentale :</strong> concordance avec les labels du corpus sur les mêmes 100 textes. '
        'Convention opérationnelle du projet : 0 = Positif, 1 = Négatif. Elle ne constitue ni une définition clinique vérifiée ni un diagnostic.</div>',
        unsafe_allow_html=True,
    )
    try:
        results = _load_results()
    except P10DisplayError as exc:
        st.info(str(exc))
        st.caption("L'onglet ne lance aucune génération. Exécutez d'abord le protocole P10 en ligne de commande.")
        return

    summary = results["summary"]
    class_metrics = results["class_metrics"]
    status = results["status"]
    paired = results["paired"].iloc[0]
    reproducibility = results["reproducibility"]
    common = summary[summary["scope"] == "common_sample_100"].set_index("system")
    classic = common.loc["TF-IDF + régression logistique"]
    qwen = common.loc["Qwen3 1.7B"]
    historical = summary[summary["scope"] == "historical_test_5594"].iloc[0]
    status_lookup = status.set_index("status")["count"].to_dict()

    st.markdown("#### Protocole réellement exécuté")
    protocol = st.columns(5)
    protocol[0].metric("Échantillon commun", "100 textes")
    protocol[1].metric("Stratification (Positifs / Négatifs)", "51 / 49")
    protocol[2].metric("Random state", int(reproducibility["sample_random_state"]))
    protocol[3].metric("Générations Qwen", int(reproducibility["generation_attempts"]))
    protocol[4].metric("Textes tronqués", int(reproducibility["texts_truncated"]))
    st.caption(
        "Même jeu de test historique · aucun réentraînement · une tentative Qwen par document · température 0.3 · aucun retry · traitement local."
    )

    st.markdown("#### Résultats sur les mêmes 100 textes")
    cards = st.columns(6)
    cards[0].metric("Accuracy classique", _percentage(float(classic["accuracy"])))
    cards[1].metric("Accuracy Qwen", _percentage(float(qwen["accuracy"])))
    cards[2].metric("F1 macro classique", f"{float(classic['f1_macro']):.3f}")
    cards[3].metric("F1 macro Qwen", f"{float(qwen['f1_macro']):.3f}")
    cards[4].metric("Sorties Qwen valides", f"{int(qwen['n_valid'])} / 100")
    mcnemar_p = float(paired["mcnemar_exact_pvalue"])
    cards[5].metric("McNemar exact", _scientific_notation(mcnemar_p))

    st.image(str(METRICS_FIGURE), caption="Comparaison agrégée sur l'échantillon commun", width="stretch")
    display = common.reset_index()[
        ["system", "n_reference", "accuracy", "precision_macro", "recall_macro", "f1_macro"]
    ].rename(
        columns={
            "system": "Système",
            "n_reference": "N",
            "accuracy": "Accuracy",
            "precision_macro": "Précision macro",
            "recall_macro": "Rappel macro",
            "f1_macro": "F1 macro",
        }
    )
    st.dataframe(display.style.format({column: "{:.4f}" for column in display.columns[2:]}), width="stretch", hide_index=True)

    st.markdown("#### Matrices de confusion et couverture")
    st.image(str(CONFUSION_FIGURE), caption="L'axe vertical représente la classe réelle", width="stretch")
    status_cards = st.columns(4)
    status_cards[0].metric("JSON valides", int(status_lookup.get("valid", 0)))
    status_cards[1].metric("Sorties invalides", int(status_lookup.get("invalid_output", 0)))
    status_cards[2].metric("Erreurs techniques", int(status_lookup.get("technical_error", 0)))
    status_cards[3].metric("Rejets de contexte", int(status_lookup.get("context_error", 0)))
    st.caption("Toutes les sorties invalides ou erreurs restent dans le dénominateur principal de 100.")

    class_display = class_metrics.rename(
        columns={
            "system": "Système",
            "label": "Classe",
            "label_name": "Label",
            "support": "Support",
            "precision": "Précision",
            "recall": "Rappel",
            "f1": "F1",
        }
    )
    st.dataframe(
        class_display.style.format({"Précision": "{:.4f}", "Rappel": "{:.4f}", "F1": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Temps d'inférence local")
    latency_cards = st.columns(5)
    latency_cards[0].metric("Médiane classique", f"{float(classic['median_latency_seconds']) * 1000:.3f} ms")
    latency_cards[1].metric("Total classique", f"{float(classic['total_latency_seconds']):.3f} s")
    latency_cards[2].metric("Médiane Qwen", f"{float(qwen['median_latency_seconds']):.3f} s")
    latency_cards[3].metric("Total Qwen", f"{float(qwen['total_latency_seconds']):.2f} s")
    latency_cards[4].metric("Premier appel Qwen", f"{float(reproducibility['first_llm_latency_seconds']):.2f} s")
    st.image(str(LATENCY_FIGURE), caption="Échelle logarithmique ; architectures et coûts de chargement différents", width="stretch")
    st.caption(
        f"Chargement des artefacts classiques : {float(reproducibility['classifier_load_seconds']):.3f} s. "
        f"Première inférence classique : {float(reproducibility['first_classic_latency_seconds']):.3f} s ; "
        f"médiane classique après initialisation : {float(reproducibility['warm_classic_median_seconds']) * 1000:.3f} ms."
    )

    st.markdown("#### Résultats historiques séparés")
    historical_cols = st.columns(4)
    historical_cols[0].metric("Jeu de test historique", f"{int(historical['n_reference']):,}".replace(",", " "))
    historical_cols[1].metric("Accuracy historique", _percentage(float(historical["accuracy"])))
    historical_cols[2].metric("F1 macro historique", f"{float(historical['f1_macro']):.4f}")
    historical_cols[3].metric("Échantillon P10", "100 textes")
    st.warning(
        "Les résultats historiques sur 5 594 textes et la comparaison P10 sur 100 textes ont des dénominateurs différents. Ils ne doivent pas être confondus."
    )

    st.markdown("#### Lecture scientifique provisoire")
    accuracy_gap = (float(classic["accuracy"]) - float(qwen["accuracy"])) * 100
    st.markdown(
        f"- Sur cet échantillon figé, le classifieur classique obtient **{accuracy_gap:.1f} points d'accuracy** de plus.\n"
        f"- Les deux systèmes réussissent ensemble {int(paired['both_correct'])} textes ; le classique seul en réussit {int(paired['classic_only_correct'])}, Qwen seul {int(paired['qwen_only_correct'])}.\n"
        "- Qwen présente ici un rappel plus faible pour la classe Négatif ; cette observation porte uniquement sur 49 textes de cette classe.\n"
        "- Le test de McNemar indique un déséquilibre des désaccords sur cet échantillon, sans démontrer une supériorité générale hors de ce corpus et de ce prompt."
    )

    with st.expander("Limites et reproductibilité"):
        st.markdown(
            f"""
- Empreinte de l'échantillon : `{reproducibility['sample_ordered_fingerprint_sha256']}`.
- Provenance, annotation et définition officielle des labels incomplètement documentées.
- Définition du prompt opérationnelle au projet, non officielle et non clinique.
- Un seul échantillon de 100 textes et une seule tentative Qwen par texte.
- Température 0.3 ; une exécution locale peut varier selon Ollama, le modèle et le matériel.
- Les temps décrivent cette machine et ne constituent pas un benchmark général.
- Aucune saisie, aucun texte du corpus et aucune prédiction individuelle ne sont chargés par cet onglet.
            """
        )
