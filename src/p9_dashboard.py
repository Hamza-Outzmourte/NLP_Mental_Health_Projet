"""Dashboard Streamlit P9 calculé exclusivement depuis les événements SQLite."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from p9_analytics import (
    AnalyticsError,
    AnalyticsFilters,
    FEATURES,
    THEMES,
    compute_metrics,
    daily_counts,
    database_path,
    load_events,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = PROJECT_ROOT / "rag" / "educational_resources.fr.json"
NAVY = "#15354d"
GREEN = "#1f8067"
BLUE = "#39799b"
RED = "#b64a55"
GRAY = "#9aabb7"

FEATURE_LABELS = {
    "classification": "Classification",
    "assistant": "Assistant IA",
    "rag_search": "Recherche RAG",
    "agent": "Agent LLM",
}
THEME_LABELS = {
    "sommeil": "Sommeil",
    "organisation": "Organisation",
    "stress": "Stress",
    "activite": "Activité",
}
OUTCOME_LABELS = {
    "success": "Tâche autorisée réussie",
    "security_block": "Blocage de sécurité correct",
    "validation_refusal": "Refus de validation",
    "functional_no_result": "Aucun résultat pertinent",
    "technical_error": "Erreur technique",
}
TOOL_LABELS = {
    "search_educational_resources": "Recherche de ressources",
    "get_educational_resource": "Consultation d'une ressource",
}
PAGE_ORDER = (
    "Vue d'ensemble",
    "Corpus & NLP",
    "Text Mining",
    "Assistant IA",
    "RAG documentaire",
    "Agent LLM",
    "Web Analytics",
)


def _resource_titles() -> Mapping[str, str]:
    try:
        payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        return {
            resource["id"]: resource["title"]
            for resource in payload.get("resources", [])
            if isinstance(resource, dict) and "id" in resource and "title" in resource
        }
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}


def _format_integer(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _format_seconds(value: float | None) -> str:
    return "N/D" if value is None else f"{value:.2f} s"


def _format_percentage(value: float | None) -> str:
    return "N/D" if value is None else f"{value:.1f} %"


def _format_rating(value: float | None) -> str:
    return "N/D" if value is None else f"{value:.2f} / 5"


def _horizontal_bar(
    labels: list[str],
    values: list[int],
    *,
    title: str,
    color: str = GREEN,
    height: float = 4.0,
) -> None:
    if not values or sum(values) == 0:
        st.info("Aucune donnée disponible pour ce graphique sur la période sélectionnée.")
        return
    figure, axis = plt.subplots(figsize=(9.6, height))
    positions = range(len(labels))
    bars = axis.barh(list(positions), values, color=color, height=0.58)
    axis.set_yticks(list(positions), labels=labels)
    axis.invert_yaxis()
    axis.set_title(title, loc="left", color=NAVY, fontweight="bold", pad=12)
    axis.grid(axis="x", alpha=0.16)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    maximum = max(values) if values else 1
    axis.set_xlim(0, maximum * 1.18 if maximum else 1)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_width() + maximum * 0.02,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
            color=NAVY,
            fontweight="bold",
        )
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def _empty_state(origin_label: str) -> None:
    st.info(
        f"Aucun événement {origin_label.lower()} ne correspond aux filtres. "
        "Le dashboard n'affiche aucun chiffre de remplacement."
    )


def _filters() -> tuple[AnalyticsFilters, str, str]:
    controls = st.columns([1.25, 1.15, 1.35, 0.55])
    requested_origin = st.query_params.get("analytics_origin", "observed")
    requested_period = st.query_params.get("analytics_period", "14")
    origin_label = controls[0].selectbox(
        "Provenance",
        ("Collecte réelle", "Données synthétiques"),
        index=1 if requested_origin == "synthetic" else 0,
        key="analytics_origin_filter",
    )
    periods = ("7 derniers jours", "14 derniers jours", "30 derniers jours", "Toute la période", "Personnalisée")
    period_defaults = {"7": 0, "14": 1, "30": 2, "all": 3}
    period = controls[1].selectbox(
        "Période",
        periods,
        index=period_defaults.get(requested_period, 1),
        key="analytics_period_filter",
    )
    mode_label = controls[2].selectbox(
        "Mode d'exécution",
        ("Tous les modes", "Ollama réel", "Simulation de développement"),
        key="analytics_mode_filter",
    )
    if controls[3].button("Actualiser", type="primary", width="stretch"):
        st.rerun()

    today = datetime.now(timezone.utc).date()
    start: date | None
    end: date | None = today
    if period == "7 derniers jours":
        start = today - timedelta(days=6)
    elif period == "14 derniers jours":
        start = today - timedelta(days=13)
    elif period == "30 derniers jours":
        start = today - timedelta(days=29)
    elif period == "Toute la période":
        start, end = None, None
    else:
        dates = st.date_input(
            "Intervalle UTC inclusif",
            value=(today - timedelta(days=13), today),
            max_value=today,
            key="analytics_custom_dates",
        )
        if isinstance(dates, tuple) and len(dates) == 2:
            start, end = dates
        else:
            start, end = today, today

    origin = "observed" if origin_label == "Collecte réelle" else "synthetic"
    mode = {
        "Tous les modes": None,
        "Ollama réel": "real",
        "Simulation de développement": "simulation",
    }[mode_label]
    return AnalyticsFilters(start, end, origin, mode), origin_label, mode_label


def _general_tab(frame: pd.DataFrame) -> None:
    metrics = compute_metrics(frame)
    cards = st.columns(5)
    cards[0].metric("Pages vues", _format_integer(metrics.page_views))
    cards[1].metric("Sessions", _format_integer(metrics.sessions))
    cards[2].metric("Interactions", _format_integer(metrics.interactions))
    cards[3].metric("Temps médian", _format_seconds(metrics.median_latency_seconds))
    cards[4].metric("Taux d'erreur", _format_percentage(metrics.error_rate))

    st.markdown("### Évolution quotidienne")
    evolution = daily_counts(frame)
    if evolution.empty:
        st.info("Aucune évolution quotidienne disponible.")
    else:
        st.line_chart(
            evolution.set_index("Date"),
            color=(GREEN, BLUE),
            height=340,
        )

    left, right = st.columns(2)
    with left:
        page_counts = (
            frame.loc[frame["event_name"] == "page_view", "page"]
            .value_counts()
            .reindex(PAGE_ORDER, fill_value=0)
        )
        _horizontal_bar(
            list(page_counts.index),
            [int(value) for value in page_counts.values],
            title="Pages les plus consultées",
            color=BLUE,
            height=4.7,
        )
    with right:
        feature_counts = (
            frame.loc[frame["event_name"] == "feature_run", "feature"]
            .value_counts()
            .reindex(tuple(FEATURE_LABELS), fill_value=0)
        )
        _horizontal_bar(
            [FEATURE_LABELS[key] for key in feature_counts.index],
            [int(value) for value in feature_counts.values],
            title="Fonctionnalités utilisées",
            height=3.4,
        )

    st.caption(
        "Temps de réponse général : durée bout en bout autour des services de classification, assistant, RAG et agent. "
        "Le calcul inclut les succès, les blocages de sécurité et les absences fonctionnelles de résultat disposant d'une durée ; "
        "les refus de validation et les erreurs techniques sont exclus."
    )


def _resources_tab(frame: pd.DataFrame) -> None:
    metrics = compute_metrics(frame)
    resource_rows = frame[frame["event_name"] == "resource_view"]
    theme_rows = frame[
        (frame["event_name"] == "feature_run")
        & frame["feature"].isin({"rag_search", "agent"})
        & frame["theme"].notna()
        & frame["outcome"].isin({"success", "functional_no_result"})
    ]
    titles = _resource_titles()
    resource_counts = resource_rows["resource_id"].value_counts()
    top_resource = titles.get(str(resource_counts.index[0]), str(resource_counts.index[0])) if not resource_counts.empty else "N/D"

    cards = st.columns(4)
    cards[0].metric("Recherches RAG", _format_integer(metrics.searches))
    cards[1].metric("Consultations explicites", _format_integer(metrics.resource_views))
    cards[2].metric("Thèmes observés", int(theme_rows["theme"].nunique()))
    cards[3].metric("Ressource en tête", top_resource)

    left, right = st.columns([0.9, 1.1])
    with left:
        theme_counts = theme_rows["theme"].value_counts().reindex(tuple(THEME_LABELS), fill_value=0)
        _horizontal_bar(
            [THEME_LABELS[key] for key in theme_counts.index],
            [int(value) for value in theme_counts.values],
            title="Popularité des quatre thèmes",
            color=GREEN,
            height=3.6,
        )
        st.caption(
            "La popularité compte une fois chaque interaction RAG ou agent ayant produit un thème contrôlé. "
            "Les appels d'outils ne sont pas recomptés."
        )
    with right:
        labels = [titles.get(str(resource_id), str(resource_id)) for resource_id in resource_counts.index]
        _horizontal_bar(
            labels,
            [int(value) for value in resource_counts.values],
            title="Ressources explicitement consultées",
            color=BLUE,
            height=4.6,
        )
        st.caption(
            "Une consultation correspond au bouton explicite de l'application. Le clic ultérieur sur le site externe n'est pas mesuré."
        )


def _agent_tab(frame: pd.DataFrame) -> None:
    metrics = compute_metrics(frame)
    cards = st.columns(6)
    cards[0].metric("Lancements", _format_integer(metrics.agent_runs))
    cards[1].metric("Réussite autorisée", _format_percentage(metrics.authorized_agent_success_rate))
    cards[2].metric("Blocages corrects", _format_integer(metrics.security_blocks))
    cards[3].metric("Appels d'outils", _format_integer(metrics.tool_calls))
    cards[4].metric("Latence médiane", _format_seconds(metrics.agent_median_latency_seconds))
    cards[5].metric("Satisfaction", _format_rating(metrics.satisfaction_mean))

    agent_runs = frame[(frame["event_name"] == "feature_run") & (frame["feature"] == "agent")]
    tool_rows = frame[frame["event_name"] == "tool_call"]
    feedback = frame[frame["event_name"] == "feedback"]

    left, right = st.columns(2)
    with left:
        outcomes = agent_runs["outcome"].value_counts().reindex(tuple(OUTCOME_LABELS), fill_value=0)
        _horizontal_bar(
            [OUTCOME_LABELS[key] for key in outcomes.index],
            [int(value) for value in outcomes.values],
            title="Résultats des exécutions de l'agent",
            color=GREEN,
            height=4.0,
        )
    with right:
        tools = tool_rows["tool_name"].value_counts().reindex(tuple(TOOL_LABELS), fill_value=0)
        _horizontal_bar(
            [TOOL_LABELS[key] for key in tools.index],
            [int(value) for value in tools.values],
            title="Répartition des deux outils locaux",
            color=BLUE,
            height=2.8,
        )
        st.caption(
            "La trace fournit uniquement une classe de durée par outil. Aucune durée individuelle précise d'appel d'outil n'est inventée."
        )

    rating_counts = feedback["rating"].dropna().astype(int).value_counts().reindex(range(1, 6), fill_value=0)
    st.markdown("### Distribution de la satisfaction")
    if int(rating_counts.sum()) == 0:
        st.info("Aucune évaluation utilisateur sur la période. Satisfaction : N/D.")
    else:
        chart = pd.DataFrame(
            {"Note": [f"{rating} / 5" for rating in rating_counts.index], "Évaluations": rating_counts.values}
        ).set_index("Note")
        st.bar_chart(chart, color=GREEN, height=300)

    details = st.columns(4)
    details[0].metric("Tâches autorisées", metrics.authorized_agent_runs)
    details[1].metric("Réussites autorisées", metrics.authorized_agent_successes)
    details[2].metric("Aucun résultat", metrics.no_results)
    details[3].metric("Refus de validation", metrics.validation_refusals)
    st.caption(
        "Taux de réussite des tâches autorisées = succès / (succès + absence de résultat pertinent + erreur technique). "
        "Les blocages de sécurité corrects et les refus de validation sont exclus du numérateur et du dénominateur. "
        "Latences agent : tâches autorisées terminées avec succès ou sans résultat pertinent ; blocages, refus et erreurs exclus."
    )


def render_analytics_dashboard(mode: str) -> None:
    del mode
    st.markdown(
        '<section class="wta-hero"><div class="wta-kicker">P9 · Collecte, indicateurs et visualisation</div>'
        '<h1>Web Analytics</h1><p>Usage local et minimisé de l’application : navigation, fonctionnalités, ressources, agent et satisfaction. '
        'Les statistiques du corpus restent séparées.</p></section>',
        unsafe_allow_html=True,
    )
    filters, origin_label, mode_label = _filters()
    badge_class = "wta-source-observed" if filters.origin == "observed" else "wta-source-synthetic"
    st.markdown(
        f'<div class="wta-source {badge_class}"><strong>{origin_label}</strong> · {mode_label} · '
        'rétention maximale 30 jours</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Un identifiant aléatoire temporaire sert uniquement au comptage des sessions. Il ne constitue pas une garantie d'anonymisation complète. "
        "Aucun texte, prompt, réponse, IP, embedding ou classe prédite individuelle n'est stocké."
    )

    try:
        frame = load_events(filters)
    except AnalyticsError:
        st.warning(
            "La base Analytics locale est momentanément indisponible. Les fonctions NLP et LLM restent utilisables normalement."
        )
        return

    if frame.empty:
        _empty_state(origin_label)
    elif not (frame["event_name"] == "feature_run").any():
        st.info(
            "La navigation est collectée, mais aucune interaction fonctionnelle ne correspond encore aux filtres. "
            "Les KPI concernés restent à zéro ou N/D."
        )

    tabs = st.tabs(("Vue générale", "Ressources & thématiques", "Agent LLM & satisfaction"))
    with tabs[0]:
        _general_tab(frame)
    with tabs[1]:
        _resources_tab(frame)
    with tabs[2]:
        _agent_tab(frame)

    with st.expander("Formules, périmètre et stockage"):
        st.markdown(
            """
- **Pages vues** = nombre d'événements `page_view` dédupliqués.
- **Sessions** = nombre d'identifiants distincts portés uniquement par `session_start`.
- **Interactions** = nombre de `feature_run`.
- **Taux d'erreur** = erreurs techniques / interactions × 100.
- **Popularité d'un thème** = interactions RAG ou agent thématisées, sans recompter les outils.
- **Réussite autorisée de l'agent** = succès / (succès + aucun résultat pertinent + erreurs techniques) × 100.
- **Satisfaction** = moyenne des évaluations discrètes de 1 à 5 ; `N/D` en leur absence.
- **Durées** = temps bout en bout arrondi à 100 ms autour des appels de service. Les outils ne fournissent que des classes de durée.

La base SQLite reste locale : `{database}`. Les données synthétiques et observées sont filtrées séparément.
            """.format(database=database_path())
        )
