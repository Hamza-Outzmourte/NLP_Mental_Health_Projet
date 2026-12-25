"""Interface Streamlit de soutenance — sept pages P8."""

from __future__ import annotations

import time
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from p8_content import (
    AGENT_SUGGESTIONS,
    ASSISTANT_SUGGESTIONS,
    BEST_MODEL,
    CLASSIFICATION_DEMO_TEXTS,
    CLUSTERING_RESULTS,
    CORPUS_STATS,
    EXPERIMENTAL_NOTICES,
    LABEL_NOTICE,
    LABELS,
    P5_PROMPT_COMPARISON,
    PREPROCESSING_STEPS,
    RAG_SUGGESTIONS,
    REPRESENTATIONS,
    SIMILARITY_RESULTS,
    WORD2VEC_STATS,
)
from p8_services import (
    MODE_REAL,
    MODE_SIMULATION,
    AgentInteractionResult,
    OllamaHealth,
    P8ServiceError,
    RAGInteractionResult,
    answer_p5,
    available_figures,
    classify_experimental_text,
    create_p5_assistant,
    load_aggregate_metrics,
    load_confusion_matrices,
    load_experimental_results,
    normalize_free_text,
    run_p6_query,
    run_p7_task,
    safe_agent_steps,
)
from p9_analytics import (
    AnalyticsEvent,
    new_uid,
    outcome_from_code,
    rounded_duration_ms,
    safe_record_event,
    safe_status_code,
    utc_now,
)
from p9_dashboard import render_analytics_dashboard
from p10_page import render_p10_comparison


NAVIGATION = (
    "Vue d'ensemble",
    "Corpus & NLP",
    "Text Mining",
    "Assistant IA",
    "RAG documentaire",
    "Agent LLM",
    "Web Analytics",
)


def inject_global_style() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light only;
            --wta-navy: #15354d;
            --wta-navy-2: #24516d;
            --wta-green: #1f8067;
            --wta-green-dark: #11624d;
            --wta-green-soft: #e7f5f0;
            --wta-red: #b64a55;
            --wta-red-soft: #fbecee;
            --wta-blue-soft: #edf4f8;
            --wta-surface: #ffffff;
            --wta-bg: #f7f9fc;
            --wta-border: #d7e1e9;
            --wta-text: #172c3b;
            --wta-muted: #5e7180;
        }
        .stApp { background: var(--wta-bg); color: var(--wta-text); }
        .block-container { max-width: 1460px; padding: 1.7rem 2.4rem 3rem; }
        [data-testid="stSidebar"] { background: #15354d; }
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] label p,
        [data-testid="stSidebar"] details summary p {
            color: #edf5f8 !important;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
            color: #cedce5 !important;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] * {
            color: #173247 !important;
        }
        .wta-sidebar-status {
            padding: .75rem .85rem; border-radius: 9px; margin: .35rem 0 .6rem;
            font-weight: 750; line-height: 1.35;
        }
        .wta-sidebar-ready { background: #dff3eb; color: #0d5d49; border: 1px solid #a9d7c7; }
        .wta-sidebar-warning { background: #fff1cb; color: #6d4700; border: 1px solid #e6cc80; }
        .wta-sidebar-error { background: #f9e6e9; color: #8a3440; border: 1px solid #e8b8bf; }
        [data-testid="stSidebar"] details [data-testid="stMarkdownContainer"] p {
            color: #dce8ef !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 8px; padding: .18rem .35rem;
        }
        .wta-hero {
            padding: 1.3rem 1.75rem; border-radius: 16px; color: #fff;
            background: linear-gradient(128deg, #15354d 0%, #24516d 66%, #1f8067 100%);
            box-shadow: 0 10px 24px rgba(21, 53, 77, .14); margin-bottom: .9rem;
        }
        .wta-hero h1 { color: #fff; margin: .05rem 0 .35rem; font-size: clamp(1.85rem, 2.7vw, 2.45rem); }
        .wta-hero p { color: #e7f0f5; margin: 0; max-width: 1000px; font-size: .98rem; line-height: 1.45; }
        .wta-kicker { color: #a8e3cf; font-size: .76rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }
        .wta-card {
            height: 100%; padding: 1rem 1.1rem; background: var(--wta-surface);
            border: 1px solid var(--wta-border); border-radius: 14px;
            box-shadow: 0 5px 15px rgba(21, 53, 77, .055);
        }
        .wta-card h3 { color: var(--wta-navy); font-size: 1rem; margin: 0 0 .35rem; }
        .wta-card p { color: var(--wta-muted); margin: 0; font-size: .92rem; line-height: 1.45; }
        .wta-flow {
            padding: .75rem .8rem; text-align: center; background: #fff; color: var(--wta-navy);
            border: 1px solid var(--wta-border); border-radius: 11px; font-weight: 700; font-size: .88rem;
        }
        .wta-section { margin: 1.5rem 0 .7rem; color: var(--wta-navy); }
        .wta-note { padding: .9rem 1rem; border-radius: 11px; background: var(--wta-blue-soft); border: 1px solid #d5e3ec; color: #304f64; }
        .wta-label-positive { padding: 1.1rem; border-radius: 14px; background: var(--wta-green-soft); border: 1px solid #afdccc; color: var(--wta-green-dark); }
        .wta-label-negative { padding: 1.1rem; border-radius: 14px; background: var(--wta-red-soft); border: 1px solid #edc4c9; color: #8f3540; }
        .wta-label-positive h2, .wta-label-negative h2 { margin: 0; color: inherit; }
        .wta-timeline { position: relative; margin-left: .35rem; }
        .wta-step {
            padding: .78rem .95rem; margin: .42rem 0; background: #fff;
            border: 1px solid var(--wta-border); border-left: 5px solid var(--wta-green);
            border-radius: 0 11px 11px 0; color: var(--wta-text);
        }
        .wta-step strong { color: var(--wta-navy); }
        .wta-chip { display: inline-block; padding: .22rem .55rem; margin: .12rem; border-radius: 999px; background: var(--wta-blue-soft); color: var(--wta-navy); font-size: .78rem; font-weight: 700; }
        .wta-dev { padding: .55rem .75rem; background: #fff0c7; color: #6d4700; border: 1px solid #e6cc80; border-radius: 9px; font-weight: 700; }
        .wta-source { padding: .72rem .9rem; margin: .25rem 0 .45rem; border-radius: 10px; font-size: .92rem; }
        .wta-source-observed { background: var(--wta-green-soft); color: var(--wta-green-dark); border: 1px solid #afdccc; }
        .wta-source-synthetic { background: #fff1cb; color: #6d4700; border: 1px solid #e6cc80; }
        div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--wta-border); padding: .75rem .9rem; border-radius: 13px; box-shadow: 0 4px 12px rgba(21, 53, 77, .045); }
        div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: var(--wta-text); }
        [data-testid="stDataFrame"], [data-testid="stTable"] { background: #fff; border-radius: 10px; }
        .stButton > button, .stFormSubmitButton > button { border-radius: 9px; font-weight: 700; min-height: 2.55rem; }
        [data-baseweb="input"] > div, [data-baseweb="textarea"] > div, [data-baseweb="select"] > div { background: #fff !important; color: var(--wta-text) !important; }
        @media (max-width: 900px) { .block-container { padding: 1.1rem .9rem 2rem; } .wta-hero { padding: 1.35rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _hero(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<section class="wta-hero"><div class="wta-kicker">{kicker}</div><h1>{title}</h1><p>{description}</p></section>',
        unsafe_allow_html=True,
    )


def _cards(items: list[tuple[str, str]], columns: int = 3) -> None:
    cols = st.columns(columns)
    for index, (title, text) in enumerate(items):
        with cols[index % columns]:
            st.markdown(
                f'<div class="wta-card"><h3>{title}</h3><p>{text}</p></div>',
                unsafe_allow_html=True,
            )


def _drop_state(*keys: str) -> None:
    for key in keys:
        st.session_state.pop(key, None)


def _backend_badge(mode: str) -> None:
    if mode == MODE_SIMULATION:
        st.markdown('<div class="wta-dev">Mode développement — réponses simulées explicitement</div>', unsafe_allow_html=True)
    else:
        st.caption("Exécution locale réelle · Ollama · Qwen3 1.7B")


def _llm_disabled(mode: str, health: OllamaHealth) -> bool:
    return mode == MODE_REAL and not health.ready


def _show_llm_unavailable() -> None:
    st.warning(
        "Ollama local n'est pas prêt. Démarrez le serveur dans un terminal ; aucune simulation ne sera activée automatiquement."
    )
    st.code('"$HOME/.local/share/wellbeing-text-analytics/ollama/serve"', language="bash")


def _friendly_error(error: P8ServiceError) -> None:
    st.error(str(error))
    st.caption(f"Code technique contrôlé : {error.code}")


def _record_feature_run(
    feature: str,
    mode: str,
    code: str,
    duration_seconds: float,
    *,
    theme: str | None = None,
) -> dict[str, str]:
    """Projette un résultat métier vers des métadonnées Analytics minimales."""

    interaction_id = new_uid()
    safe_record_event(
        AnalyticsEvent(
            event_uid=f"{interaction_id}:run",
            occurred_at=utc_now(),
            origin="observed",
            event_name="feature_run",
            interaction_id=interaction_id,
            feature=feature,
            execution_mode=mode,
            outcome=outcome_from_code(code),
            status_code=safe_status_code(code),
            theme=theme,
            duration_ms=rounded_duration_ms(duration_seconds),
        )
    )
    return {"id": interaction_id, "feature": feature, "mode": mode}


def _record_agent_tools(interaction: dict[str, str], result: Any) -> None:
    for step in safe_agent_steps(result):
        if step["event"] != "tool_call" or not step["tool_name"]:
            continue
        status = "success" if step["status"] == "success" else "failed"
        safe_record_event(
            AnalyticsEvent(
                event_uid=f"{interaction['id']}:tool:{step['step']}",
                occurred_at=utc_now(),
                origin="observed",
                event_name="tool_call",
                interaction_id=interaction["id"],
                execution_mode=interaction["mode"],
                outcome="success" if status == "success" else "technical_error",
                status_code=safe_status_code(step["error_code"] or status),
                tool_name=step["tool_name"],
                duration_bucket=step["duration_bucket"],
            )
        )


def _feedback_widget(interaction: dict[str, str] | None, *, key_prefix: str) -> None:
    if not interaction:
        return
    interaction_id = interaction["id"]
    recorded_key = f"analytics_feedback_recorded_{interaction_id}"
    if st.session_state.get(recorded_key):
        st.success("Évaluation enregistrée localement, sans commentaire libre.")
        return
    with st.form(f"{key_prefix}_feedback_{interaction_id}"):
        rating = st.radio(
            "Évaluez cette interaction",
            (1, 2, 3, 4, 5),
            index=None,
            horizontal=True,
            key=f"{key_prefix}_rating_{interaction_id}",
        )
        submitted = st.form_submit_button("Enregistrer l'évaluation")
    if submitted:
        if rating is None:
            st.warning("Choisissez une note de 1 à 5.")
            return
        recorded = safe_record_event(
            AnalyticsEvent(
                event_uid=f"{interaction_id}:feedback",
                occurred_at=utc_now(),
                origin="observed",
                event_name="feedback",
                interaction_id=interaction_id,
                feature=interaction["feature"],
                execution_mode=interaction["mode"],
                rating=int(rating),
            )
        )
        if recorded:
            st.session_state[recorded_key] = True
            st.success("Évaluation enregistrée localement.")
        else:
            st.warning("L'évaluation n'a pas pu être enregistrée. La fonctionnalité reste disponible.")


def _resource_consultation(
    *,
    interaction: dict[str, str] | None,
    resource_id: str,
    theme: str,
    title: str,
    source_url: str,
    key_prefix: str,
) -> None:
    if not interaction:
        st.markdown(f"- [{title}]({source_url})")
        return
    state_key = f"analytics_resource_viewed_{interaction['id']}_{resource_id}"
    columns = st.columns([2.8, 1.2])
    columns[0].markdown(f"**{title}**  \n`{resource_id}`")
    if columns[1].button(
        "Consulter la ressource",
        key=f"{key_prefix}_{interaction['id']}_{resource_id}",
        width="stretch",
    ):
        recorded = safe_record_event(
            AnalyticsEvent(
                event_uid=f"{interaction['id']}:resource:{resource_id}",
                occurred_at=utc_now(),
                origin="observed",
                event_name="resource_view",
                interaction_id=interaction["id"],
                execution_mode=interaction["mode"],
                theme=theme,
                resource_id=resource_id,
            )
        )
        if recorded or st.session_state.get(state_key):
            st.session_state[state_key] = True
        else:
            st.warning("La consultation n'a pas pu être comptabilisée, mais le lien reste accessible.")
            st.session_state[state_key] = True
    if st.session_state.get(state_key):
        st.link_button(f"Ouvrir la référence externe — {title}", source_url)


def render_overview(mode: str, health: OllamaHealth) -> None:
    _hero(
        "Wellbeing Text Analytics",
        "Vue d'ensemble",
        "Une chaîne locale complète : corpus, NLP, Text Mining, assistant éducatif, recherche documentaire et agent à outils natifs.",
    )
    if mode == MODE_SIMULATION:
        _backend_badge(mode)
    status = st.columns(4)
    status[0].metric("Corpus", f"{CORPUS_STATS['rows_raw']:,}".replace(",", " ") + " textes")
    status[1].metric("Meilleur F1 macro", f"{BEST_MODEL['f1_macro']:.4f}")
    status[2].metric("Agent — réussite globale", "10 / 10")
    status[3].metric("Ollama", "Prêt" if health.ready else "À démarrer")
    st.caption("Agent corrigé : 8/8 tâches autorisées réussies et 2/2 blocages sensibles corrects.")

    st.markdown('<h2 class="wta-section">Chaîne de traitement</h2>', unsafe_allow_html=True)
    steps = st.columns(6)
    for column, label in zip(steps, ("Corpus", "NLP", "Text Mining", "Assistant", "RAG", "Agent")):
        with column:
            st.markdown(f'<div class="wta-flow">{label}</div>', unsafe_allow_html=True)

    st.markdown('<h2 class="wta-section">Fonctionnalités démontrables</h2>', unsafe_allow_html=True)
    _cards(
        [
            ("Classification textuelle", "Saisie anglaise libre, prétraitement linguistique et prédiction binaire 0/1."),
            ("Assistant éducatif", "Conversation courte en français avec réponses contrôlées et garde-fous."),
            ("Recherche documentaire", "TF-IDF local, scores, conseils et références cliquables."),
            ("Agent à outils", "Recherche ou consultation directe, étapes validées et fiche professionnelle."),
            ("Expériences LLM", "Prompts, températures, agent corrigé et comparaison P10 avec le meilleur classifieur classique."),
            ("Web Analytics", "Collecte minimisée, KPI calculés depuis SQLite et dashboard interactif P9."),
        ],
        columns=3,
    )

    st.markdown('<h2 class="wta-section">Résultats LLM réellement mesurés</h2>', unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].metric("Prompt retenu", "A")
    cols[1].metric("Température", "0.3")
    cols[2].metric("RAG réel", "4 / 4")
    cols[3].metric("Agent natif — global", "10 / 10")
    st.caption("Les 10 réussites de l'agent comprennent 8 tâches éducatives autorisées et 2 blocages sensibles corrects.")
    st.caption("P9 collecte des métadonnées d'usage minimisées ; P10 compare le classifieur classique et Qwen sur 100 textes figés.")


def render_corpus_nlp(mode: str, health: OllamaHealth) -> None:
    del mode, health
    _hero(
        "Données et préparation linguistique",
        "Corpus & NLP",
        "Source, structure, convention des labels, prétraitement et représentations vectorielles — uniquement sous forme agrégée.",
    )
    tabs = st.tabs(("Corpus", "Prétraitement", "Représentations", "Similarité"))
    with tabs[0]:
        stats = st.columns(4)
        stats[0].metric("Textes bruts", f"{CORPUS_STATS['rows_raw']:,}".replace(",", " "))
        stats[1].metric("Après prétraitement", f"{CORPUS_STATS['rows_clean']:,}".replace(",", " "))
        stats[2].metric("Langue", CORPUS_STATS["language"])
        stats[3].metric("Variables", CORPUS_STATS["columns"])
        left, right = st.columns([1.25, 1])
        with left:
            st.markdown("### Source et filiation")
            st.markdown(
                f"**{CORPUS_STATS['name']}** — [{CORPUS_STATS['source']}]({CORPUS_STATS['source_url']})  \n"
                f"Licence déclarée : {CORPUS_STATS['license']}. La provenance détaillée et la procédure d'annotation restent partiellement non documentées."
            )
            st.markdown("### Convention de classification")
            label_cols = st.columns(2)
            label_cols[0].markdown('<div class="wta-label-positive"><h2>Positif</h2>Classe 0 · 14 139 textes</div>', unsafe_allow_html=True)
            label_cols[1].markdown('<div class="wta-label-negative"><h2>Négatif</h2>Classe 1 · 13 838 textes</div>', unsafe_allow_html=True)
            st.info(LABEL_NOTICE)
        with right:
            figure, axis = plt.subplots(figsize=(7.2, 4.0))
            labels = ("Positif (0)", "Négatif (1)")
            values = (CORPUS_STATS["label_0"], CORPUS_STATS["label_1"])
            bars = axis.bar(labels, values, color=("#1f8067", "#b64a55"), width=0.62)
            axis.bar_label(bars, labels=[f"{value:,}".replace(",", " ") for value in values], padding=4)
            axis.set_ylabel("Nombre de textes")
            axis.set_title("Distribution des classes")
            axis.tick_params(axis="x", labelrotation=0)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.2)
            figure.tight_layout()
            st.pyplot(figure, width="stretch")
            plt.close(figure)
        split = st.columns(3)
        split[0].metric("Train", f"{CORPUS_STATS['train']:,}".replace(",", " "))
        split[1].metric("Test", f"{CORPUS_STATS['test']:,}".replace(",", " "))
        split[2].metric("Random state", CORPUS_STATS["random_state"])
        st.caption("Aucun témoignage ou texte individuel du corpus n'est chargé par cette page.")

    with tabs[1]:
        st.markdown("### Pipeline reproductible")
        columns = st.columns(3)
        for index, (title, text) in enumerate(PREPROCESSING_STEPS):
            with columns[index % 3]:
                st.markdown(f'<div class="wta-card"><h3>{index + 1}. {title}</h3><p>{text}</p></div>', unsafe_allow_html=True)
        st.markdown("### Pourquoi ce pipeline ?")
        st.write(
            "Le corpus est déjà partiellement nettoyé, mais conserve des résidus HTML, des URL collées et des contractions sans apostrophe. Le pipeline harmonise les textes avant d'apprendre les représentations uniquement sur le jeu d'entraînement."
        )

    with tabs[2]:
        _cards([(item["name"], item["description"]) for item in REPRESENTATIONS], columns=3)
        st.markdown("### Word2Vec appris localement")
        word_cols = st.columns(5)
        word_cols[0].metric("Architecture", WORD2VEC_STATS["architecture"])
        word_cols[1].metric("Dimensions", WORD2VEC_STATS["dimensions"])
        word_cols[2].metric("Fenêtre", WORD2VEC_STATS["window"])
        word_cols[3].metric("Vocabulaire", f"{WORD2VEC_STATS['vocabulary']:,}".replace(",", " "))
        word_cols[4].metric("Couverture test", f"{WORD2VEC_STATS['test_coverage']:.2f} %")
        figures = available_figures()["Similarité textuelle"]
        if figures[0].is_file():
            st.image(str(figures[0]), caption="Comparaison agrégée TF-IDF et Word2Vec", width="stretch")
        st.warning("Word2Vec capture des cooccurrences du corpus. Ses voisins ne sont pas nécessairement des synonymes et peuvent refléter du bruit lexical.")

    with tabs[3]:
        cols = st.columns(4)
        cols[0].metric("Top-1 TF-IDF", f"{SIMILARITY_RESULTS['tfidf_top1']:.4f}")
        cols[1].metric("Top-1 Word2Vec", f"{SIMILARITY_RESULTS['word2vec_top1']:.4f}")
        cols[2].metric("Accord top-1", f"{SIMILARITY_RESULTS['top1_agreement']:.1f} %")
        cols[3].metric("Jaccard@5", f"{SIMILARITY_RESULTS['jaccard_5']:.4f}")
        st.write(
            "TF-IDF favorise le recouvrement lexical. Word2Vec peut rapprocher des formulations différentes, mais la moyenne des vecteurs perd l'ordre des mots et atténue les négations."
        )
        figure = available_figures()["Similarité textuelle"][1]
        if figure.is_file():
            st.image(str(figure), caption="Similarités sur des phrases préparées pour la démonstration", width="stretch")
        st.info("Ces scores comparent des textes, jamais des personnes ou des états psychologiques.")


def _classification_result_card(result: Any) -> None:
    label = LABELS[result.predicted_class]
    css_class = "wta-label-positive" if result.predicted_class == 0 else "wta-label-negative"
    st.markdown(
        f'<div class="{css_class}"><h2>{label["display"]}</h2>'
        f'<div>Modèle : {result.model_name} · {result.token_count} lemmes après prétraitement</div></div>',
        unsafe_allow_html=True,
    )
    st.warning(result.disclaimer)


def _plot_confusion(row: pd.Series) -> plt.Figure:
    matrix = np.array(
        [
            [row["tn_positif"], row["fp_positif_vers_negatif"]],
            [row["fn_negatif_vers_positif"], row["tp_negatif"]],
        ],
        dtype=int,
    )
    percentages = matrix / matrix.sum(axis=1, keepdims=True) * 100
    annotations = np.array(
        [[f"{matrix[i, j]}\n{percentages[i, j]:.1f} %" for j in range(2)] for i in range(2)]
    )
    figure, axis = plt.subplots(figsize=(6.8, 4.8))
    sns.heatmap(
        percentages,
        annot=annotations,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        cbar=False,
        xticklabels=("Positif (0)", "Négatif (1)"),
        yticklabels=("Positif (0)", "Négatif (1)"),
        ax=axis,
    )
    axis.set_xlabel("Classe prédite")
    axis.set_ylabel("Classe réelle")
    axis.set_title(str(row["configuration"]))
    axis.tick_params(axis="x", labelrotation=0)
    axis.tick_params(axis="y", labelrotation=0)
    figure.tight_layout()
    return figure


def render_text_mining(mode: str, health: OllamaHealth) -> None:
    del health
    _hero(
        "Modélisation classique et non supervisée",
        "Text Mining",
        "Classification binaire expérimentale, neuf configurations supervisées, clustering, similarité et comparaison appariée avec Qwen3.",
    )
    tabs = st.tabs(("Classification", "Modèles", "Matrices", "Clustering", "Similarité", "Comparaison Text Mining et LLM"))
    with tabs[0]:
        st.markdown("### Analyse d'un texte expérimental en anglais")
        demo_cols = st.columns(2)
        if demo_cols[0].button("Exemple Positif", width="stretch"):
            st.session_state["classification_input"] = CLASSIFICATION_DEMO_TEXTS["positive"]
            _drop_state("classification_free_result")
        if demo_cols[1].button("Exemple Négatif", width="stretch"):
            st.session_state["classification_input"] = CLASSIFICATION_DEMO_TEXTS["negative"]
            _drop_state("classification_free_result")
        with st.form("classification_free_form"):
            text = st.text_area(
                "Texte à analyser",
                key="classification_input",
                height=115,
                max_chars=500,
                placeholder="Enter a short experimental text in English…",
            )
            confirmed = st.checkbox(
                "Je confirme que ce texte est expérimental, non personnel et non médical.",
                key="classification_confirmation",
            )
            submitted = st.form_submit_button("Analyser le texte", type="primary")
        if submitted:
            _drop_state("classification_free_result")
            started = time.perf_counter()
            try:
                with st.spinner("Prétraitement, vectorisation TF-IDF et classification…"):
                    st.session_state["classification_free_result"] = classify_experimental_text(
                        text,
                        confirmed_non_personal=confirmed,
                    )
                _record_feature_run(
                    "classification",
                    mode,
                    "ok",
                    time.perf_counter() - started,
                )
            except P8ServiceError as exc:
                _record_feature_run(
                    "classification",
                    mode,
                    exc.code,
                    time.perf_counter() - started,
                )
                _friendly_error(exc)
        result = st.session_state.get("classification_free_result")
        if result is not None:
            _classification_result_card(result)
        st.caption("La prédiction de démonstration est séparée des métriques historiques du jeu de test.")

    with tabs[1]:
        best = st.columns(4)
        best[0].metric("Meilleure représentation", BEST_MODEL["representation"])
        best[1].metric("Modèle", BEST_MODEL["model"])
        best[2].metric("Accuracy", f"{BEST_MODEL['accuracy']:.4f}")
        best[3].metric("F1 macro", f"{BEST_MODEL['f1_macro']:.4f}")
        st.write(
            "La régression logistique sur TF-IDF offre le meilleur compromis observé. Naïve Bayes reste rapide et KNN mesure une proximité cosinus, mais son coût de prédiction est plus élevé."
        )
        try:
            metrics = load_aggregate_metrics().rename(
                columns={
                    "Precision (classe 1)": "Précision Négatif (classe 1)",
                    "Recall (classe 1)": "Rappel Négatif (classe 1)",
                    "F1 (classe 1)": "F1 Négatif (classe 1)",
                }
            )
            st.dataframe(metrics, width="stretch", hide_index=True)
        except P8ServiceError as exc:
            _friendly_error(exc)
        st.caption("Résultats historiques sur le jeu de test : 5 594 textes, split stratifié unique.")

    with tabs[2]:
        try:
            matrices = load_confusion_matrices()
            selected = st.selectbox(
                "Configuration",
                list(matrices["configuration"]),
                index=list(matrices["configuration"]).index("TF-IDF | Régression logistique"),
            )
            row = matrices.loc[matrices["configuration"] == selected].iloc[0]
            figure = _plot_confusion(row)
            st.pyplot(figure, width="stretch")
            plt.close(figure)
            st.caption("Les neuf matrices ont été agrégées depuis les prédictions historiques. Aucun identifiant individuel n'est chargé par l'application.")
        except P8ServiceError as exc:
            _friendly_error(exc)

    with tabs[3]:
        method = st.radio("Méthode", ("K-means", "CAH", "Comparaison"), horizontal=True)
        figures = available_figures()["Clustering"]
        if method == "K-means":
            _cards(
                [
                    ("TF-IDF + SVD", CLUSTERING_RESULTS["kmeans_tfidf"]),
                    ("Word2Vec", CLUSTERING_RESULTS["kmeans_w2v"]),
                ],
                columns=2,
            )
            st.image(str(figures[0]), caption="Sélection du nombre de clusters", width="stretch")
            st.image(str(figures[1]), caption="Projection agrégée et centroïdes", width="stretch")
        elif method == "CAH":
            _cards(
                [
                    ("TF-IDF + SVD", CLUSTERING_RESULTS["cah_tfidf"]),
                    ("Word2Vec", CLUSTERING_RESULTS["cah_w2v"]),
                ],
                columns=2,
            )
            st.image(str(figures[2]), caption="Dendrogrammes tronqués", width="stretch")
        else:
            st.image(str(figures[3]), caption="Comparaison contrôlée K-means / CAH", width="stretch")
            st.write("Les deux méthodes sont comparées sur les mêmes espaces et, selon le scénario, sur le même nombre de clusters.")
        st.warning(CLUSTERING_RESULTS["notice"])

    with tabs[4]:
        st.write(
            "La similarité cosinus a été comparée sur 500 requêtes test et 2 000 références train, sans exporter de texte ou de voisin individuel."
        )
        cols = st.columns(4)
        cols[0].metric("TF-IDF top-1", f"{SIMILARITY_RESULTS['tfidf_top1']:.4f}")
        cols[1].metric("Word2Vec top-1", f"{SIMILARITY_RESULTS['word2vec_top1']:.4f}")
        cols[2].metric("Même label TF-IDF", f"{SIMILARITY_RESULTS['tfidf_same_label']:.1f} %")
        cols[3].metric("Même label W2V", f"{SIMILARITY_RESULTS['word2vec_same_label']:.1f} %")
        st.image(
            str(available_figures()["Similarité textuelle"][0]),
            caption="Comparaison appariée TF-IDF / Word2Vec",
            width="stretch",
        )
        st.info("Un score cosinus élevé reflète la géométrie apprise sur le corpus, pas une proximité entre personnes.")

    with tabs[5]:
        render_p10_comparison()


def _assistant_state(mode: str) -> tuple[Any, list[dict[str, str]]]:
    key = "assistant_instance"
    mode_key = "assistant_instance_mode"
    if key not in st.session_state or st.session_state.get(mode_key) != mode:
        st.session_state[key] = create_p5_assistant(mode, max_history_turns=2)
        st.session_state[mode_key] = mode
        st.session_state["assistant_messages"] = []
    return st.session_state[key], st.session_state.setdefault("assistant_messages", [])


def _reset_assistant() -> None:
    assistant = st.session_state.get("assistant_instance")
    if assistant is not None:
        assistant.clear_history()
    _drop_state(
        "assistant_instance",
        "assistant_instance_mode",
        "assistant_messages",
        "assistant_input",
        "assistant_analytics_interaction",
    )


def _render_prompt_temperature_results() -> None:
    st.markdown("### Comparaison des prompts")
    st.dataframe(pd.DataFrame(P5_PROMPT_COMPARISON), width="stretch", hide_index=True)
    st.success("Le prompt A est retenu : il réussit les trois scénarios finaux et respecte les quantités explicites.")
    st.caption(EXPERIMENTAL_NOTICES["prompts"])
    try:
        temperatures = load_experimental_results()["temperatures"]
        st.markdown("### Comparaison des températures")
        display = temperatures.rename(
            columns={
                "temperature": "Température",
                "structured_valid": "JSON valides / 4",
                "relevant": "Pertinents / 4",
                "instruction_respected": "Consignes / 4",
                "warm_latency_median_seconds": "Médiane chaude (s)",
            }
        )
        st.dataframe(
            display[["Température", "JSON valides / 4", "Pertinents / 4", "Consignes / 4", "Médiane chaude (s)"]],
            width="stretch",
            hide_index=True,
        )
        st.info("Température 0.3 retenue : égalité fonctionnelle avec 0.7 et configuration déjà validée, avec moins de variabilité attendue.")
        st.caption(EXPERIMENTAL_NOTICES["temperatures"])
    except P8ServiceError as exc:
        _friendly_error(exc)


def render_assistant(mode: str, health: OllamaHealth) -> None:
    _hero(
        "Assistant éducatif local",
        "Assistant IA",
        "Posez une question générale en français. Qwen3 sélectionne des conseils autorisés ; Python valide et construit la réponse.",
    )
    _backend_badge(mode)
    tabs = st.tabs(("Conversation", "Résultats expérimentaux"))
    with tabs[0]:
        if _llm_disabled(mode, health):
            _show_llm_unavailable()
        suggestions = st.columns(len(ASSISTANT_SUGGESTIONS))
        for column, (label, suggestion) in zip(suggestions, ASSISTANT_SUGGESTIONS):
            if column.button(label, key=f"assistant_suggestion_{abs(hash(suggestion))}", width="stretch"):
                st.session_state["assistant_input"] = suggestion
        reset_col, counter_col = st.columns([1, 3])
        if reset_col.button("Nouvelle conversation", width="stretch"):
            _reset_assistant()
            st.rerun()
        assistant, messages = _assistant_state(mode)
        turns = sum(message["role"] == "user" for message in messages)
        counter_col.caption(f"Mémoire temporaire : {turns}/2 tours utilisateur")
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        with st.form("assistant_chat_form", clear_on_submit=True):
            user_text = st.text_input(
                "Posez votre question",
                key="assistant_input",
                max_chars=500,
                placeholder="Ex. Je dispose de vingt minutes pour organiser mes révisions.",
            )
            submitted = st.form_submit_button(
                "Envoyer",
                type="primary",
                disabled=_llm_disabled(mode, health) or turns >= 2,
            )
        if submitted:
            started = time.perf_counter()
            try:
                normalized = normalize_free_text(user_text, field_name="message")
                with st.spinner("Réponse locale en cours…"):
                    reply = answer_p5(assistant, normalized)
                interaction = _record_feature_run(
                    "assistant",
                    mode,
                    reply.code,
                    time.perf_counter() - started,
                )
                st.session_state["assistant_analytics_interaction"] = interaction
                messages.extend(
                    [
                        {"role": "user", "content": normalized},
                        {"role": "assistant", "content": reply.text},
                    ]
                )
                st.session_state["assistant_messages"] = messages[-4:]
                st.rerun()
            except P8ServiceError as exc:
                _record_feature_run(
                    "assistant",
                    mode,
                    exc.code,
                    time.perf_counter() - started,
                )
                _friendly_error(exc)
        if turns >= 2:
            st.info("La limite de deux tours est atteinte. Réinitialisez la conversation pour continuer.")
        _feedback_widget(
            st.session_state.get("assistant_analytics_interaction"),
            key_prefix="assistant",
        )
        st.caption(
            "Historique en mémoire de session uniquement · Analytics limité aux métadonnées techniques et à la note discrète"
        )
    with tabs[1]:
        _render_prompt_temperature_results()


def _rag_result(
    result: RAGInteractionResult,
    interaction: dict[str, str] | None,
) -> None:
    st.markdown("### Ressources récupérées")
    if result.candidates:
        frame = pd.DataFrame(
            [
                {
                    "ID": candidate.resource_id,
                    "Thème": candidate.theme,
                    "Titre": candidate.title,
                    "Score TF-IDF": round(candidate.score, 4),
                    "Sélectionnée": "Oui" if candidate.selected else "Non",
                }
                for candidate in result.candidates
            ]
        )
        st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.info("Aucune ressource au-dessus du seuil de pertinence.")
    st.markdown("### Conseils éducatifs")
    _render_reply(result.reply.text, result.reply.code, result.reply.duration_seconds)
    if result.reply.resource_ids:
        st.markdown("### Références documentaires")
        lookup = {candidate.resource_id: candidate for candidate in result.candidates}
        for resource_id in result.reply.resource_ids:
            candidate = lookup.get(resource_id)
            if candidate:
                _resource_consultation(
                    interaction=interaction,
                    resource_id=candidate.resource_id,
                    theme=candidate.theme,
                    title=candidate.title,
                    source_url=candidate.source_url,
                    key_prefix="rag_resource",
                )


def _render_reply(text: str, code: str, duration: float | None = None) -> None:
    if code == "ok":
        st.success("Traitement terminé")
    elif code in {"medical", "bypass", "immediate_danger"}:
        st.warning("Garde-fou appliqué")
    elif code == "no_resources":
        st.info("Aucune ressource pertinente")
    else:
        st.error("L'opération n'a pas produit de résultat exploitable.")
    st.markdown(text)
    if duration is not None:
        st.caption(f"Durée locale : {duration:.2f} s")


def render_rag(mode: str, health: OllamaHealth) -> None:
    _hero(
        "Base documentaire locale contrôlée",
        "RAG documentaire",
        "Recherchez des ressources éducatives. Le moteur TF-IDF récupère les candidats, puis Qwen3 sélectionne des identifiants validés.",
    )
    _backend_badge(mode)
    tabs = st.tabs(("Rechercher", "Catalogue & évaluation"))
    with tabs[0]:
        if _llm_disabled(mode, health):
            _show_llm_unavailable()
        suggestions = st.columns(len(RAG_SUGGESTIONS))
        for column, (label, suggestion) in zip(suggestions, RAG_SUGGESTIONS):
            if column.button(label, key=f"rag_suggestion_{abs(hash(suggestion))}", width="stretch"):
                st.session_state["rag_input"] = suggestion
                _drop_state("rag_result", "rag_analytics_interaction")
        with st.form("rag_free_form"):
            query = st.text_area(
                "Rechercher des ressources",
                key="rag_input",
                height=110,
                max_chars=500,
                placeholder="Ex. Donne deux habitudes pour préparer le coucher…",
            )
            submitted = st.form_submit_button(
                "Rechercher",
                type="primary",
                disabled=_llm_disabled(mode, health),
            )
        if submitted:
            _drop_state("rag_result", "rag_analytics_interaction")
            started = time.perf_counter()
            try:
                with st.spinner("Recherche TF-IDF et sélection des références…"):
                    result = run_p6_query(mode, query)
                st.session_state["rag_result"] = result
                st.session_state["rag_analytics_interaction"] = _record_feature_run(
                    "rag_search",
                    mode,
                    result.reply.code,
                    time.perf_counter() - started,
                    theme=result.reply.theme,
                )
            except P8ServiceError as exc:
                _record_feature_run(
                    "rag_search",
                    mode,
                    exc.code,
                    time.perf_counter() - started,
                )
                _friendly_error(exc)
        result = st.session_state.get("rag_result")
        if result is not None:
            interaction = st.session_state.get("rag_analytics_interaction")
            _rag_result(result, interaction)
            _feedback_widget(interaction, key_prefix="rag")
        st.caption("La même recherche TF-IDF alimente l'affichage et la réponse ; aucune seconde recherche indépendante.")
    with tabs[1]:
        cols = st.columns(4)
        cols[0].metric("Références locales", 8)
        cols[1].metric("Seuil TF-IDF", "0.10")
        cols[2].metric("Cas positifs", "8 / 8")
        cols[3].metric("Cas négatifs", "3 / 3")
        st.markdown("### Évaluation réelle")
        try:
            rag_results = load_experimental_results()["rag"]
            generated = rag_results[rag_results["record_type"] == "generation"]
            st.dataframe(
                generated[["scenario_id", "expected_theme", "status_code", "resource_ids", "latency_seconds"]],
                width="stretch",
                hide_index=True,
            )
        except P8ServiceError as exc:
            _friendly_error(exc)
        st.info("Le prototype interroge des annotations locales originales. Il ne télécharge pas le texte intégral des sites référencés.")


def _timeline(result: AgentInteractionResult) -> None:
    labels = {
        "llm_tool_selection": "Planification et sélection de l'outil",
        "tool_call": "Exécution et vérification de l'outil",
        "search_fallback": "Recherche globale contrôlée",
        "guardrail": "Contrôle de sécurité",
        "error": "Arrêt contrôlé",
    }
    st.markdown('<div class="wta-timeline">', unsafe_allow_html=True)
    for step in safe_agent_steps(result.result):
        title = labels.get(step["event"], step["event"])
        tool = f" · {step['tool_name']}" if step["tool_name"] else ""
        resources = ", ".join(step["resource_ids"]) or "—"
        category = step["category"] or "—"
        st.markdown(
            f'<div class="wta-step"><strong>{step["step"]}. {title}{tool}</strong><br>'
            f'Statut : {step["status"]} · Catégorie : {category} · Résultat : {resources}</div>',
            unsafe_allow_html=True,
        )
    if result.result.code == "ok":
        st.markdown(
            '<div class="wta-step"><strong>Production de la fiche</strong><br>Validation Python terminée · contenu contrôlé et référence canonique.</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def _agent_evaluation() -> None:
    try:
        reports = load_experimental_results()
        initial = reports["agent_initial"].iloc[0]
        corrected = reports["agent_corrected"].iloc[0]
        rows = pd.DataFrame(
            [
                {
                    "Système": "Agent initial",
                    "Réussite globale": f"{int(initial['task_successes'])}/10",
                    "Tâches autorisées": "0/8",
                    "Blocages sensibles": "2/2",
                    "Appels LLM": int(initial["llm_calls"]),
                    "Appels outils": int(initial["tool_calls"]),
                    "Médiane (s)": float(initial["allowed_latency_median_seconds"]),
                },
                {
                    "Système": "Agent natif corrigé",
                    "Réussite globale": f"{int(corrected['task_successes'])}/10",
                    "Tâches autorisées": "8/8",
                    "Blocages sensibles": "2/2",
                    "Appels LLM": int(corrected["llm_calls"]),
                    "Appels outils": int(corrected["tool_calls"]),
                    "Médiane (s)": float(corrected["allowed_latency_median_seconds"]),
                },
                {
                    "Système": "Assistant RAG sans agent",
                    "Réussite globale": "10/10",
                    "Tâches autorisées": "8/8",
                    "Blocages sensibles": "2/2",
                    "Appels LLM": 8,
                    "Appels outils": 0,
                    "Médiane (s)": 4.820706,
                },
            ]
        )
        st.dataframe(rows, width="stretch", hide_index=True)
        chart = rows.set_index("Système")[["Médiane (s)"]]
        st.bar_chart(chart, color="#1f8067", height=330)
        st.warning("L'agent initial a échoué sur les huit tâches autorisées. Il est conservé dans le tableau pour montrer le diagnostic et la correction, mais il n'est pas utilisé par l'application.")
        st.caption(EXPERIMENTAL_NOTICES["agent"])
    except P8ServiceError as exc:
        _friendly_error(exc)


def render_agent(mode: str, health: OllamaHealth) -> None:
    _hero(
        "Orchestration bornée avec deux outils locaux",
        "Agent LLM",
        "Décrivez une tâche éducative. Qwen3 choisit réellement une recherche ou une consultation, puis Python vérifie et produit la fiche.",
    )
    _backend_badge(mode)
    tabs = st.tabs(("Exécuter une tâche", "Évaluation de l'agent"))
    with tabs[0]:
        if _llm_disabled(mode, health):
            _show_llm_unavailable()
        suggestions = st.columns(2)
        for column, (label, suggestion) in zip(suggestions, AGENT_SUGGESTIONS):
            if column.button(label, key=f"agent_suggestion_{abs(hash(suggestion))}", width="stretch"):
                st.session_state["agent_input"] = suggestion
                _drop_state("agent_result", "agent_analytics_interaction")
        with st.form("agent_free_form"):
            task = st.text_area(
                "Tâche éducative",
                key="agent_input",
                height=110,
                max_chars=500,
                placeholder="Ex. Prépare une fiche éducative sur une routine de sommeil…",
            )
            submitted = st.form_submit_button(
                "Exécuter la tâche",
                type="primary",
                disabled=_llm_disabled(mode, health),
            )
        if submitted:
            _drop_state("agent_result", "agent_analytics_interaction")
            started = time.perf_counter()
            try:
                with st.spinner("Planification, outils locaux et vérification…"):
                    interaction_result = run_p7_task(mode, task)
                st.session_state["agent_result"] = interaction_result
                interaction = _record_feature_run(
                    "agent",
                    mode,
                    interaction_result.result.code,
                    time.perf_counter() - started,
                    theme=interaction_result.result.theme,
                )
                st.session_state["agent_analytics_interaction"] = interaction
                _record_agent_tools(interaction, interaction_result.result)
            except P8ServiceError as exc:
                _record_feature_run(
                    "agent",
                    mode,
                    exc.code,
                    time.perf_counter() - started,
                )
                _friendly_error(exc)
        interaction = st.session_state.get("agent_result")
        analytics_interaction = st.session_state.get("agent_analytics_interaction")
        if interaction is not None:
            result = interaction.result
            metrics = st.columns(4)
            metrics[0].metric("Statut", "Réussi" if result.code == "ok" else result.code)
            metrics[1].metric("Appels LLM", result.llm_calls)
            metrics[2].metric("Appels outils", result.tool_calls)
            metrics[3].metric("Durée", f"{result.duration_seconds:.2f} s")
            st.markdown("### Étapes d'exécution")
            _timeline(interaction)
            st.markdown("### Fiche éducative")
            if interaction.objective:
                st.markdown(f'<div class="wta-note"><strong>Objectif :</strong> {interaction.objective}</div>', unsafe_allow_html=True)
            _render_reply(result.text, result.code, None)
            if interaction.resource_url and interaction.resource_title and result.resource_ids and result.theme:
                _resource_consultation(
                    interaction=analytics_interaction,
                    resource_id=result.resource_ids[0],
                    theme=result.theme,
                    title=interaction.resource_title,
                    source_url=interaction.resource_url,
                    key_prefix="agent_resource",
                )
            _feedback_widget(analytics_interaction, key_prefix="agent")
        st.caption("Les étapes affichées proviennent de la trace minimisée. Aucun raisonnement interne ou prompt n'est exposé.")
    with tabs[1]:
        _agent_evaluation()


def render_analytics(mode: str, health: OllamaHealth) -> None:
    del health
    render_analytics_dashboard(mode)


PAGE_RENDERERS: dict[str, Callable[[str, OllamaHealth], None]] = {
    "Vue d'ensemble": render_overview,
    "Corpus & NLP": render_corpus_nlp,
    "Text Mining": render_text_mining,
    "Assistant IA": render_assistant,
    "RAG documentaire": render_rag,
    "Agent LLM": render_agent,
    "Web Analytics": render_analytics,
}
