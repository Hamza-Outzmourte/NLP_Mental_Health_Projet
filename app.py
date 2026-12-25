"""Application Streamlit de soutenance — Wellbeing Text Analytics."""

import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from p8_pages import NAVIGATION, PAGE_RENDERERS, inject_global_style
from p8_services import MODE_REAL, MODE_SIMULATION, OllamaHealth, check_ollama_health
from p9_analytics import AnalyticsEvent, new_uid, safe_record_event, utc_now


st.set_page_config(
    page_title="Wellbeing Text Analytics",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_global_style()


@st.cache_data(ttl=5, show_spinner=False)
def cached_ollama_health() -> OllamaHealth:
    return check_ollama_health(timeout_seconds=1.5)


def _sync_navigation_to_query() -> None:
    selected = st.session_state.get("navigation", NAVIGATION[0])
    st.query_params["page"] = selected
    st.session_state["query_page_seen"] = selected


def _record_navigation(page: str, mode: str) -> None:
    """Collecte une session et un changement de page sans bloquer l'interface."""

    session_id = st.session_state.get("analytics_session_id")
    if session_id is None:
        session_id = new_uid()
        st.session_state["analytics_session_id"] = session_id
        safe_record_event(
            AnalyticsEvent(
                event_uid=f"session:{session_id}",
                occurred_at=utc_now(),
                origin="observed",
                event_name="session_start",
                session_id=session_id,
                execution_mode=mode,
            )
        )
    if st.session_state.get("analytics_last_page") == page:
        return
    safe_record_event(
        AnalyticsEvent(
            event_uid=new_uid(),
            occurred_at=utc_now(),
            origin="observed",
            event_name="page_view",
            page=page,
            execution_mode=mode,
        )
    )
    st.session_state["analytics_last_page"] = page


def _clear_backend_state() -> None:
    assistant = st.session_state.get("assistant_instance")
    if assistant is not None:
        assistant.clear_history()
    for key in (
        "assistant_instance",
        "assistant_instance_mode",
        "assistant_messages",
        "assistant_input",
        "rag_result",
        "rag_analytics_interaction",
        "agent_result",
        "agent_analytics_interaction",
        "assistant_analytics_interaction",
    ):
        st.session_state.pop(key, None)


health = cached_ollama_health()
development_simulation = os.environ.get("WTA_DEVELOPMENT_MODE") == "simulation"
mode = MODE_SIMULATION if development_simulation else MODE_REAL

with st.sidebar:
    st.markdown("## Wellbeing Text Analytics")
    st.caption("NLP · Text Mining · RAG · Agent")
    st.markdown("---")

    requested_page = st.query_params.get("page", NAVIGATION[0])
    if requested_page not in NAVIGATION:
        requested_page = NAVIGATION[0]
    if st.session_state.get("query_page_seen") != requested_page:
        st.session_state["navigation"] = requested_page
        st.session_state["query_page_seen"] = requested_page
    page = st.radio(
        "Navigation",
        NAVIGATION,
        key="navigation",
        on_change=_sync_navigation_to_query,
    )

    previous_mode = st.session_state.get("previous_mode")
    if previous_mode is not None and previous_mode != mode:
        _clear_backend_state()
    st.session_state["previous_mode"] = mode

    st.markdown("---")
    if development_simulation:
        st.markdown(
            '<div style="padding:.75rem .85rem;border-radius:9px;margin:.35rem 0 .6rem;background:#fff1cb;color:#6d4700;border:1px solid #e6cc80;font-weight:750">Mode développement : simulation</div>',
            unsafe_allow_html=True,
        )
    elif health.ready:
        st.markdown(
            f'<div style="padding:.75rem .85rem;border-radius:9px;margin:.35rem 0 .6rem;background:#dff3eb;color:#0d5d49;border:1px solid #a9d7c7;font-weight:750">Ollama {health.version or ""} prêt</div>',
            unsafe_allow_html=True,
        )
    elif health.available:
        st.markdown(
            '<div style="padding:.75rem .85rem;border-radius:9px;margin:.35rem 0 .6rem;background:#fff1cb;color:#6d4700;border:1px solid #e6cc80;font-weight:750">Ollama détecté, configuration incomplète</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="padding:.75rem .85rem;border-radius:9px;margin:.35rem 0 .6rem;background:#f9e6e9;color:#8a3440;border:1px solid #e8b8bf;font-weight:750">Ollama local à démarrer</div>',
            unsafe_allow_html=True,
        )

    if st.button("Actualiser Ollama", type="primary", width="stretch"):
        cached_ollama_health.clear()
        st.rerun()

    with st.expander("Périmètre de la démonstration"):
        st.caption(
            "Application locale, éducative et expérimentale. Aucun diagnostic, profilage individuel ou conseil médical automatisé."
        )
    st.markdown("---")
    st.caption("127.0.0.1 · télémétrie Streamlit désactivée · Analytics local minimisé")

_record_navigation(page, mode)
PAGE_RENDERERS[page](mode, health)
