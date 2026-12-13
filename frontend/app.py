"""Streamlit entry point for the CustomerMind AI workspace."""

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from frontend.theme import theme_css
from frontend.views import (
    analytics,
    assistant,
    evaluation,
    knowledge_base,
    overview,
    reply_generator,
    settings,
    ticket_intelligence,
    tickets,
)

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

_PAGES = {
    "Overview": overview.render,
    "AI Support Assistant": assistant.render,
    "Ticket Management": tickets.render,
    "Ticket Intelligence": ticket_intelligence.render,
    "Business Analytics": analytics.render,
    "Knowledge Base": knowledge_base.render,
    "AI Reply Generator": reply_generator.render,
    "RAG Evaluation Lab": evaluation.render,
    "Settings": settings.render,
}


def main() -> None:
    """Render the common shell and one of the nine application pages."""

    st.set_page_config(
        page_title="CustomerMind AI",
        page_icon="CM",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    theme_mode = st.session_state.setdefault("theme_mode", "System")
    st.markdown(theme_css(theme_mode), unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            '<div><span class="cm-brand-mark">CM</span>'
            "<strong>CustomerMind AI</strong></div>",
            unsafe_allow_html=True,
        )
        st.caption("Intelligent Customer Support & Business Analytics")
        st.divider()
        page_name = st.radio(
            "Workspace",
            list(_PAGES),
            label_visibility="collapsed",
            key="active_page",
        )
        st.divider()
        st.caption("Connected services")
        st.caption("Streamlit UI · FastAPI backend · SQL database")
    _PAGES[page_name]()


if __name__ == "__main__":
    main()
