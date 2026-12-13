"""Application preferences and safe runtime/provider configuration."""

import streamlit as st

from frontend.api_client import get_api_client
from frontend.components.ui import api_call, empty_state, page_header


def render() -> None:
    """Update local theme and backend settings without exposing API credentials."""

    page_header(
        "Settings",
        "Manage appearance, AI provider selection, and retrieval behavior.",
    )
    client = get_api_client()
    theme_options = ("System", "Light", "Dark")
    current_theme = st.session_state.get("theme_mode", "System")
    selected_theme = st.selectbox(
        "Appearance",
        theme_options,
        index=theme_options.index(current_theme)
        if current_theme in theme_options
        else 0,
        help="Theme applies immediately to this browser session.",
    )
    if selected_theme != current_theme:
        st.session_state["theme_mode"] = selected_theme
        st.rerun()

    settings = api_call(
        lambda: client.get("/settings"),
        loading="Loading safe application settings…",
    )
    if settings is None:
        return
    st.subheader("AI provider")
    provider = st.selectbox(
        "Provider",
        ["groq", "ollama"],
        index=0 if settings["llm_provider"] == "groq" else 1,
        format_func=str.title,
    )
    with st.form("provider_settings_form"):
        groq_model = st.text_input("Groq model", value=settings["groq_model"])
        ollama_model = st.text_input("Ollama model", value=settings["ollama_model"])
        ollama_base_url = st.text_input(
            "Ollama base URL", value=settings["ollama_base_url"]
        )
        save_provider = st.form_submit_button("Save AI provider settings")
    if save_provider:
        updated = api_call(
            lambda: client.put(
                "/settings",
                json={
                    "llm_provider": provider,
                    "groq_model": groq_model,
                    "ollama_model": ollama_model,
                    "ollama_base_url": ollama_base_url,
                },
            ),
            loading="Validating provider settings…",
        )
        if updated:
            st.success("Provider settings updated for the running backend.")
            settings = updated

    st.caption(
        "API keys are read from server environment configuration and are never "
        "displayed or accepted by this form."
    )
    status_columns = st.columns(2)
    status_columns[0].metric(
        "Groq credential configured",
        "Yes" if settings["groq_api_key_configured"] else "No",
    )
    status_columns[1].caption(
        "Ollama is reachable only from the backend host. A cloud deployment cannot "
        "use an Ollama service on a personal workstation."
    )
    if st.button("Test selected provider", type="secondary"):
        status = api_call(
            lambda: client.post("/settings/test-provider"),
            loading="Checking the configured provider…",
        )
        if status:
            if status["available"]:
                st.success(status["detail"])
            else:
                st.warning(status["detail"])

    with st.form("retrieval_settings_form"):
        top_k = st.slider(
            "Retrieval top-K", min_value=1, max_value=20, value=settings["top_k"]
        )
        min_dense_score = st.slider(
            "Minimum dense retrieval score",
            min_value=-1.0,
            max_value=1.0,
            value=float(settings["min_dense_score"]),
            step=0.01,
        )
        rrf_constant = st.number_input(
            "Reciprocal-rank fusion constant",
            min_value=1,
            max_value=500,
            value=settings["rrf_constant"],
            step=1,
        )
        max_context_chars = st.number_input(
            "Maximum context characters",
            min_value=1000,
            max_value=100000,
            value=settings["max_context_chars"],
            step=1000,
        )
        save_retrieval = st.form_submit_button("Save retrieval settings")
    if save_retrieval:
        updated = api_call(
            lambda: client.put(
                "/settings",
                json={
                    "top_k": top_k,
                    "min_dense_score": min_dense_score,
                    "rrf_constant": rrf_constant,
                    "max_context_chars": max_context_chars,
                },
            ),
            loading="Updating retrieval configuration…",
        )
        if updated:
            st.success("Retrieval settings updated.")

    st.subheader("Application information")
    info = api_call(
        lambda: client.get("/health"), loading="Checking backend and database…"
    )
    if info:
        st.write(f"Application: **{info['application']}**")
        st.write(f"Backend status: **{info['status']}**")
        st.write(f"Database: **{info['database']}**")
    st.caption("CustomerMind AI · Intelligent Customer Support & Business Analytics")
    empty_state(
        "Local development",
        "The current app is a local foundation without authentication. Protect both "
        "services before exposing them beyond a trusted development environment.",
    )
