"""Reusable Streamlit page, feedback and chart helpers."""

from collections.abc import Callable
from typing import Any

import streamlit as st

from frontend.api_client import APIError


def page_header(title: str, subtitle: str) -> None:
    """Render a consistent product page header."""

    st.markdown('<div class="cm-eyebrow">CUSTOMERMIND AI</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="cm-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def api_call(
    operation: Callable[[], Any],
    *,
    loading: str = "Loading workspace data…",
) -> Any | None:
    """Show a loading state and a clear error if the backend request fails."""

    try:
        with st.spinner(loading):
            return operation()
    except APIError as error:
        st.error(error.message)
        return None


def empty_state(title: str, detail: str) -> None:
    """Show a quiet, helpful empty-state panel."""

    st.info(f"**{title}**  \n{detail}")


def chart_theme() -> str:
    """Use a restrained Plotly theme that follows the selected app theme."""

    return (
        "plotly_dark"
        if st.session_state.get("theme_mode") == "Dark"
        else "plotly_white"
    )


def style_figure(figure) -> None:
    """Apply shared chart fonts and transparent plotting backgrounds."""

    figure.update_layout(
        template=chart_theme(),
        font={"family": "Inter, sans-serif", "size": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 12, "r": 12, "t": 28, "b": 12},
        legend={"orientation": "h", "y": -0.22},
    )


def show_data_table(records: list[dict[str, Any]], *, height: int = 360) -> None:
    """Render a consistently sized table when rows exist."""

    if records:
        st.dataframe(records, width="stretch", hide_index=True, height=height)
    else:
        empty_state("Nothing to show yet", "Records will appear here when available.")


def show_download_json(label: str, payload: Any, filename: str) -> None:
    """Offer a JSON export for an already-loaded API response."""

    import json

    st.download_button(
        label,
        data=json.dumps(payload, indent=2, default=str),
        file_name=filename,
        mime="application/json",
        width="content",
    )
