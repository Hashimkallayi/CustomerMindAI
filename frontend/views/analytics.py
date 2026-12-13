"""Observed business metrics and separately labeled inferred issue patterns."""

import plotly.express as px
import streamlit as st

from frontend.api_client import get_api_client
from frontend.components.ui import (
    api_call,
    empty_state,
    page_header,
    show_download_json,
    style_figure,
)


def render() -> None:
    """Render database-backed business analytics and evidence-aware exports."""

    page_header(
        "Business Analytics",
        "Explore observed support trends and distinguish them from inferred patterns.",
    )
    client = get_api_client()
    controls = st.columns([1, 4])
    days = controls[0].selectbox("Analysis window", [30, 90, 180, 365])
    report = api_call(
        lambda: client.get("/analytics", params={"days": days}),
        loading="Calculating analytics from ticket records…",
    )
    if report is None:
        return
    observed = report["observed"]
    kpis = st.columns(4)
    kpis[0].metric("Tickets in window", observed["total_tickets"])
    kpis[1].metric("Open", observed["open_tickets"])
    kpis[2].metric("Resolved or closed", observed["resolved_tickets"])
    kpis[3].metric(
        "Mean resolution time",
        (
            f"{observed['average_resolution_hours']:.1f}h"
            if observed["average_resolution_hours"] is not None
            else "Unavailable"
        ),
    )
    if observed["resolution_duration_missing_count"]:
        st.caption(
            f"{observed['resolution_duration_missing_count']} resolved tickets lack "
            "timestamps; the average excludes those records."
        )
    if observed["resolution_duration_invalid_count"]:
        st.warning(
            f"{observed['resolution_duration_invalid_count']} negative resolution "
            "durations are excluded from the average."
        )
    show_download_json("Download analytics JSON", report, "customermind-analytics.json")

    charts = st.columns(2)
    monthly = observed["monthly_ticket_volume"]
    if monthly:
        figure = px.line(
            x=list(monthly),
            y=list(monthly.values()),
            markers=True,
            labels={"x": "Month", "y": "Tickets"},
            title="Monthly ticket volume (observed)",
            color_discrete_sequence=["#168dbb"],
        )
        style_figure(figure)
        charts[0].plotly_chart(figure, width="stretch")
    else:
        charts[0].info("There are no ticket records in this analysis window.")

    priority = {
        key: value for key, value in observed["priority_distribution"].items() if value
    }
    if priority:
        figure = px.bar(
            x=list(priority),
            y=list(priority.values()),
            labels={"x": "Priority", "y": "Tickets"},
            title="Priority distribution (observed)",
            color=list(priority),
            color_discrete_map={
                "low": "#6a9c8b",
                "medium": "#6b86aa",
                "high": "#d29a4a",
                "urgent": "#c6525b",
            },
        )
        style_figure(figure)
        charts[1].plotly_chart(figure, width="stretch")
    else:
        charts[1].info("Priority records will appear here when available.")

    row_two = st.columns(2)
    sentiment = {
        key: value for key, value in observed["sentiment_distribution"].items() if value
    }
    if sentiment:
        figure = px.bar(
            x=list(sentiment),
            y=list(sentiment.values()),
            labels={"x": "Sentiment", "y": "Tickets"},
            title="Customer sentiment (observed classifications)",
            color=list(sentiment),
            color_discrete_map={
                "positive": "#299b74",
                "neutral": "#718096",
                "negative": "#c6525b",
                "unclassified": "#a7b0be",
            },
        )
        style_figure(figure)
        row_two[0].plotly_chart(figure, width="stretch")
    else:
        row_two[0].info("No sentiment classifications are available.")

    departments = {
        key: value for key, value in observed["department_workload"].items() if value
    }
    if departments:
        figure = px.bar(
            x=list(departments),
            y=list(departments.values()),
            labels={"x": "Department", "y": "Open tickets"},
            title="Department workload (observed)",
            color_discrete_sequence=["#477da8"],
        )
        style_figure(figure)
        row_two[1].plotly_chart(figure, width="stretch")
    else:
        row_two[1].info("No open-ticket department workload is recorded.")

    st.subheader("Category trends")
    trend_records = [
        {"Category": category.title(), **months}
        for category, months in observed["category_trends"].items()
    ]
    if trend_records:
        st.dataframe(trend_records, width="stretch", hide_index=True)
    else:
        empty_state(
            "No category trend data", "Classified tickets will populate this view."
        )

    st.subheader("Inferred customer issue patterns")
    st.caption(
        "These themes are generated from ticket text and category-volume comparisons. "
        "They are hypotheses for review, not confirmed causes."
    )
    inferred_columns = st.columns(2)
    if report["recurring_problems"]:
        inferred_columns[0].dataframe(
            [
                {
                    "Representative terms": ", ".join(item["representative_terms"]),
                    "Supporting ticket IDs": ", ".join(
                        str(ticket_id) for ticket_id in item["ticket_ids"]
                    ),
                    "Similarity": round(item["confidence"], 3),
                    "Evidence type": "Inferred TF-IDF cluster",
                }
                for item in report["recurring_problems"]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        inferred_columns[0].info(
            "More similar ticket descriptions are needed for clustering."
        )
    if report["emerging_categories"]:
        inferred_columns[1].dataframe(
            [
                {
                    "Category": item["category"].title(),
                    "Recent 14 days": item["recent_count"],
                    "Previous 14 days": item["previous_count"],
                    "Growth ratio": item["growth_ratio"],
                    "Evidence type": "Inferred from observed counts",
                }
                for item in report["emerging_categories"]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        inferred_columns[1].info(
            "No category increase met the recent-volume evidence threshold."
        )
