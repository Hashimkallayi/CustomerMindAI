"""Overview dashboard backed exclusively by the FastAPI service."""

import plotly.express as px
import streamlit as st

from frontend.api_client import get_api_client
from frontend.components.ui import api_call, empty_state, page_header, style_figure


def render() -> None:
    """Render actual ticket KPIs, trends, recent work, and inferred issues."""

    page_header(
        "Overview",
        "A clear view of support volume, customer sentiment, and emerging work.",
    )
    client = get_api_client()
    data = api_call(lambda: client.get("/dashboard"), loading="Refreshing dashboard…")
    if data is None:
        return
    if data["demo_data_present"]:
        st.info(
            "Synthetic demo records are present. They are marked in tables and "
            "should not be interpreted as production customer activity."
        )

    metrics = data["metrics"]
    columns = st.columns(5)
    for column, label, value in zip(
        columns,
        ("Total tickets", "Open", "Resolved", "High priority", "Avg. resolution"),
        (
            metrics["total_tickets"],
            metrics["open_tickets"],
            metrics["resolved_tickets"],
            data["high_priority_tickets"],
            (
                f"{metrics['average_resolution_hours']:.1f}h"
                if metrics["average_resolution_hours"] is not None
                else "Unavailable"
            ),
        ),
        strict=True,
    ):
        column.metric(label, value)
    if metrics["resolution_duration_missing_count"]:
        st.caption(
            f"{metrics['resolution_duration_missing_count']} resolved tickets lack "
            "a recorded resolution timestamp."
        )

    chart_columns = st.columns([1.5, 1, 1])
    volume = metrics["monthly_ticket_volume"]
    if volume:
        figure = px.bar(
            x=list(volume.keys()),
            y=list(volume.values()),
            labels={"x": "Month", "y": "Tickets"},
            title="Ticket volume",
            color_discrete_sequence=["#168dbb"],
        )
        style_figure(figure)
        chart_columns[0].plotly_chart(figure, width="stretch")
    else:
        chart_columns[0].info("No ticket volume has been recorded yet.")

    category_counts = {
        key: value
        for key, value in metrics["category_distribution"].items()
        if value and key != "unclassified"
    }
    if category_counts:
        figure = px.pie(
            names=list(category_counts),
            values=list(category_counts.values()),
            hole=0.62,
            title="Category mix",
            color_discrete_sequence=["#168dbb", "#43b5d2", "#7488bb", "#74aa91"],
        )
        style_figure(figure)
        chart_columns[1].plotly_chart(figure, width="stretch")
    else:
        chart_columns[1].info(
            "Category analysis will appear when tickets are classified."
        )

    sentiment_counts = metrics["sentiment_distribution"]
    sentiment_counts = {key: value for key, value in sentiment_counts.items() if value}
    if sentiment_counts:
        figure = px.bar(
            x=list(sentiment_counts),
            y=list(sentiment_counts.values()),
            labels={"x": "Sentiment", "y": "Tickets"},
            title="Customer sentiment",
            color=list(sentiment_counts),
            color_discrete_map={
                "positive": "#299b74",
                "neutral": "#718096",
                "negative": "#c6525b",
                "unclassified": "#a7b0be",
            },
        )
        style_figure(figure)
        chart_columns[2].plotly_chart(figure, width="stretch")
    else:
        chart_columns[2].info("No sentiment data is available.")

    st.subheader("Recent tickets")
    recent = [
        {
            "ID": item["id"],
            "Subject": item["subject"],
            "Customer": item["customer_name"],
            "Priority": item["priority"].title(),
            "Status": item["status"].replace("_", " ").title(),
            "Type": "Synthetic demo" if item["is_synthetic"] else "Customer record",
        }
        for item in data["recent_tickets"]
    ]
    if recent:
        st.dataframe(recent, width="stretch", hide_index=True)
    else:
        empty_state(
            "No tickets yet",
            "Create a ticket in Ticket Management to populate this dashboard.",
        )

    issue_columns = st.columns(2)
    with issue_columns[0]:
        st.subheader("Emerging category volume")
        if data["emerging_categories"]:
            st.dataframe(
                [
                    {
                        "Category": item["category"].title(),
                        "Recent 14 days": item["recent_count"],
                        "Prior 14 days": item["previous_count"],
                        "Growth ratio": item["growth_ratio"],
                        "Evidence": "Inferred from observed counts",
                    }
                    for item in data["emerging_categories"]
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption(
                "No recent category increase met the minimum evidence threshold."
            )
    with issue_columns[1]:
        st.subheader("Recurring problem patterns")
        patterns = data["emerging_problems"]
        if patterns:
            for pattern in patterns[:4]:
                st.markdown(
                    f"**{', '.join(pattern['representative_terms']) or 'Issue cluster'}**"
                )
                st.caption(
                    f"{len(pattern['ticket_ids'])} supporting tickets · "
                    f"similarity {pattern['confidence']:.2f} · inferred"
                )
        else:
            st.caption(
                "More ticket text is needed to infer recurring problem patterns."
            )
