"""Ticket prediction review and per-field human override controls."""

import streamlit as st

from frontend.api_client import get_api_client
from frontend.components.ui import api_call, empty_state, page_header

_FIELD_CHOICES = {
    "category": ["account", "billing", "product", "shipping", "technical", "other"],
    "sentiment": ["positive", "neutral", "negative"],
    "priority": ["low", "medium", "high", "urgent"],
    "assigned_department": [
        "billing",
        "customer_success",
        "support",
        "technical_support",
    ],
}


def render() -> None:
    """Show stored predictions, uncertainty, and agent-owned field locks."""

    page_header(
        "Ticket Intelligence",
        "Review local model predictions. Human-confirmed fields are never overwritten.",
    )
    client = get_api_client()
    page = api_call(
        lambda: client.get("/tickets", params={"limit": 500}),
        loading="Loading tickets…",
    )
    if page is None:
        return
    items = page["items"]
    if not items:
        empty_state(
            "No tickets to analyze", "Create a ticket in Ticket Management first."
        )
        return
    choices = {f"#{item['id']} · {item['subject']}": item["id"] for item in items}
    selected = st.selectbox("Ticket", list(choices))
    ticket_id = choices[selected]
    ticket = api_call(lambda: client.get(f"/tickets/{ticket_id}"))
    if ticket is None:
        return
    if ticket["is_synthetic"]:
        st.info("This ticket belongs to a synthetic demo customer.")
    st.markdown(f"**{ticket['subject']}**")
    st.write(ticket["description"])
    st.caption(
        "Model confidence values are uncalibrated probability estimates; use them "
        "as review signals, not guarantees."
    )

    fields = (
        ("category", "Category"),
        ("sentiment", "Sentiment"),
        ("priority", "Priority"),
        ("assigned_department", "Recommended department"),
    )
    columns = st.columns(4)
    for column, (field, label) in zip(columns, fields, strict=True):
        value = ticket[field] or "Unclassified"
        manual = ticket[f"{field}_is_manual"]
        column.metric(label, value.replace("_", " ").title())
        confidence = ticket["analysis_confidence"]
        if confidence is not None:
            column.caption(f"Overall prediction confidence: {confidence:.2f}")
        column.caption("Agent-confirmed" if manual else "AI suggestion")

    run_column, _ = st.columns([1, 4])
    if run_column.button("Run analysis", type="primary"):
        analysis = api_call(
            lambda: client.post(f"/tickets/{ticket_id}/analysis"),
            loading="Analyzing ticket locally…",
        )
        if analysis:
            st.success("Analysis complete. Manual fields were preserved.")
            st.json(analysis["prediction"])
            st.rerun()

    with st.expander("Confirm or release a human override"):
        with st.form("ticket_override_form"):
            field = st.selectbox("Classification field", list(_FIELD_CHOICES))
            choices_for_field = _FIELD_CHOICES[field]
            current_value = ticket[field]
            value_index = (
                choices_for_field.index(current_value)
                if current_value in choices_for_field
                else 0
            )
            value = st.selectbox(
                "Confirmed value",
                choices_for_field,
                index=value_index,
            )
            enabled = st.checkbox(
                "Lock this value as agent-confirmed",
                value=ticket[f"{field}_is_manual"],
            )
            submitted = st.form_submit_button("Save override")
        if submitted:
            updated = api_call(
                lambda: client.put(
                    f"/tickets/{ticket_id}/overrides",
                    json={
                        "field_name": field,
                        "value": value if enabled else None,
                        "enabled": enabled,
                    },
                ),
                loading="Saving agent confirmation…",
            )
            if updated:
                st.success("Human override state updated.")
                st.rerun()

    if ticket["conversations"]:
        with st.expander("Conversation context"):
            for message in ticket["conversations"]:
                sender_label = (
                    "AI"
                    if message["sender_type"] == "ai"
                    else message["sender_type"].title()
                )
                st.markdown(f"**{sender_label}**: {message['message']}")
