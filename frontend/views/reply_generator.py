"""Editable AI reply drafts with explicit human approval and no send operation."""

import streamlit as st

from frontend.api_client import get_api_client
from frontend.components.ui import api_call, empty_state, page_header

_TONES = ("professional", "friendly", "empathetic", "concise")


def render() -> None:
    """Generate, revise and approve context-aware drafts without sending messages."""

    page_header(
        "AI Reply Generator",
        "Draft a sourced response for agent review. Nothing is sent to customers.",
    )
    client = get_api_client()
    page = api_call(
        lambda: client.get("/tickets", params={"limit": 500}),
        loading="Loading tickets for reply drafting…",
    )
    if page is None:
        return
    tickets = page["items"]
    if not tickets:
        empty_state(
            "No tickets available", "Create a ticket before drafting a response."
        )
        return
    labels = {
        f"#{ticket['id']} · {ticket['subject']}": ticket["id"] for ticket in tickets
    }
    selected = st.selectbox("Ticket", list(labels))
    ticket_id = labels[selected]
    ticket = api_call(
        lambda: client.get(f"/tickets/{ticket_id}"),
        loading="Loading customer and conversation context…",
    )
    if ticket is None:
        return
    if ticket["is_synthetic"]:
        st.info("This ticket belongs to a synthetic demo customer.")
    columns = st.columns(2)
    with columns[0]:
        st.markdown(f"**{ticket['subject']}**")
        st.write(ticket["description"])
        st.caption(
            f"Classification: {ticket['category'] or 'unclassified'} · "
            f"{ticket['sentiment'] or 'unknown'} sentiment · {ticket['priority']} priority"
        )
        st.markdown("**Customer context**")
        st.caption(
            f"{ticket['customer']['name']} · "
            f"{ticket['customer']['company'] or 'No company listed'}"
        )
    with columns[1]:
        st.markdown("**Conversation history**")
        if ticket["conversations"]:
            for message in ticket["conversations"]:
                sender_label = (
                    "AI"
                    if message["sender_type"] == "ai"
                    else message["sender_type"].title()
                )
                st.markdown(f"**{sender_label}** · {message['created_at']}")
                st.write(message["message"])
        else:
            st.caption("No prior conversation messages are available.")

    with st.form("generate_reply_form"):
        tone = st.selectbox("Response tone", _TONES)
        generate = st.form_submit_button(
            "Generate reply draft", type="primary", width="stretch"
        )
    if generate:
        draft = api_call(
            lambda: client.post(
                "/replies",
                json={"ticket_id": ticket_id, "tone": tone},
            ),
            loading="Retrieving knowledge and drafting a response…",
        )
        if draft:
            st.success("Draft generated. Review and edit before using it.")
            st.rerun()

    drafts = api_call(
        lambda: client.get("/replies", params={"ticket_id": ticket_id, "limit": 50}),
        loading="Loading saved drafts…",
    )
    if drafts is None:
        return
    if not drafts:
        empty_state(
            "No saved drafts",
            "Generate a reply above. AI availability depends on the selected provider.",
        )
        return
    draft_labels = {
        f"{item['created_at']} · {item['tone'].title()} · {item['status'].title()}": item[
            "id"
        ]
        for item in drafts
    }
    draft_label = st.selectbox("Saved draft", list(draft_labels))
    draft = api_call(
        lambda: client.get(f"/replies/{draft_labels[draft_label]}"),
        loading="Loading selected draft…",
    )
    if draft is None:
        return
    st.caption(f"Status: {draft['status'].title()} · Tone: {draft['tone'].title()}")
    if draft["sources"]:
        st.markdown("**Supporting knowledge sources**")
        for source in draft["sources"]:
            st.markdown(f"- **{source['label']}**")
    else:
        st.caption("No knowledge-base citation was available for this draft.")
    st.caption("Use the code block's copy control to copy the current saved text.")
    st.code(draft["text"], language=None)

    with st.form("edit_reply_form"):
        edited_text = st.text_area(
            "Edit reply",
            value=draft["text"],
            max_chars=20_000,
            height=220,
        )
        save_edit = st.form_submit_button("Save edited draft")
    if save_edit:
        updated = api_call(
            lambda: client.patch(
                f"/replies/{draft['id']}",
                json={"text": edited_text},
            ),
            loading="Saving edited draft…",
        )
        if updated:
            st.success("Draft saved. Any previous approval was revoked.")
            st.rerun()

    st.divider()
    st.subheader("Human approval")
    with st.form("approve_reply_form"):
        approver = st.text_input("Approver name")
        confirm_approval = st.checkbox("I have reviewed this draft and approve it.")
        approve = st.form_submit_button(
            "Approve draft",
            disabled=draft["status"] == "approved",
        )
    if approve:
        if not approver.strip() or not confirm_approval:
            st.warning("Enter your name and confirm review before approving.")
        else:
            result = api_call(
                lambda: client.post(
                    f"/replies/{draft['id']}/approve",
                    json={"approver": approver.strip()},
                ),
                loading="Recording human approval…",
            )
            if result:
                st.success(f"Approved by {result['approved_by']}. No message was sent.")
                st.rerun()
