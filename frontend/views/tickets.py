"""Ticket list, detail, workflow and conversation management."""

import streamlit as st

from frontend.api_client import get_api_client
from frontend.components.ui import api_call, empty_state, page_header

_STATUSES = ("open", "in_progress", "resolved", "closed")
_PRIORITIES = ("low", "medium", "high", "urgent")
_CATEGORIES = ("account", "billing", "product", "shipping", "technical", "other")


def render() -> None:
    """Render searchable tickets, details and agent workflow actions."""

    page_header(
        "Ticket Management",
        "Search customer requests, review context, and move work through its lifecycle.",
    )
    client = get_api_client()
    customers = api_call(
        lambda: client.get("/customers", params={"limit": 500}),
        loading="Loading customer list…",
    )
    with st.expander("Create a ticket", expanded=False):
        if customers is None:
            st.caption("Customer data could not be loaded.")
        elif not customers:
            empty_state(
                "No customers found", "Create a customer before opening a ticket."
            )
        else:
            customer_options = {
                f"{customer['name']} · #{customer['id']}": customer["id"]
                for customer in customers
            }
            with st.form("create_ticket_form", clear_on_submit=True):
                selected_customer = st.selectbox(
                    "Customer", list(customer_options), key="new_ticket_customer"
                )
                subject = st.text_input("Subject", max_chars=250)
                description = st.text_area("Description", max_chars=100_000, height=120)
                analyze = st.checkbox("Run ticket intelligence after creation")
                submitted = st.form_submit_button(
                    "Create ticket", type="primary", width="stretch"
                )
            if submitted:
                result = api_call(
                    lambda: client.post(
                        "/tickets",
                        json={
                            "customer_id": customer_options[selected_customer],
                            "subject": subject,
                            "description": description,
                            "analyze_with_ai": analyze,
                        },
                    ),
                    loading="Creating ticket…",
                )
                if result:
                    st.success(f"Ticket #{result['id']} created.")
                    st.rerun()

    st.subheader("Tickets")
    filter_columns = st.columns([2, 1, 1, 1, 1])
    search = filter_columns[0].text_input(
        "Search tickets", placeholder="Subject or details"
    )
    status = filter_columns[1].selectbox("Status", ["All", *_STATUSES])
    priority = filter_columns[2].selectbox("Priority", ["All", *_PRIORITIES])
    category = filter_columns[3].selectbox("Category", ["All", *_CATEGORIES])
    page_size = filter_columns[4].selectbox("Page size", [10, 25, 50], index=0)

    params = {
        "limit": page_size,
        "offset": st.session_state.get("ticket_offset", 0),
    }
    if search.strip():
        params["search"] = search.strip()
    if status != "All":
        params["status"] = status
    if priority != "All":
        params["priority"] = priority
    if category != "All":
        params["category"] = category
    result = api_call(lambda: client.get("/tickets", params=params))
    if result is None:
        return
    if result["offset"] >= result["total"] and result["offset"] > 0:
        st.session_state["ticket_offset"] = 0
        st.rerun()
    rows = result["items"]
    if rows:
        st.dataframe(
            [
                {
                    "ID": item["id"],
                    "Subject": item["subject"],
                    "Customer": item["customer_name"],
                    "Category": item["category"] or "Unclassified",
                    "Priority": item["priority"].title(),
                    "Status": item["status"].replace("_", " ").title(),
                    "Sentiment": item["sentiment"] or "Unclassified",
                    "Record type": (
                        "Synthetic demo" if item["is_synthetic"] else "Customer record"
                    ),
                }
                for item in rows
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        empty_state(
            "No matching tickets",
            "Adjust the filters or create a ticket to get started.",
        )
    page_columns = st.columns([1, 1, 5])
    current_offset = result["offset"]
    if page_columns[0].button(
        "Previous",
        disabled=current_offset == 0,
        key="tickets_previous",
    ):
        st.session_state["ticket_offset"] = max(0, current_offset - page_size)
        st.rerun()
    if page_columns[1].button(
        "Next",
        disabled=current_offset + page_size >= result["total"],
        key="tickets_next",
    ):
        st.session_state["ticket_offset"] = current_offset + page_size
        st.rerun()
    page_columns[2].caption(
        f"{result['total']} tickets · showing {current_offset + 1 if rows else 0}–"
        f"{min(current_offset + len(rows), result['total'])}"
    )

    if not rows:
        return
    ticket_labels = {
        f"#{ticket['id']} · {ticket['subject']}": ticket["id"] for ticket in rows
    }
    selected_label = st.selectbox("Open ticket details", list(ticket_labels))
    ticket = api_call(
        lambda: client.get(f"/tickets/{ticket_labels[selected_label]}"),
        loading="Loading ticket details…",
    )
    if ticket is None:
        return
    st.divider()
    st.subheader(f"#{ticket['id']} · {ticket['subject']}")
    if ticket["is_synthetic"]:
        st.info("This is a synthetic demo customer record.")
    st.write(ticket["description"])
    st.caption(
        f"Customer: {ticket['customer']['name']} · {ticket['customer']['email']} · "
        f"{ticket['customer']['company'] or 'No company listed'}"
    )
    action_columns = st.columns([1, 2])
    with action_columns[0].form("ticket_status_form"):
        new_status = st.selectbox(
            "Status",
            _STATUSES,
            index=_STATUSES.index(ticket["status"]),
        )
        update_status = st.form_submit_button("Update status")
    if update_status and new_status != ticket["status"]:
        updated = api_call(
            lambda: client.patch(
                f"/tickets/{ticket['id']}/status",
                json={"status": new_status},
            ),
            loading="Updating ticket…",
        )
        if updated:
            st.success("Ticket status updated.")
            st.rerun()

    with action_columns[1]:
        st.markdown("**Conversation history**")
        if ticket["conversations"]:
            for message in ticket["conversations"]:
                sender_label = (
                    "AI"
                    if message["sender_type"] == "ai"
                    else message["sender_type"].title()
                )
                st.markdown(
                    f"**{sender_label}** · "
                    f"{message['created_at']}\n\n{message['message']}"
                )
        else:
            st.caption("No conversation messages are recorded yet.")
        with st.form("add_conversation_form", clear_on_submit=True):
            sender = st.selectbox("Sender", ["agent", "customer"])
            message_text = st.text_area("Message", max_chars=100_000)
            add_message = st.form_submit_button("Add message")
        if add_message:
            posted = api_call(
                lambda: client.post(
                    "/conversations",
                    json={
                        "ticket_id": ticket["id"],
                        "sender_type": sender,
                        "message": message_text,
                    },
                ),
                loading="Saving conversation message…",
            )
            if posted:
                st.success("Conversation message saved.")
                st.rerun()
