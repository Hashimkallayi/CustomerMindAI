"""Interactive, citation-grounded RAG assistant."""

import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.components.ui import api_call, empty_state, page_header


def render() -> None:
    """Keep chat history in the Streamlit session while delegating answers to API."""

    page_header(
        "AI Support Assistant",
        "Ask about company guidance. Answers are grounded in indexed documents.",
    )
    client = get_api_client()
    history = st.session_state.setdefault("assistant_history", [])
    controls = st.columns([1, 5])
    if controls[0].button("Clear conversation", width="stretch"):
        st.session_state["assistant_history"] = []
        st.rerun()
    settings = api_call(
        lambda: client.get("/settings"), loading="Checking AI settings…"
    )
    if settings:
        controls[1].caption(
            f"Active provider: **{settings['llm_provider'].title()}** · "
            "Conversation history is held in this browser session."
        )

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("insufficient_evidence"):
                st.warning("The knowledge base did not contain enough evidence.")
            if message.get("citations"):
                with st.expander("Supporting sources"):
                    for citation in message["citations"]:
                        st.markdown(f"- **{citation['label']}**")

    question = st.chat_input("Ask a question about a company policy or process")
    if question:
        history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching knowledge and preparing a sourced answer…"):
                    answer = client.post("/ai/chat", json={"question": question})
            except APIError as error:
                st.error(error.message)
                return
            st.markdown(answer["answer"])
            if answer["insufficient_evidence"]:
                st.warning(
                    "The indexed documents do not provide enough evidence to answer "
                    "this confidently."
                )
            if answer["citations"]:
                with st.expander("Supporting sources", expanded=True):
                    for citation in answer["citations"]:
                        st.markdown(f"- **{citation['label']}**")
            if answer["conflicts"]:
                st.warning("The retrieved sources contain conflicting information.")
                for conflict in answer["conflicts"]:
                    st.caption(conflict)
        history.append(
            {
                "role": "assistant",
                "content": answer["answer"],
                "citations": answer["citations"],
                "insufficient_evidence": answer["insufficient_evidence"],
            }
        )

    if not history:
        empty_state(
            "Start with a question",
            "Try a question about refunds, account access, billing, or shipping after "
            "adding documents to the Knowledge Base.",
        )
