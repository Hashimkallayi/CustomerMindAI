"""Knowledge document upload, search, status and safe removal."""

import streamlit as st

from frontend.api_client import APIError, get_api_client
from frontend.components.ui import api_call, empty_state, page_header


def render() -> None:
    """Manage indexed documents using backend-only document operations."""

    page_header(
        "Knowledge Base",
        "Add approved company materials and review their indexing status.",
    )
    client = get_api_client()
    uploaded_file = st.file_uploader(
        "Upload a PDF or DOCX",
        type=["pdf", "docx"],
        help="Uploads are size-limited and processed by the backend.",
    )
    if uploaded_file is not None and st.button(
        "Upload and index document", type="primary"
    ):
        result = api_call(
            lambda: client.upload(
                "/documents/upload",
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream",
            ),
            loading="Extracting, chunking, and indexing document…",
        )
        if result:
            st.success(
                f"{result['filename']} processed: {result['chunk_count']} chunks, "
                f"status {result['status']}."
            )
            st.rerun()

    st.subheader("Document search")
    search_columns = st.columns([4, 1])
    query = search_columns[0].text_input(
        "Search indexed passages",
        placeholder="Search for a policy, product detail, or procedure",
        label_visibility="collapsed",
    )
    search_clicked = search_columns[1].button("Search", width="stretch")
    if search_clicked:
        if not query.strip():
            st.warning("Enter a search phrase first.")
        else:
            results = api_call(
                lambda: client.get(
                    "/documents/search",
                    params={"query": query.strip(), "top_k": 8},
                ),
                loading="Searching indexed documents…",
            )
            if results is not None:
                if results:
                    for item in results:
                        page = (
                            f" · page {item['page_number']}"
                            if item["page_number"] is not None
                            else ""
                        )
                        with st.expander(
                            f"{item['filename']}{page} · score {item['score']:.3f}"
                        ):
                            st.write(item["text"])
                else:
                    empty_state(
                        "No matching passages",
                        "Index a document or try a different search.",
                    )

    st.subheader("Documents")
    documents = api_call(
        lambda: client.get("/documents", params={"limit": 500}),
        loading="Loading document registry…",
    )
    if documents is None:
        return
    if not documents:
        empty_state(
            "Your knowledge base is empty",
            "Upload an approved PDF or DOCX file to make its contents searchable.",
        )
        return
    st.dataframe(
        [
            {
                "ID": item["id"],
                "Filename": item["filename"],
                "Type": item["file_type"].upper(),
                "Status": item["status"].title(),
                "Chunks": item["chunk_count"],
                "Uploaded": item["uploaded_at"],
                "Error": item["error_message"] or "",
            }
            for item in documents
        ],
        width="stretch",
        hide_index=True,
    )
    removable = {
        f"{item['filename']} · #{item['id']}": item["id"] for item in documents
    }
    selected = st.selectbox("Document to remove", list(removable))
    confirmed = st.checkbox(
        "I understand this removes the document record and its indexed vectors.",
        key="confirm_document_removal",
    )
    if st.button(
        "Remove document",
        disabled=not confirmed,
        type="secondary",
    ):
        try:
            with st.spinner("Removing document and indexed vectors…"):
                client.delete(f"/documents/{removable[selected]}")
        except APIError as error:
            st.error(error.message)
        else:
            st.success("Document and its vectors were removed.")
            st.session_state["confirm_document_removal"] = False
            st.rerun()
