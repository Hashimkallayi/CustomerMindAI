"""Repeatable RAG evaluation, metric history and failed-case inspection."""

import plotly.express as px
import streamlit as st

from frontend.api_client import get_api_client
from frontend.components.ui import api_call, empty_state, page_header, style_figure

_METRICS = (
    "retrieval_precision",
    "retrieval_recall",
    "answer_relevance",
    "faithfulness",
    "citation_correctness",
    "context_relevance",
)


def render() -> None:
    """Run the actual configured RAG pipeline and keep metrics separate."""

    page_header(
        "RAG Evaluation Lab",
        "Measure the configured pipeline against a repeatable, versioned dataset.",
    )
    client = get_api_client()
    dataset = api_call(lambda: client.get("/evaluations/dataset"))
    if dataset is None:
        return
    st.caption(
        f"Fixed evaluation dataset · version {dataset['version']} · "
        f"{len(dataset['cases'])} cases"
    )
    with st.expander("Evaluation questions and expected sources"):
        st.dataframe(
            [
                {
                    "Question": case["question"],
                    "Expected document": case["expected_document"],
                    "Expected page": (
                        str(case["expected_page"]) if case["expected_page"] else "Any"
                    ),
                    "Reference answer": case["expected_answer"] or "",
                }
                for case in dataset["cases"]
            ],
            width="stretch",
            hide_index=True,
        )
    run_columns = st.columns([1, 4])
    top_k = run_columns[0].selectbox("Retrieval top-K", [3, 5, 8, 10], index=1)
    if run_columns[1].button("Run full evaluation", type="primary"):
        run = api_call(
            lambda: client.post("/evaluations/run", json={"top_k": top_k}),
            loading="Running retrieval, generation, and source checks…",
        )
        if run:
            st.success(
                f"Completed {len(run['cases'])} cases using "
                f"{run['provider']} / {run['model']}."
            )

    history = api_call(
        lambda: client.get("/evaluations/history", params={"limit": 100}),
        loading="Loading evaluation history…",
    )
    if history is None:
        return
    if not history["items"]:
        empty_state(
            "No evaluation runs yet",
            "Run the suite above. Results require an available LLM provider and "
            "relevant indexed documents.",
        )
        return
    runs = history["items"]
    selected = st.selectbox(
        "Evaluation run",
        range(len(runs)),
        format_func=lambda index: (
            f"{runs[index]['created_at']} · {runs[index]['provider']} / "
            f"{runs[index]['model']} · dataset v{runs[index]['dataset_version']}"
        ),
    )
    run = runs[selected]
    metrics = run["metrics"]
    metric_columns = st.columns(3)
    for column, metric in zip(metric_columns, _METRICS[:3], strict=True):
        value = metrics[metric]
        column.metric(
            metric.replace("_", " ").title(),
            f"{value:.3f}" if value is not None else "Not measured",
        )
    metric_columns_two = st.columns(3)
    for column, metric in zip(metric_columns_two, _METRICS[3:], strict=True):
        column.metric(metric.replace("_", " ").title(), f"{metrics[metric]:.3f}")
    st.caption(
        "Metrics are independent dimensions; answer relevance and faithfulness use "
        "repeatable lexical proxies and do not replace expert review."
    )

    comparison = []
    for item in runs:
        label = f"{item['provider']} · {item['model']}"
        for metric in _METRICS:
            value = item["metrics"][metric]
            if value is not None:
                comparison.append(
                    {
                        "Provider and model": label,
                        "Metric": metric.replace("_", " ").title(),
                        "Value": value,
                        "Run": item["created_at"],
                    }
                )
    if comparison:
        latest_per_provider = {}
        for entry in comparison:
            key = (entry["Provider and model"], entry["Metric"])
            if (
                key not in latest_per_provider
                or entry["Run"] > latest_per_provider[key]["Run"]
            ):
                latest_per_provider[key] = entry
        figure = px.bar(
            list(latest_per_provider.values()),
            x="Metric",
            y="Value",
            color="Provider and model",
            barmode="group",
            title="Latest metric comparison by provider and model",
            range_y=[0, 1],
            color_discrete_sequence=["#168dbb", "#7488bb", "#74aa91"],
        )
        style_figure(figure)
        st.plotly_chart(figure, width="stretch")

    st.subheader("Per-question results")
    st.dataframe(
        [
            {
                "Question": case["question"],
                "Retrieval precision": case["retrieval_precision"],
                "Retrieval recall": case["retrieval_recall"],
                "Answer relevance": case["answer_relevance"],
                "Faithfulness": case["faithfulness"],
                "Citation correctness": case["citation_correctness"],
                "Context relevance": case["context_relevance"],
            }
            for case in run["cases"]
        ],
        width="stretch",
        hide_index=True,
    )
    failures = [
        case
        for case in run["cases"]
        if case["retrieval_recall"] < 1
        or case["citation_correctness"] < 1
        or case["faithfulness"] < 0.5
    ]
    st.subheader("Cases for review")
    if failures:
        st.dataframe(
            [
                {
                    "Question": case["question"],
                    "Retrieved sources": ", ".join(case["retrieved_documents"]),
                    "Cited sources": ", ".join(case["cited_documents"]),
                    "Retrieval recall": case["retrieval_recall"],
                    "Citation correctness": case["citation_correctness"],
                    "Reason": "Retrieval miss, incorrect source, or low lexical support",
                }
                for case in failures
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.success("No cases met the configured failure review thresholds.")
