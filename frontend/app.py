import os

import httpx
import streamlit as st

from services.backend_client import (
    ModelResult,
    create_experiment,
    get_experiment,
    get_experiments,
    get_backend_health,
    get_models,
    wait_for_experiment,
)
from services.quality_score import (
    DEFAULT_QUALITY_WEIGHTS,
    QUALITY_METRICS,
    answer_quality_score,
)

st.set_page_config(page_title="DigitalOcean Model Arena", layout="wide")
st.title("DigitalOcean Model Arena")
st.write("Compare language models side by side.")

backend_url = os.getenv("BACKEND_URL", "http://localhost:8000")

st.sidebar.header("Answer quality weights")
st.sidebar.caption("Relative weights are normalized automatically.")
quality_weights = {
    metric: st.sidebar.slider(
        f"{metric.replace('_', ' ').title()} weight",
        min_value=0,
        max_value=100,
        value=DEFAULT_QUALITY_WEIGHTS[metric],
        step=5,
    )
    for metric in QUALITY_METRICS
}
if not any(quality_weights.values()):
    st.sidebar.warning("Set at least one quality weight above zero.")

@st.cache_data(ttl=30)
def load_backend_health(base_url: str) -> dict[str, str]:
    return get_backend_health(base_url)


@st.cache_data(ttl=60, show_spinner="Loading available models...")
def load_models(base_url: str) -> list[str]:
    return get_models(base_url)


@st.cache_data(ttl=10)
def load_experiments(base_url: str) -> list[dict[str, object]]:
    return get_experiments(base_url)


def backend_error_message(error: Exception) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        try:
            payload = error.response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
            return payload["detail"]
        return f"Backend returned HTTP {error.response.status_code}"
    return str(error)


try:
    health = load_backend_health(backend_url)
except (httpx.HTTPError, ValueError) as error:
    st.error(f"Backend health check failed at {backend_url}: {backend_error_message(error)}")
    st.stop()

try:
    model_ids = load_models(backend_url)
except (httpx.HTTPError, ValueError) as error:
    st.error(f"Could not load the model catalog from {backend_url}/models: {backend_error_message(error)}")
    st.stop()

try:
    experiments = load_experiments(backend_url)
except (httpx.HTTPError, ValueError) as error:
    experiments = []
    st.sidebar.error(f"Could not load experiment history: {backend_error_message(error)}")

st.sidebar.header("Experiment history")
if not experiments:
    st.sidebar.caption("Your experiments will appear here.")
else:
    experiment_options = {
        f"{item['created_at'][:19].replace('T', ' ')} · {item['status']} · "
        f"{item['prompt'][:48] or '(empty prompt)'}": item
        for item in experiments
    }
    selected_history_label = st.sidebar.selectbox(
        "Past experiments", options=list(experiment_options)
    )
    if st.sidebar.button("View results", key="view_history"):
        selected_experiment = experiment_options[selected_history_label]
        try:
            snapshot = get_experiment(backend_url, selected_experiment["id"])
            st.session_state["experiment_id"] = snapshot["id"]
            st.session_state["comparison_results"] = snapshot["results"] or []
            st.session_state["history_prompt"] = snapshot["prompt"]
            st.session_state["history_error"] = snapshot["error"]
            st.rerun()
        except (httpx.HTTPError, ValueError) as error:
            st.sidebar.error(f"Could not load experiment: {backend_error_message(error)}")

# st.success(f"Backend status: {health['status']}")
if len(model_ids) < 2:
    st.warning("At least two available models are required to compare.")
    st.stop()

with st.form("compare_models_form"):
    selected_model_ids = st.multiselect(
        "Available models",
        options=model_ids,
        default=[],
        max_selections=6,
        help="Select between two and six models to compare.",
    )
    prompt = st.text_area("Prompt", height=120, placeholder="Enter a prompt...")
    compare_clicked = st.form_submit_button(
        "Compare models",
        type="primary",
        disabled=len(model_ids) < 2,
    )

if compare_clicked:
    st.session_state.pop("comparison_results", None)
    st.session_state.pop("history_prompt", None)
    st.session_state.pop("history_error", None)
    if not prompt.strip():
        st.error("Enter a prompt before comparing.")
    elif len(selected_model_ids) < 2:
        st.error("Select at least two models to compare.")
    else:
        with st.spinner("Comparing selected models..."):
            try:
                experiment_id = create_experiment(
                    backend_url,
                    prompt.strip(),
                    selected_model_ids,
                )
                st.session_state["experiment_id"] = experiment_id
                st.session_state["comparison_results"] = wait_for_experiment(
                    backend_url, experiment_id
                )
            except (httpx.HTTPError, ValueError) as error:
                st.error(f"Comparison failed: {backend_error_message(error)}")
            except (RuntimeError, TimeoutError) as error:
                st.error(f"Experiment failed: {error}")

metric_labels = {
    "relevance": "Answer relevance",
    "accuracy": "Answer accuracy",
    "conciseness": "Conciseness",
}

results: list[ModelResult] | None = st.session_state.get("comparison_results")
if results or st.session_state.get("history_error"):
    st.subheader("Comparison results")
    if st.session_state.get("history_prompt"):
        st.markdown("**Prompt**")
        st.write(st.session_state["history_prompt"])
    if st.session_state.get("history_error"):
        st.error(st.session_state["history_error"])
    experiment_id = st.session_state.get("experiment_id")
    if experiment_id:
        st.caption(f"Experiment ID: `{experiment_id}`")

    sort_options = (
        "Answer quality (highest first)",
        "Relevance (highest first)",
        "Accuracy (highest first)",
        "Conciseness (highest first)",
        "Latency (lowest first)",
        "Token count (lowest first)",
        "Cost (lowest first)",
    )
    st.markdown("#### Model details")
    detail_sort_by = st.selectbox(
        "Order model details by",
        options=sort_options,
        index=0,
        key="details_sort_by",
    )

    sort_metrics = {
        sort_options[1]: ("relevance", True),
        sort_options[2]: ("accuracy", True),
        sort_options[3]: ("conciseness", True),
        sort_options[4]: ("latency", False),
        sort_options[5]: ("total_tokens", False),
        sort_options[6]: ("cost", False),
    }

    def ordered_results(
        sort_by: str,
    ) -> list[ModelResult]:
        def result_sort_key(result: ModelResult) -> tuple[bool, float, str]:
            metrics = result["metrics"]
            if sort_by == sort_options[0]:
                value = (
                    answer_quality_score(metrics, quality_weights)
                    if any(quality_weights.values())
                    else None
                )
                descending = True
            else:
                metric, descending = sort_metrics[sort_by]
                value = metrics[metric]

            numeric_value = float(value) if value is not None else 0.0
            return (
                value is None,
                -numeric_value if descending else numeric_value,
                result["model_id"],
            )

        return sorted(results, key=result_sort_key)

    detail_results = ordered_results(detail_sort_by)

    def render_model_content(result: ModelResult) -> None:
        metrics = result["metrics"]
        score = (
            answer_quality_score(metrics, quality_weights)
            if any(quality_weights.values())
            else None
        )
        if result["error"]:
            st.error(result["error"])

        evaluation = result["evaluation"]
        if evaluation:
            st.caption(f"Judge model: `{evaluation['judge_model_id']}`")
            if evaluation["pointwise_error"]:
                st.warning(evaluation["pointwise_error"])
            if evaluation["listwise"]:
                listwise_scores = " · ".join(
                    f"{metric_labels[metric]}: "
                    f"{evaluation['listwise'][metric]:.1f}"
                    for metric in QUALITY_METRICS
                )
                st.caption(f"Listwise scores: {listwise_scores}")
            elif evaluation["listwise_error"]:
                st.caption(evaluation["listwise_error"])

        latency = metrics["latency"]
        token_count = metrics["total_tokens"]
        cost = metrics["cost"]
        relevance = (
            f"{metrics['relevance']:.1f}"
            if metrics["relevance"] is not None
            else "—"
        )
        accuracy = (
            f"{metrics['accuracy']:.1f}"
            if metrics["accuracy"] is not None
            else "—"
        )
        conciseness = (
            f"{metrics['conciseness']:.1f}"
            if metrics["conciseness"] is not None
            else "—"
        )
        st.caption(
            f"Quality: {f'{score:.1f} / 100' if score is not None else 'Pending'} · "
            f"Relevance: {relevance} · Accuracy: {accuracy} · "
            f"Conciseness: {conciseness}"
        )
        st.caption(
            "Inference: "
            f"{f'{latency:.0f} ms' if latency is not None else '—'} latency · "
            f"{f'{token_count:,}' if token_count is not None else '—'} tokens · "
            f"{f'${cost:.6f}' if cost is not None else 'cost pending'}"
        )
        st.markdown("**Answer**")
        if result["output"] is None:
            st.info("No answer was returned for this model.")
        else:
            st.write(result["output"])

    if 2 <= len(detail_results) <= 3:
        detail_columns = st.columns(len(detail_results))
        for column, result in zip(detail_columns, detail_results):
            with column:
                st.subheader(result["model_id"])
                render_model_content(result)
    else:
        for result in detail_results:
            score = (
                answer_quality_score(result["metrics"], quality_weights)
                if any(quality_weights.values())
                else None
            )
            quality_label = f"{score:.1f} / 100" if score is not None else "Pending"
            with st.expander(f"{result['model_id']} · Quality {quality_label}"):
                render_model_content(result)

    st.markdown("#### Comparison table")
    table_sort_by = st.selectbox(
        "Order table by",
        options=sort_options,
        index=0,
        key="table_sort_by",
    )
    table_results = ordered_results(table_sort_by)
    summary_rows = []
    for result in table_results:
        metrics = result["metrics"]
        score = (
            answer_quality_score(metrics, quality_weights)
            if any(quality_weights.values())
            else None
        )
        summary_rows.append(
            {
                "Model": result["model_id"],
                "Quality (/100)": f"{score:.1f}" if score is not None else "Pending",
                "Relevance": (
                    f"{metrics['relevance']:.1f}"
                    if metrics["relevance"] is not None
                    else "—"
                ),
                "Accuracy": (
                    f"{metrics['accuracy']:.1f}"
                    if metrics["accuracy"] is not None
                    else "—"
                ),
                "Conciseness": (
                    f"{metrics['conciseness']:.1f}"
                    if metrics["conciseness"] is not None
                    else "—"
                ),
                "Latency": (
                    f"{metrics['latency']:.0f} ms"
                    if metrics["latency"] is not None
                    else "—"
                ),
                "Tokens": (
                    f"{metrics['total_tokens']:,}"
                    if metrics["total_tokens"] is not None
                    else "—"
                ),
                "Cost": (
                    f"${metrics['cost']:.6f}"
                    if metrics["cost"] is not None
                    else "Pending"
                ),
                "Status": "Error" if result["error"] else "OK",
            }
        )
    st.dataframe(summary_rows, hide_index=True, width="stretch")
