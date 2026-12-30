
import plotly.express as px


def create_metrics_chart(results_df):

    metrics = [
        "correctness",
        "relevance_tfidf",
        "relevance_rouge",
        "faithfulness"
    ]

    available_metrics = [
        metric for metric in metrics
        if metric in results_df.columns
    ]

    average_scores = (
        results_df[available_metrics]
        .mean()
        .reset_index()
    )

    average_scores.columns = ["Metric", "Score"]

    average_scores["Score"] = (
        average_scores["Score"] * 100
    )

    metric_labels = {
        "correctness": "Correctness (ROUGE-L)",
        "relevance_tfidf": "Relevance (TF-IDF)",
        "relevance_rouge": "Relevance (ROUGE-L)",
        "faithfulness": "Faithfulness (ROUGE-L)"
    }

    average_scores["Metric"] = (
        average_scores["Metric"].map(metric_labels)
    )

    figure = px.bar(
        average_scores,
        x="Metric",
        y="Score",
        title="Average Reliability Evaluation Scores",
        labels={
            "Metric": "Evaluation Metric",
            "Score": "Score (%)"
        },
        text_auto=".2f"
    )

    figure.update_layout(
        yaxis_range=[0, 100],
        xaxis_tickangle=-15
    )

    return figure


def create_latency_chart(results_df):

    figure = px.bar(
        results_df,
        x="question",
        y="latency",
        title="Response Latency by Question",
        labels={
            "question": "Question",
            "latency": "Latency (seconds)"
        }
    )

    figure.update_layout(
        xaxis_tickangle=-45
    )

    return figure

import plotly.graph_objects as go


def create_llm_judge_comparison_chart(results_df):
    """
    Compare traditional evaluation metrics
    with LLM-as-a-Judge scores.
    """

    traditional_metrics = [
        results_df["correctness"].mean(),
        results_df["relevance_rouge"].mean(),
        results_df["faithfulness"].mean()
    ]

    judge_metrics = [
        results_df["llm_judge_correctness"].mean(),
        results_df["llm_judge_relevance"].mean(),
        results_df["llm_judge_faithfulness"].mean()
    ]

    categories = [
        "Correctness",
        "Relevance",
        "Faithfulness"
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Traditional Metrics",
            x=categories,
            y=traditional_metrics
        )
    )

    fig.add_trace(
        go.Bar(
            name="LLM Judge",
            x=categories,
            y=judge_metrics
        )
    )

    fig.update_layout(
        title="Traditional Metrics vs LLM Judge",
        xaxis_title="Evaluation Dimensions",
        yaxis_title="Average Score",
        yaxis=dict(range=[0, 1]),
        barmode="group",
        template="plotly_white"
    )

    return fig

import pandas as pd
import matplotlib.pyplot as plt


def plot_reliability_comparison(csv_path):

    df = pd.read_csv(csv_path)

    traditional = [
        df["correctness"].mean() * 100,
        (
            (df["relevance_tfidf"].mean()
             + df["relevance_rouge"].mean()) / 2
        ) * 100,
        df["faithfulness"].mean() * 100
    ]

    judge = [
        df["llm_judge_correctness"].mean() * 100,
        df["llm_judge_relevance"].mean() * 100,
        df["llm_judge_faithfulness"].mean() * 100
    ]

    metrics = ["Correctness", "Relevance", "Faithfulness"]

    x = range(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        [i - width / 2 for i in x],
        traditional,
        width,
        label="Traditional Evaluation"
    )

    ax.bar(
        [i + width / 2 for i in x],
        judge,
        width,
        label="LLM Judge"
    )

    ax.set_ylabel("Average Score (%)")
    ax.set_title("Traditional Evaluation vs LLM Judge")
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 110)
    ax.legend()

    plt.tight_layout()
    plt.show()


def plot_disagreement_analysis(csv_path):

    df = pd.read_csv(csv_path)

    df["traditional_relevance"] = (
        df["relevance_tfidf"]
        + df["relevance_rouge"]
    ) / 2

    metrics = ["Correctness", "Relevance", "Faithfulness"]

    differences = [
        abs(
            df["llm_judge_correctness"].mean()
            - df["correctness"].mean()
        ) * 100,

        abs(
            df["llm_judge_relevance"].mean()
            - df["traditional_relevance"].mean()
        ) * 100,

        abs(
            df["llm_judge_faithfulness"].mean()
            - df["faithfulness"].mean()
        ) * 100
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(metrics, differences)

    plt.ylabel("Average Absolute Score Difference (%)")
    plt.title("Evaluation Method Disagreement")
    plt.ylim(0, 110)

    plt.tight_layout()
    plt.show()


def plot_failure_distribution(failure_csv):

    df = pd.read_csv(failure_csv)

    issue_counts = {
        "Low correctness": 0,
        "Low relevance": 0,
        "Low faithfulness": 0
    }

    if not df.empty:

        for issues in df["Identified Issues"].dropna():

            for issue in issue_counts:

                if issue in issues:
                    issue_counts[issue] += 1

    plt.figure(figsize=(8, 5))

    plt.bar(
        list(issue_counts.keys()),
        list(issue_counts.values())
    )

    plt.ylabel("Number of Failure Cases")
    plt.title("Failure Distribution by Evaluation Metric")
    plt.xticks(rotation=15)

    plt.tight_layout()
    plt.show()
