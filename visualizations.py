
import pandas as pd
import matplotlib.pyplot as plt


def plot_reliability_comparison(csv_path):

    df = pd.read_csv(csv_path)

    traditional = [
        df["correctness"].mean() * 100,

        (
            df["relevance_tfidf"].mean()
            + df["relevance_rouge"].mean()
        ) / 2 * 100,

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

    traditional_relevance = (
        df["relevance_tfidf"] + df["relevance_rouge"]
    ) / 2

    differences = [
        abs(
            df["llm_judge_correctness"].mean()
            - df["correctness"].mean()
        ) * 100,

        abs(
            df["llm_judge_relevance"].mean()
            - traditional_relevance.mean()
        ) * 100,

        abs(
            df["llm_judge_faithfulness"].mean()
            - df["faithfulness"].mean()
        ) * 100
    ]

    metrics = ["Correctness", "Relevance", "Faithfulness"]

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
