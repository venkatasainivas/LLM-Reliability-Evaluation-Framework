
import pandas as pd


def analyze_reliability(csv_path):

    df = pd.read_csv(csv_path)

    traditional_correctness = df["correctness"].mean()

    traditional_relevance = (
        df["relevance_tfidf"].mean()
        + df["relevance_rouge"].mean()
    ) / 2

    traditional_faithfulness = df["faithfulness"].mean()

    comparison = pd.DataFrame({
        "Metric": ["Correctness", "Relevance", "Faithfulness"],
        "Traditional Evaluation": [
            traditional_correctness,
            traditional_relevance,
            traditional_faithfulness
        ],
        "LLM Judge": [
            df["llm_judge_correctness"].mean(),
            df["llm_judge_relevance"].mean(),
            df["llm_judge_faithfulness"].mean()
        ]
    })

    comparison["Traditional Evaluation"] *= 100
    comparison["LLM Judge"] *= 100

    comparison["Difference"] = (
        comparison["LLM Judge"]
        - comparison["Traditional Evaluation"]
    )

    return comparison.round(2)


def identify_disagreements(csv_path):

    df = pd.read_csv(csv_path)

    df["traditional_relevance"] = (
        df["relevance_tfidf"]
        + df["relevance_rouge"]
    ) / 2

    comparisons = {
        "correctness": ("correctness", "llm_judge_correctness"),
        "relevance": ("traditional_relevance", "llm_judge_relevance"),
        "faithfulness": ("faithfulness", "llm_judge_faithfulness")
    }

    results = []

    for metric, columns in comparisons.items():

        traditional_col, judge_col = columns

        for _, row in df.iterrows():

            traditional_score = row[traditional_col]
            judge_score = row[judge_col]

            difference = abs(judge_score - traditional_score)

            status = (
                "High disagreement"
                if difference >= 0.30
                else "Low disagreement"
            )

            results.append({
                "Question": row["question"],
                "Metric": metric,
                "Traditional Score": round(traditional_score * 100, 2),
                "LLM Judge Score": round(judge_score * 100, 2),
                "Score Difference": round(difference * 100, 2),
                "Status": status
            })

    return pd.DataFrame(results)


def print_disagreement_analysis(csv_path):

    results = identify_disagreements(csv_path)

    print("\n===== DISAGREEMENT ANALYSIS =====\n")
    print(results.to_string(index=False))

    print("\n===== HIGH DISAGREEMENT CASES =====\n")

    high_disagreements = results[
        results["Status"] == "High disagreement"
    ]

    print(high_disagreements.to_string(index=False))

    print("\n===== SUMMARY =====")
    print("Total comparisons:", len(results))
    print("High disagreements:", len(high_disagreements))

    return results


def analyze_failure_cases(csv_path):

    df = pd.read_csv(csv_path)

    # Calculate combined relevance
    df["combined_relevance"] = (
        df["relevance_tfidf"]
        + df["relevance_rouge"]
    ) / 2

    failure_cases = []

    for _, row in df.iterrows():

        issues = []

        if row["correctness"] < 0.30:
            issues.append("Low correctness")

        if row["combined_relevance"] < 0.20:
            issues.append("Low relevance")

        if row["faithfulness"] < 0.20:
            issues.append("Low faithfulness")

        if issues:

            failure_cases.append({
                "Question": row["question"],
                "Generated Answer": row["generated_answer"],
                "Correctness": round(
                    row["correctness"] * 100, 2
                ),
                "Relevance": round(
                    row["combined_relevance"] * 100, 2
                ),
                "Faithfulness": round(
                    row["faithfulness"] * 100, 2
                ),
                "Identified Issues": ", ".join(issues)
            })

    failures_df = pd.DataFrame(failure_cases)

    print("\n===== FAILURE CASE ANALYSIS =====\n")

    if failures_df.empty:
        print("No failure cases identified.")
    else:
        print(failures_df.to_string(index=False))

    print("\nTotal questions:", len(df))
    print("Failure cases:", len(failures_df))

    return failures_df

if __name__ == "__main__":

    csv_path = "reports/batch_evaluation_results.csv"
    failures = analyze_failure_cases(csv_path)

    failures.to_csv(
        "reports/failure_cases.csv",
        index=False
    )

    print("\nFailure report saved successfully!")
    print("\n===== RELIABILITY ANALYSIS =====\n")
    print(analyze_reliability(csv_path).to_string(index=False))

    print_disagreement_analysis(csv_path)
