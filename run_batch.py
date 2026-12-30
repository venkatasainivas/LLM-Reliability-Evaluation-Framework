
from modules.evaluator import run_batch_evaluation


def main():

    print("Starting batch evaluation...")

    results = run_batch_evaluation()

    print("\n" + "=" * 60)
    print("BATCH EVALUATION RESULTS")
    print("=" * 60)

    print(results.to_string(index=False))

    print("\n" + "=" * 60)
    print("AVERAGE EVALUATION METRICS")
    print("=" * 60)

    print("Correctness (ROUGE-L):", results["correctness"].mean())
    print("Relevance (TF-IDF):", results["relevance_tfidf"].mean())
    print("Relevance (ROUGE-L):", results["relevance_rouge"].mean())
    print("Faithfulness (ROUGE-L):", results["faithfulness"].mean())
    print("Average Latency:", results["latency"].mean(), "seconds")

    print("\nResults saved to:")
    print("reports/batch_evaluation_results.csv")

    print("\nBatch evaluation completed successfully!")


if __name__ == "__main__":
    main()
