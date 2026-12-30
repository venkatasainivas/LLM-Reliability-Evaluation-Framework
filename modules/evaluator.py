
import time
from pathlib import Path

import pandas as pd

from modules.metrics import (
    calculate_correctness,
    calculate_relevance,
    calculate_faithfulness,
    calculate_relevance_rouge
)

from modules.rag_pipeline import run_rag_pipeline
from modules.llm_judge import evaluate_with_llm_judge

from modules.database import (
    create_evaluation_table,
    save_evaluation
)


def evaluate_answer(
    question,
    generated_answer,
    expected_answer,
    context
):
    """
    Evaluate an answer using traditional lexical metrics.
    """

    correctness = calculate_correctness(
        generated_answer,
        expected_answer
    )

    relevance_tfidf = calculate_relevance(
        question,
        generated_answer
    )

    relevance_rouge = calculate_relevance_rouge(
        question,
        generated_answer
    )

    faithfulness = calculate_faithfulness(
        generated_answer,
        context
    )

    return {
        "correctness": correctness,
        "relevance": relevance_tfidf,
        "faithfulness": faithfulness,
        "correctness_rouge": correctness,
        "relevance_tfidf": relevance_tfidf,
        "relevance_rouge": relevance_rouge,
        "faithfulness_rouge": faithfulness
    }


def run_batch_evaluation():
    """
    Run RAG evaluation and LLM-as-a-Judge evaluation
    for every question in the evaluation dataset.
    """

    dataset_path = Path("data/evaluation_dataset.csv")
    results_path = Path("reports/batch_evaluation_results.csv")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    dataset = pd.read_csv(dataset_path)

    required_columns = ["question", "expected_answer"]

    for column in required_columns:
        if column not in dataset.columns:
            raise ValueError(
                f"Missing required dataset column: {column}"
            )

    results_path.parent.mkdir(parents=True, exist_ok=True)

    results = []

    create_evaluation_table()

    total_questions = len(dataset)

    for index, row in dataset.iterrows():

        question = str(row["question"])
        expected_answer = str(row["expected_answer"])

        print(
            f"\nEvaluating question {index + 1}/{total_questions}"
        )

        start_time = time.time()

        # Step 1: Generate an answer using the RAG pipeline
        rag_result = run_rag_pipeline(question)

        
        generated_answer = rag_result["answer"]
        context = rag_result["context"]

# Convert retrieved context into a string
        if isinstance(context, list):
            context = "\n".join(
                str(item.get("text", item.get("content", "")))
                if isinstance(item, dict)
                else str(item)
                for item in context
            )

        elif context is None:
            context = ""

        elif not isinstance(context, str):
            context = str(context)


        # Step 2: Calculate traditional evaluation metrics
        traditional_scores = evaluate_answer(
            question,
            generated_answer,
            expected_answer,
            context
        )

        # Step 3: Evaluate using the LLM Judge
        try:
            judge_scores = evaluate_with_llm_judge(
                question=question,
                generated_answer=generated_answer,        
                expected_answer=expected_answer,
                context=context
            )

            judge_error = None

        except Exception as error:
            print(f"LLM Judge failed: {error}")

            judge_scores = {
                "correctness": None,
                "relevance": None,
                "faithfulness": None,
                "explanation": "LLM Judge evaluation failed."
            }

            judge_error = str(error)

        # Step 4: Calculate total evaluation latency
        latency = time.time() - start_time

        # Step 5: Store all evaluation results
        result = {
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,

            "correctness": traditional_scores["correctness"],
            "relevance_tfidf": traditional_scores["relevance_tfidf"],
            "relevance_rouge": traditional_scores["relevance_rouge"],
            "faithfulness": traditional_scores["faithfulness"],

            "llm_judge_correctness": judge_scores["correctness"],
            "llm_judge_relevance": judge_scores["relevance"],
            "llm_judge_faithfulness": judge_scores["faithfulness"],
            "llm_judge_explanation": judge_scores["explanation"],
            "llm_judge_error": judge_error,
            "latency": latency
        }

        results.append(result)
        pd.DataFrame(results).to_csv(results_path, index=False)

        # Step 6: Save traditional metrics to SQLite
        save_evaluation(
            question=question,
            expected_answer=expected_answer,
            generated_answer=generated_answer,
            correctness=traditional_scores["correctness"],
            relevance=traditional_scores["relevance"],
            faithfulness=traditional_scores["faithfulness"],
            latency=latency
        )

        print("Question completed successfully.")
        time.sleep(5)

    # Step 7: Convert results into a DataFrame
    results_df = pd.DataFrame(results)

    # Step 8: Save results as a CSV file
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 50)
    print("BATCH EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 50)

    print(f"Total questions evaluated: {len(results_df)}")
    print(f"Results saved to: {results_path}")

    return results_df
