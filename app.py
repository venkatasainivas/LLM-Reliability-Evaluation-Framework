
import streamlit as st
import pandas as pd
import time

from pathlib import Path
from dashboard.visualizations import create_llm_judge_comparison_chart
from modules.rag_pipeline import run_rag_pipeline
from modules.evaluator import (
    evaluate_answer,
    run_batch_evaluation
)

from modules.database import (
    create_evaluation_table,
    get_evaluation_history
)

from dashboard.visualizations import (
    create_metrics_chart,
    create_latency_chart
)


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="LLM Reliability Evaluation",
    page_icon="🤖",
    layout="wide"
)


# -----------------------------------
# PROJECT TITLE
# -----------------------------------

st.title("LLM Reliability Evaluation Framework")

st.write(
    "An Automated Evaluation Framework for Assessing "
    "the Reliability of Large Language Model-Based "
    "Question Answering Systems."
)

st.divider()


# -----------------------------------
# DATABASE INITIALIZATION
# -----------------------------------

create_evaluation_table()


# -----------------------------------
# SINGLE QUESTION EVALUATION
# -----------------------------------

st.header("Ask a Question")

question = st.text_area(
    "Enter your question:",
    placeholder="What is Retrieval Augmented Generation?"
)

expected_answer = st.text_area(
    "Enter the expected/reference answer:",
    placeholder="Enter the reference answer here..."
)

if st.button("Generate and Evaluate Answer"):

    if not question.strip():
        st.warning("Please enter a question.")

    elif not expected_answer.strip():
        st.warning("Please enter an expected answer.")

    else:

        try:

            with st.spinner("Generating answer using RAG..."):

                start_time = time.time()

                rag_result = run_rag_pipeline(question)

                end_time = time.time()

                latency = end_time - start_time

            generated_answer = rag_result["answer"]

            context = "\n\n".join(
                rag_result["context"]
            )

            evaluation = evaluate_answer(
                question=question,
                generated_answer=generated_answer,
                expected_answer=expected_answer,
                context=context
            )

            st.subheader("Generated Answer")

            st.write(generated_answer)

            st.subheader("Retrieved Context")

            if context:
                st.write(context)
            else:
                st.info("No relevant context retrieved.")

            st.subheader("Evaluation Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Correctness (ROUGE-L)",
                    f"{evaluation['correctness_rouge'] * 100:.2f}%"
                )

                st.metric(
                    "Relevance (TF-IDF)",
                    f"{evaluation['relevance_tfidf'] * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Relevance (ROUGE-L)",
                    f"{evaluation['relevance_rouge'] * 100:.2f}%"
                )

                st.metric(
                    "Faithfulness (ROUGE-L)",
                    f"{evaluation['faithfulness_rouge'] * 100:.2f}%"
                )

            st.metric(
                "Response Latency",
                f"{latency:.2f} seconds"
            )

        except Exception as e:

            st.error(
                f"Evaluation failed: {str(e)}"
            )


st.divider()


# -----------------------------------
# BATCH EVALUATION
# -----------------------------------

st.header("Batch Evaluation")

st.write(
    "Evaluate all questions from your evaluation dataset."
)

if st.button("Run Batch Evaluation", type="primary"):

    try:

        with st.spinner(
            "Running batch evaluation. Please wait..."
        ):

            results = run_batch_evaluation()

        st.success(
            f"Batch evaluation completed! "
            f"{len(results)} questions processed."
        )

        st.rerun()

    except Exception as e:

        st.error(
            f"Batch evaluation failed: {str(e)}"
        )


st.divider()


# -----------------------------------
# BATCH RESULTS DASHBOARD
# -----------------------------------

st.header("Batch Evaluation Dashboard")

RESULTS_PATH = Path(
    "reports/batch_evaluation_results.csv"
)

if RESULTS_PATH.exists():

    results_df = pd.read_csv(RESULTS_PATH)

    if not results_df.empty:

        st.subheader("Average Evaluation Metrics")

        metric_columns = [
            "correctness",
            "relevance_tfidf",
            "relevance_rouge",
            "faithfulness"
        ]

        available_metrics = [
            column for column in metric_columns
            if column in results_df.columns
        ]

        columns = st.columns(len(available_metrics))

        metric_labels = {
            "correctness": "Correctness (ROUGE-L)",
            "relevance_tfidf": "Relevance (TF-IDF)",
            "relevance_rouge": "Relevance (ROUGE-L)",
            "faithfulness": "Faithfulness (ROUGE-L)"
        }

        for index, metric in enumerate(available_metrics):

            average_score = (
                results_df[metric].mean() * 100
            )

            columns[index].metric(
                metric_labels[metric],
                f"{average_score:.2f}%"
            )

        if "latency" in results_df.columns:

            st.metric(
                "Average Response Latency",
                f"{results_df['latency'].mean():.2f} seconds"
            )

        st.divider()

        st.subheader("Reliability Metrics Chart")

        metrics_chart = create_metrics_chart(
            results_df
        )

        st.plotly_chart(
            metrics_chart,
            width="stretch"
        )

        st.divider()

        st.subheader("Response Latency Chart")

        if "latency" in results_df.columns:

            latency_chart = create_latency_chart(
                results_df
            )

            st.plotly_chart(
                latency_chart,
                width="stretch"
            )

        st.divider()

        st.subheader("Detailed Batch Evaluation Results")

        st.dataframe(
            results_df,
            width="stretch"
        )

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Evaluation Results",
            data=csv_data,
            file_name="batch_evaluation_results.csv",
            mime="text/csv"
        )

    else:

        st.info("The batch evaluation CSV is empty.")

else:

    st.info(
        "No batch evaluation results found. "
        "Run batch evaluation to generate results."
    )


st.divider()


# -----------------------------------
# SQLITE EVALUATION HISTORY
# -----------------------------------

st.header("Evaluation History")

try:

    history_df = get_evaluation_history()

    if not history_df.empty:

        st.write(
            "Previously saved evaluation records:"
        )

        st.dataframe(
            history_df,
            width="stretch"
        )

        st.metric(
            "Total Historical Evaluations",
            len(history_df)
        )

    else:

        st.info(
            "No evaluation history available yet."
        )

except Exception as e:

    st.error(
        f"Could not load evaluation history: {str(e)}"
    )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "LLM Reliability Evaluation Framework | "
    "MTech CSE - Artificial Intelligence and Machine Learning"
)

# LLM Judge Comparison Dashboard

st.subheader("LLM Judge Evaluation")

judge_columns = [
    "llm_judge_correctness",
    "llm_judge_relevance",
    "llm_judge_faithfulness"
]

if all(column in results_df.columns for column in judge_columns):

    comparison_chart = create_llm_judge_comparison_chart(
        results_df
    )

    st.plotly_chart(
        comparison_chart,
        width="stretch"
    )

    st.subheader("LLM Judge Scores")

    st.dataframe(
        results_df[
            [
                "question",
                "llm_judge_correctness",
                "llm_judge_relevance",
                "llm_judge_faithfulness"
            ]
        ],
        width="stretch"
    )

    st.subheader("LLM Judge Explanations")

    for _, row in results_df.iterrows():
        with st.expander(row["question"]):
            st.write(row["llm_judge_explanation"])

else:
    st.info(
        "LLM Judge results are not available. "
        "Run batch evaluation first."
    )
