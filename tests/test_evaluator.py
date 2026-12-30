
from modules.evaluator import evaluate_answer


def test_evaluate_answer():

    result = evaluate_answer(
        question="What is RAG?",
        generated_answer="RAG retrieves information from external documents.",
        expected_answer="RAG retrieves information from external documents.",
        context="RAG retrieves relevant information from external documents."
    )

    assert "correctness" in result
    assert "relevance" in result
    assert "faithfulness" in result

    assert 0 <= result["correctness"] <= 1
    assert 0 <= result["relevance"] <= 1
    assert 0 <= result["faithfulness"] <= 1
