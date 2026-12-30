
from modules.metrics import (
    calculate_similarity,
    calculate_correctness,
    calculate_relevance,
    calculate_faithfulness
)


def test_similarity():
    score = calculate_similarity(
        "Artificial intelligence",
        "Artificial intelligence"
    )
    assert score > 0.9


def test_correctness():
    score = calculate_correctness(
        "AI is a field of computer science.",
        "AI is a field of computer science."
    )
    assert score > 0.9


def test_relevance():
    score = calculate_relevance(
        "What is machine learning?",
        "Machine learning is a branch of AI."
    )
    assert score > 0


def test_faithfulness():
    score = calculate_faithfulness(
        "RAG retrieves information from documents.",
        "RAG retrieves relevant information from external documents."
    )
    assert score > 0

from modules.metrics import calculate_correctness


def test_correctness_with_similar_answers():
    expected = "Machine learning enables computers to learn from data."

    generated = "Machine learning allows computers to learn from data."

    score = calculate_correctness(generated, expected)

    assert 0.0 <= score <= 1.0
    assert score > 0.5


def test_correctness_with_empty_answer():
    score = calculate_correctness("", "Machine learning")

    assert score == 0.0


from modules.metrics import calculate_faithfulness


def test_faithfulness_with_matching_context():
    context = "RAG combines retrieval with language generation."

    generated = "RAG combines retrieval with language generation."

    score = calculate_faithfulness(generated, context)

    assert 0.0 <= score <= 1.0
    assert score > 0.5


def test_faithfulness_with_empty_context():
    score = calculate_faithfulness("Some answer", "")

    assert score == 0.0


from modules.metrics import calculate_relevance_rouge


def test_relevance_rouge_with_matching_words():
    question = "What is machine learning?"

    answer = "Machine learning helps computers learn from data."

    score = calculate_relevance_rouge(question, answer)

    assert 0.0 <= score <= 1.0
    assert score > 0.0


def test_relevance_rouge_with_empty_question():
    score = calculate_relevance_rouge("", "Some answer")

    assert score == 0.0
