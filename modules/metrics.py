
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def calculate_similarity(text1: str, text2: str) -> float:
    """
    Calculate similarity between two text strings.
    Returns a score between 0 and 1.
    """

    if not text1.strip() or not text2.strip():
        return 0.0

    vectorizer = TfidfVectorizer()

    try:
        vectors = vectorizer.fit_transform([text1, text2])
        score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

        return float(max(0.0, min(1.0, score)))

    except ValueError:
        return 0.0



from rouge_score import rouge_scorer


def calculate_correctness(
    generated_answer: str,
    expected_answer: str
) -> float:

    if not generated_answer.strip() or not expected_answer.strip():
        return 0.0

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(
        expected_answer,
        generated_answer
    )

    return float(scores["rougeL"].fmeasure)



def calculate_relevance(
    question: str,
    generated_answer: str
) -> float:
    """
    Measure how relevant the answer is to the question.
    """

    return calculate_similarity(
        question,
        generated_answer
    )



from rouge_score import rouge_scorer


def calculate_faithfulness(
    generated_answer: str,
    context: str
) -> float:

    if not generated_answer.strip() or not context.strip():
        return 0.0

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(
        context,
        generated_answer
    )

    return float(scores["rougeL"].recall)


def calculate_relevance_rouge(
    question: str,
    generated_answer: str
) -> float:

    if not question.strip() or not generated_answer.strip():
        return 0.0

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(
        generated_answer,
        question
    )

    return float(scores["rougeL"].precision)

