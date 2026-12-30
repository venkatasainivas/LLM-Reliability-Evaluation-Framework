
def generate_answer(question: str) -> str:
    """
    Generate a demo answer based on the user's question.
    This is a rule-based prototype, not a real LLM.
    """

    question = question.lower().strip()

    knowledge_base = {
        "artificial intelligence": (
            "Artificial Intelligence (AI) is a field of "
            "computer science that focuses on creating "
            "machines capable of performing tasks that "
            "normally require human intelligence."
        ),

        "machine learning": (
            "Machine Learning is a branch of Artificial "
            "Intelligence that enables computers to learn "
            "patterns from data and make predictions "
            "without being explicitly programmed for "
            "every task."
        ),

        "large language model": (
            "A Large Language Model (LLM) is an AI model "
            "trained on large amounts of text data to "
            "understand and generate human language."
        ),

        "rag": (
            "Retrieval-Augmented Generation (RAG) is a "
            "technique that retrieves relevant information "
            "from external documents and provides it as "
            "context to a language model before generating "
            "an answer."
        )
    }

    for keyword, answer in knowledge_base.items():
        if keyword in question:
            return answer

    return (
        "This question is not available in the current "
        "demo knowledge base. Please try a question about "
        "Artificial Intelligence, Machine Learning, "
        "Large Language Models, or RAG."
    )
