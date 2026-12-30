
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def retrieve_relevant_chunks(chunks, question, top_k=2):
    """
    Retrieve relevant topic-aware chunks using TF-IDF
    and cosine similarity.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not chunks:
        return []

    # Support both dictionary and string chunks.
    chunk_contents = [
        chunk["content"] if isinstance(chunk, dict) else chunk
        for chunk in chunks
    ]

    vectorizer = TfidfVectorizer(stop_words="english")

    try:
        chunk_vectors = vectorizer.fit_transform(chunk_contents)
    except ValueError:
        return []

    question_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        question_vector,
        chunk_vectors
    ).flatten()

    ranked_indices = similarities.argsort()[::-1]

    results = []

    for index in ranked_indices:

        if similarities[index] <= 0:
            continue

        original_chunk = chunks[index]

        results.append({
            "topic": (
                original_chunk.get("topic", "General")
                if isinstance(original_chunk, dict)
                else "General"
            ),
            "content": chunk_contents[index],
            "score": float(similarities[index])
        })

        if len(results) >= top_k:
            break

    return results
