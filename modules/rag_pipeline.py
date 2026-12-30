
from modules.document_loader import (
    load_documents,
    split_into_chunks
)

from modules.retriever import retrieve_relevant_chunks

from modules.llm_provider import generate_llm_answer


def run_rag_pipeline(question: str):
    """
    Complete RAG pipeline:
    Load documents, split into topic-aware chunks,
    retrieve relevant information,
    and generate an answer using Gemini.
    """

    # Step 1: Load documents
    documents = load_documents("data/documents")

    if not documents:
        raise ValueError("No documents found in the knowledge base.")

    # Step 2: Split documents into topic-aware chunks
    all_chunks = []

    for document in documents:
        chunks = split_into_chunks(document["content"])
        all_chunks.extend(chunks)

    # Step 3: Retrieve relevant chunks
    retrieved_results = retrieve_relevant_chunks(
        all_chunks,
        question,
        top_k=3
    )

    if not retrieved_results:
        return {
            "answer": (
                "I could not find relevant information "
                "in the knowledge base to answer this question."
            ),
            "context": [],
            "scores": [],
            "topics": []
        }

    # Step 4: Prepare context with topic information
    context = "\n\n".join(
        f"Topic: {result['topic']}\n"
        f"Information: {result['content']}"
        for result in retrieved_results
    )

    # Step 5: Create prompt
    prompt = f"""
You are a question answering assistant.

Answer the question using ONLY the provided context.

Use the topic information to understand the context.

If the context does not contain the answer,
clearly state that the information is not available.

Do not invent facts.

Context:
{context}

Question:
{question}

Answer:
"""

    # Step 6: Generate answer using Gemini
    answer = generate_llm_answer(prompt)

    # Step 7: Return results
    return {
        "answer": answer,
        "context": [
            result["content"] for result in retrieved_results
        ],
        "scores": [
            result["score"] for result in retrieved_results
        ],
        "topics": [
            result["topic"] for result in retrieved_results
        ]
    }
