
from modules.llm_judge import evaluate_with_llm_judge

question = "What is Retrieval-Augmented Generation (RAG)?"

expected_answer = (
    "RAG combines information retrieval with text generation. "
    "It retrieves relevant external information and provides it "
    "as context to a language model to generate an answer."
)

generated_answer = (
    "Retrieval-Augmented Generation combines a retrieval system "
    "with a language model. It retrieves relevant documents and "
    "uses them as context to generate responses."
)

context = (
    "Retrieval-Augmented Generation combines a retrieval component "
    "with a language generation model. It retrieves relevant "
    "documents and uses them as context to generate responses."
)

print("Testing LLM Judge...\n")

result = evaluate_with_llm_judge(
    question=question,
    generated_answer=generated_answer,
    expected_answer=expected_answer,
    context=context
)

print("LLM JUDGE RESULTS")
print("-" * 40)

for metric in ["correctness", "relevance", "faithfulness"]:
    print(f"{metric.capitalize()}: {result[metric]:.2f}")

print("\nExplanation:")
print(result["explanation"])

print("\nLLM Judge test completed successfully!")
