
from modules.rag_pipeline import run_rag_pipeline

question = "What is faithfulness in LLM evaluation?"

result = run_rag_pipeline(question)

print("\nUSER QUESTION:")
print(question)

print("\nRETRIEVED CONTEXT:")

for context in result["context"]:
    print(context)

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nSIMILARITY SCORES:")
print(result["scores"])
