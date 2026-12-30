
from modules.document_loader import load_documents, split_into_chunks
from modules.retriever import retrieve_relevant_chunks

# Load documents
documents = load_documents("data/documents")

# Split documents into chunks
all_chunks = []

for document in documents:
    chunks = split_into_chunks(document["content"])
    all_chunks.extend(chunks)

print("Total chunks:", len(all_chunks))

# Ask a question
question = "What is Artificial Intelligence?"

# Retrieve relevant chunks
results = retrieve_relevant_chunks(
    all_chunks,
    question,
    top_k=2
)

print("\nUser Question:", question)

print("\nRetrieved Information:")

for result in results:
    print("\nSimilarity Score:", round(result["score"], 3))
    print("Content:", result["content"])
