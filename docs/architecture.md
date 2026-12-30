
# System Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Document Knowledge Base]
    B --> C[Document Loader]
    C --> D[Topic-Aware Chunking]
    D --> E[TF-IDF Retriever]
    E --> F[Relevant Context]
    F --> G[Google Gemini LLM]
    G --> H[Generated Answer]

    H --> I[Evaluation Framework]

    I --> J[Traditional Metrics]
    I --> K[LLM-as-a-Judge]

    J --> L[Reliability Analysis]
    K --> L

    L --> M[SQLite Database]
    L --> N[CSV Reports]
    M --> O[Streamlit Dashboard]
    N --> O
```
