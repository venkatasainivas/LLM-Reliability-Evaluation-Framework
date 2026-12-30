# LLM Reliability Evaluation Framework

An automated framework for evaluating the reliability of Large Language Model (LLM)-based Question Answering systems using Retrieval-Augmented Generation (RAG), traditional evaluation metrics, and LLM-as-a-Judge.

## Project Overview

Large Language Models can generate incorrect, irrelevant, or unsupported answers. This project aims to evaluate the quality and reliability of LLM-generated answers through an automated evaluation pipeline.

The framework retrieves relevant information from a local knowledge base, generates answers using an LLM, and evaluates those answers using multiple evaluation techniques.

## Key Features

- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from a local document knowledge base.
- **Topic-Aware Chunking:** Splits documents into meaningful, topic-based chunks.
- **TF-IDF Retrieval:** Uses TF-IDF and cosine similarity to identify relevant context.
- **LLM Answer Generation:** Generates context-grounded answers using Google Gemini.
- **Traditional Evaluation Metrics:** Evaluates correctness, relevance, and faithfulness using ROUGE-L and TF-IDF-based techniques.
- **LLM-as-a-Judge:** Uses an LLM to assess correctness, relevance, and faithfulness.
- **Batch Evaluation:** Evaluates multiple question-answer pairs automatically.
- **SQLite Database:** Stores evaluation history.
- **Failure Analysis:** Identifies answers with low evaluation scores.
- **Visualization Dashboard:** Displays evaluation results and reliability analysis.

## System Architecture

```text
User Question
     |
     v
Document Knowledge Base
     |
     v
Document Loader
     |
     v
Topic-Aware Chunking
     |
     v
TF-IDF Retriever
     |
     v
Relevant Context
     |
     v
Google Gemini LLM
     |
     v
Generated Answer
     |
     v
Evaluation Framework
     |
     +----------------------+
     |                      |
     v                      v
Traditional Metrics    LLM-as-a-Judge
     |                      |
     +----------+-----------+
                |
                v
       Reliability Analysis
                |
                v
       SQLite + CSV Reports
                |
                v
        Streamlit Dashboard
```

## Technologies Used

- Python
- Google Gemini API
- Retrieval-Augmented Generation (RAG)
- TF-IDF
- Scikit-learn
- Pandas
- ROUGE-L
- SQLite
- Streamlit
- Matplotlib

## Project Structure

```text
LLM-Reliability-Evaluation-Framework/
│
├── config/
├── dashboard/
├── data/
│   ├── documents/
│   └── evaluation_dataset.csv
│
├── modules/
│   ├── answer_generator.py
│   ├── database.py
│   ├── document_loader.py
│   ├── evaluator.py
│   ├── llm_judge.py
│   ├── llm_provider.py
│   ├── metrics.py
│   ├── rag_pipeline.py
│   ├── reliability_analysis.py
│   └── retriever.py
│
├── reports/
├── tests/
├── app.py
├── run_batch.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/venkatasainivas/LLM-Reliability-Evaluation-Framework.git
cd LLM-Reliability-Evaluation-Framework
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Gemini API

Create a `.env` file in the project root and add your API key using the environment variable name expected by `modules/llm_provider.py`.

```env
GEMINI_API_KEY=your_api_key_here
```

Never upload your actual API key to GitHub.

### 6. Run batch evaluation

```bash
python run_batch.py
```

### 7. Launch the dashboard

```bash
python -m streamlit run app.py
```

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Correctness (ROUGE-L) | Measures similarity to the reference answer |
| Relevance (TF-IDF) | Measures question-answer lexical relevance |
| Relevance (ROUGE-L) | Measures lexical overlap with the question |
| Faithfulness (ROUGE-L) | Measures lexical support from retrieved context |
| LLM-as-a-Judge | Evaluates correctness, relevance and faithfulness |

**Note:** Traditional lexical metrics are approximate indicators, not definitive measures of factual correctness or semantic faithfulness. LLM-based judging can also produce biased or incorrect evaluations.

## Future Enhancements

- Semantic similarity evaluation using embedding models.
- Improved retrieval with configurable similarity thresholds.
- Human-annotated evaluation datasets.
- More robust hallucination detection.
- Evaluation across multiple LLM providers.
- Improved latency and scalability.

## Author

**Venkata Sai Nivas Gandla**

M.Tech – Computer Science and Engineering (AI/ML)

GitHub: https://github.com/venkatasainivas

---

*Developed as an academic and portfolio project focused on improving the reliability of LLM-based question-answering systems.*