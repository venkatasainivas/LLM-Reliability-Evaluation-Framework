
from pathlib import Path
import re


def load_documents(folder_path: str):
    """
    Read all text documents from a folder.
    Return document names and their contents.
    """

    documents = []

    folder = Path(folder_path)

    for file_path in folder.glob("*.txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

            documents.append({
                "filename": file_path.name,
                "content": content
            })

    return documents


def split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 100):
    """
    Split documents into topic-aware, sentence-based chunks.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    if not text or not text.strip():
        return []

    # Identify topic headings separated by blank lines.
    sections = re.split(r'\n\s*\n+', text.strip())

    topic_sections = []
    current_topic = "General"

    for section in sections:
        section = section.strip()

        if not section:
            continue

        # A short standalone heading is treated as a new topic.
        if len(section) < 65 and not re.search(r'[.!?]', section):
            current_topic = section
            continue

        topic_sections.append((current_topic, section))

    chunks = []

    for topic, section in topic_sections:

        clean_text = re.sub(r'\s+', ' ', section).strip()

        sentences = re.split(r'(?<=[.!?])\s+', clean_text)
        sentences = [s.strip() for s in sentences if s.strip()]

        current_sentences = []
        current_length = 0

        for sentence in sentences:

            if current_length + len(sentence) + 1 > chunk_size:

                if current_sentences:
                    chunks.append({
                        "topic": topic,
                        "content": " ".join(current_sentences)
                    })

                overlap_sentences = []
                overlap_length = 0

                for previous in reversed(current_sentences):
                    if overlap_length + len(previous) + 1 > overlap:
                        break

                    overlap_sentences.insert(0, previous)
                    overlap_length += len(previous) + 1

                current_sentences = overlap_sentences
                current_length = overlap_length

            current_sentences.append(sentence)
            current_length += len(sentence) + 1

        if current_sentences:
            chunks.append({
                "topic": topic,
                "content": " ".join(current_sentences)
            })

    return chunks
