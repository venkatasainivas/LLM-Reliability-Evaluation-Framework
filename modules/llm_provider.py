import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

def generate_llm_answer(question: str) -> str:

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    if not api_key:
        raise ValueError("Gemini API key not found.")

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=model,
        contents=question
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text