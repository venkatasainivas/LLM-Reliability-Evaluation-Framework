
import json

from modules.llm_provider import generate_llm_answer


def evaluate_with_llm_judge(
    question,
    generated_answer,
    expected_answer,
    context
):

    prompt = f"""
You are an independent evaluator of
Large Language Model question-answering systems.

Evaluate the generated answer using the information below.

USER QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{generated_answer}

Evaluate the generated answer on three dimensions.

1. Correctness:
Does the generated answer accurately answer
the question compared with the expected answer?

2. Relevance:
Does the generated answer directly address
the user's question?

3. Faithfulness:
Are the claims in the generated answer supported
by the retrieved context?

Give each dimension a score from 1 to 5.

Scoring:
1 = Very poor
2 = Poor
3 = Average
4 = Good
5 = Excellent

Return ONLY valid JSON in this format:

{{
    "correctness": 4,
    "relevance": 5,
    "faithfulness": 4,
    "explanation": "Brief explanation of the scores"
}}

Do not include Markdown formatting.
Do not invent evidence.
If the context is empty, do not assume faithfulness.
"""

    response = generate_llm_answer(prompt)

    try:

        cleaned_response = response.strip()

        if cleaned_response.startswith("```"):
            cleaned_response = cleaned_response.split(
                "\n", 1
            )[1]

            cleaned_response = cleaned_response.rsplit(
                "```", 1
            )[0]

        result = json.loads(cleaned_response)

        required_keys = [
            "correctness",
            "relevance",
            "faithfulness",
            "explanation"
        ]

        for key in required_keys:
            if key not in result:
                raise ValueError(
                    f"Missing judge output: {key}"
                )

        for key in [
            "correctness",
            "relevance",
            "faithfulness"
        ]:

            score = result[key]

            if isinstance(score, bool) or not isinstance(
                score, (int, float)
            ):
                raise ValueError(
                    f"Invalid score for {key}"
                )

            if not 1 <= score <= 5:
                raise ValueError(
                    f"Score for {key} must be between 1 and 5"
                )

            result[key] = float(score) / 5.0

        return result

    except (json.JSONDecodeError, ValueError, TypeError) as error:

        raise ValueError(
            f"Could not process LLM judge response: {error}"
        ) from error
