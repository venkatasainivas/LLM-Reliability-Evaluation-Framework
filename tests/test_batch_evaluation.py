from modules.evaluator import run_batch_evaluation


def test_batch_evaluation():
    results = run_batch_evaluation()

    assert len(results) == 10

    assert "correctness" in results.columns
    assert "relevance" in results.columns
    assert "faithfulness" in results.columns
    assert "latency" in results.columns