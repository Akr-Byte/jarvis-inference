from scripts.benchmark import percentile, summarize


def test_percentile_uses_nearest_rank() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.50) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0


def test_summarize_reports_distribution() -> None:
    assert summarize([1.0, 2.0, 3.0]) == {
        "min": 1.0,
        "p50": 2.0,
        "p95": 3.0,
        "max": 3.0,
        "mean": 2.0,
    }


def test_summarize_handles_empty_values() -> None:
    assert summarize([]) == {
        "min": None,
        "p50": None,
        "p95": None,
        "max": None,
        "mean": None,
    }
