import pytest

from eval.metrics import accuracy_at_coverage, expected_calibration_error
from serving.cost_analysis import wall_seconds


def test_ece_is_the_size_weighted_gap():
    # bin of 0.95: accuracy 0.5, gap 0.45 (2 docs); bin of 0.25: accuracy 0, gap 0.25 (2 docs)
    assert expected_calibration_error([0.95, 0.95, 0.25, 0.25], [True, False, False, False]) \
        == pytest.approx(0.35)


def test_ece_is_zero_when_confidence_matches_accuracy():
    assert expected_calibration_error([1.0, 1.0, 0.0], [True, True, False]) == 0


def test_coverage_drops_the_least_confident():
    assert accuracy_at_coverage([0.9, 0.8, 0.7, 0.1], [True, True, False, False], 0.5) == 1.0
    assert accuracy_at_coverage([0.9, 0.8, 0.7, 0.1], [True, True, False, False], 1.0) == 0.5


def test_coverage_averages_ties_at_the_cut_in_any_order():
    for correct in ([True, False, True], [False, True, True]):
        assert accuracy_at_coverage([1.0, 1.0, 1.0], correct, 0.5) == pytest.approx(2 / 3)


def test_wall_time_ignores_the_gap_between_runs():
    recs = [dict(started_at=0, latency_s=2, run_id="a"), dict(started_at=1000, latency_s=3, run_id="b")]
    assert wall_seconds(recs) == 5
