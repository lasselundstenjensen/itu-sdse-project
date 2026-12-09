"""Tests for drift detection over the inference log (no serving app or model needed).

The KS checks draw random samples from the baseline, so the tests use baselines whose
samples are fixed (a zero standard deviation, a single class) or seed numpy.
"""

from datetime import UTC, datetime, timedelta
import json

import numpy as np
import pytest

from vial_classifier import config
from vial_classifier.monitoring import drift


def _log(prediction: int | None = 1, confidence: float | None = 0.51, age=timedelta(0)):
    """One inference log entry, in the format the serving wrapper writes."""
    return {
        "timestamp": (datetime.now(UTC) - age).isoformat(),
        "image_path": "<bytes>",
        "prediction": prediction,
        "confidence": confidence,
        "raw_output": confidence,
    }


def _baseline(mean=0.5, std=0.0, class_0=0, class_1=100):
    """The parts of drift_baseline_stats.json that drift detection reads."""
    return {
        "confidence_statistics": {"mean": mean, "std": std, "min": mean, "max": mean},
        "class_distribution": {
            "class_0_count": class_0,
            "class_1_count": class_1,
            "total": class_0 + class_1,
        },
    }


# --- loading the log and the baseline --------------------------------------------


def test_missing_inference_log_gives_no_entries(tmp_path):
    assert drift.load_inference_logs(tmp_path / "missing.json") == []


@pytest.mark.parametrize("content", ["not json", '{"a": 1}'], ids=["corrupt", "not-a-list"])
def test_unusable_inference_log_gives_no_entries(tmp_path, content):
    path = tmp_path / "inference_log.json"
    path.write_text(content)

    assert drift.load_inference_logs(path) == []


def test_inference_log_entries_are_returned(tmp_path):
    path = tmp_path / "inference_log.json"
    entries = [_log(), _log(prediction=0, confidence=0.3)]
    path.write_text(json.dumps(entries))

    assert drift.load_inference_logs(path) == entries


def test_missing_or_corrupt_baseline_gives_none(tmp_path):
    corrupt = tmp_path / "baseline.json"
    corrupt.write_text("not json")

    assert drift.load_baseline_stats(tmp_path / "missing.json") is None
    assert drift.load_baseline_stats(corrupt) is None


def test_baseline_is_read_from_json(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(_baseline()))

    assert drift.load_baseline_stats(path) == _baseline()


# --- filtering by time -------------------------------------------------------------


def test_only_entries_from_the_last_days_are_kept():
    recent = _log(age=timedelta(days=1))
    old = _log(age=timedelta(days=8))

    assert drift.filter_logs_by_time([recent, old], days=7) == [recent]


def test_entries_without_a_timestamp_are_dropped():
    assert drift.filter_logs_by_time([{"prediction": 1}, {"timestamp": ""}], days=7) == []


@pytest.mark.parametrize(
    "timestamp",
    ["not-a-date", "2020-01-01T00:00:00"],
    ids=["unparseable", "no-timezone"],
)
def test_entries_whose_timestamp_cannot_be_compared_are_kept(timestamp):
    # Kept as in the notebook: a parse error (or a naive timestamp that cannot be
    # compared with the UTC cutoff) keeps the entry instead of dropping it
    entry = {"timestamp": timestamp, "prediction": 1}

    assert drift.filter_logs_by_time([entry], days=7) == [entry]


def test_no_entries_filter_to_no_entries():
    assert drift.filter_logs_by_time([], days=7) == []


# --- confidence metrics and drift checks -------------------------------------------


def test_confidence_metrics_of_no_values_are_zero():
    assert drift.calculate_confidence_metrics([]) == {
        "mean": 0.0,
        "std": 0.0,
        "min": 0.0,
        "max": 0.0,
    }


def test_confidence_metrics_summarise_the_values():
    metrics = drift.calculate_confidence_metrics([0.2, 0.4, 0.6])

    assert metrics["mean"] == pytest.approx(0.4)
    assert metrics["std"] == pytest.approx(np.std([0.2, 0.4, 0.6]))
    assert (metrics["min"], metrics["max"]) == (0.2, 0.6)


@pytest.mark.parametrize(
    ("confidences", "baseline"),
    [
        ([0.5, 0.5], None),
        ([0.5, 0.5], {}),
        ([0.5], _baseline()),
    ],
    ids=["no-baseline", "baseline-without-confidences", "fewer-than-two-values"],
)
def test_confidence_check_reports_no_drift_when_it_cannot_run(confidences, baseline):
    result = drift.check_confidence_drift(confidences, baseline)

    assert result == {
        "ks_statistic": 0.0,
        "ks_pvalue": 1.0,
        "drift_detected": False,
        "threshold_ks": config.DRIFT_KS_PVALUE_THRESHOLD,
    }


def test_confidences_matching_the_baseline_are_not_drift():
    result = drift.check_confidence_drift([0.5] * 10, _baseline(mean=0.5, std=0.0))

    assert result["drift_detected"] is False
    assert result["ks_pvalue"] == pytest.approx(1.0)
    assert result["mean_diff"] == pytest.approx(0.0)


def test_a_mean_shift_alone_counts_as_drift():
    # Two values are too few for the KS test to be significant, but the mean moved
    # by more than CONFIDENCE_MEAN_DIFF_THRESHOLD
    result = drift.check_confidence_drift([0.65, 0.65], _baseline(mean=0.5, std=0.0))

    assert result["ks_pvalue"] >= config.DRIFT_KS_PVALUE_THRESHOLD
    assert result["mean_diff"] > drift.CONFIDENCE_MEAN_DIFF_THRESHOLD
    assert result["drift_detected"] is True


def test_a_different_confidence_distribution_is_drift():
    result = drift.check_confidence_drift([0.9] * 50, _baseline(mean=0.5, std=0.0))

    assert result["ks_pvalue"] < config.DRIFT_KS_PVALUE_THRESHOLD
    assert result["drift_detected"] is True
    assert result["current_mean"] == pytest.approx(0.9)
    assert result["baseline_mean"] == 0.5


@pytest.mark.parametrize(
    ("predictions", "baseline"),
    [([1, 1], None), ([1, 1], {}), ([], _baseline())],
    ids=["no-baseline", "baseline-without-classes", "no-predictions"],
)
def test_class_check_reports_no_drift_when_it_cannot_run(predictions, baseline):
    assert drift.check_class_distribution_drift(predictions, baseline)["drift_detected"] is False


def test_predictions_matching_the_baseline_classes_are_not_drift():
    # The baseline has only class 1, so its random samples are all 1
    result = drift.check_class_distribution_drift([1] * 20, _baseline(class_0=0, class_1=100))

    assert result["drift_detected"] is False
    assert result["ks_pvalue"] == pytest.approx(1.0)


def test_a_different_class_distribution_is_drift():
    np.random.seed(0)

    result = drift.check_class_distribution_drift([1] * 100, _baseline(class_0=50, class_1=50))

    assert result["drift_detected"] is True
    assert result["ks_pvalue"] < config.DRIFT_KS_PVALUE_THRESHOLD


# --- detect_drift ------------------------------------------------------------------


def test_no_recent_logs_reports_an_error_and_no_drift():
    result = drift.detect_drift([_log(age=timedelta(days=30))], days=7, baseline_stats=_baseline())

    assert result == {
        "overall_drift_detected": False,
        "num_samples": 0,
        "confidence_drift": None,
        "class_distribution_drift": None,
        "error": "No logs found",
    }


def test_detect_drift_reports_both_checks_and_the_current_statistics():
    logs = [_log(prediction=1, confidence=0.5) for _ in range(10)]

    result = drift.detect_drift(logs, days=7, baseline_stats=_baseline(mean=0.5, std=0.0))

    assert result["overall_drift_detected"] is False
    assert result["num_samples"] == 10
    assert result["confidence_drift"]["drift_detected"] is False
    assert result["class_distribution_drift"]["drift_detected"] is False
    assert result["confidence_stats"]["mean"] == pytest.approx(0.5)
    assert result["class_distribution"] == {"class_0_count": 0, "class_1_count": 10, "total": 10}


def test_failed_predictions_count_as_samples_but_not_as_values():
    # The wrapper logs only successful predictions, but a None must not crash the check
    logs = [_log(prediction=1, confidence=0.5), _log(prediction=None, confidence=None)]

    result = drift.detect_drift(logs, days=7, baseline_stats=_baseline())

    assert result["num_samples"] == 2
    assert result["class_distribution"]["total"] == 1


def test_drift_in_either_check_is_overall_drift():
    logs = [_log(prediction=1, confidence=0.9) for _ in range(50)]

    result = drift.detect_drift(logs, days=7, baseline_stats=_baseline(mean=0.5, std=0.0))

    assert result["confidence_drift"]["drift_detected"] is True
    assert result["class_distribution_drift"]["drift_detected"] is False
    assert result["overall_drift_detected"] is True


def test_without_a_baseline_nothing_counts_as_drift():
    logs = [_log(prediction=0, confidence=0.99) for _ in range(10)]

    result = drift.detect_drift(logs, days=7, baseline_stats=None)

    assert result["overall_drift_detected"] is False
    assert result["num_samples"] == 10
