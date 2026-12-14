"""Every measure against a value worked by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pe_model.evaluate import metrics as M


def test_regression_by_hand() -> None:
    # errors 0.5, 0, -1, 1
    r = M.regression([1, 2, 3, 4], [1.5, 2, 2, 5])
    assert r["n"] == 4
    assert r["mae"] == pytest.approx(0.625)
    assert r["rmse"] == pytest.approx(0.75)
    assert r["median_abs"] == pytest.approx(0.75)
    assert r["mean_signed"] == pytest.approx(0.125)
    assert r["r2"] == pytest.approx(1 - 2.25 / 5)  # SST around 2.5 is 5
    assert r["within_5"] == r["within_10"] == r["within_20"] == pytest.approx(0.25)


def test_relative_errors_and_the_within_shares() -> None:
    r = M.regression([100, 200, 50], [105, 190, 65], relative=True)  # +5%, -5%, +30%
    assert r["mae"] == pytest.approx((0.05 + 0.05 + 0.30) / 3)
    assert r["within_5"] == pytest.approx(2 / 3)
    assert r["within_20"] == pytest.approx(2 / 3)


def test_r2_against_a_benchmark() -> None:
    r = M.regression([1, 2, 3], [1, 2, 4], benchmark=[2, 2, 2])
    assert r["r2_vs_benchmark"] == pytest.approx(0.5)  # SSE 1 against 2


def test_missing_values_are_skipped_and_empty_input_is_nan() -> None:
    r = M.regression([1, np.nan, 3], [1, 2, np.nan])
    assert r["n"] == 1 and r["mae"] == 0
    e = M.regression([], [])
    assert e["n"] == 0 and math.isnan(e["mae"])


def test_binary_classification_by_hand() -> None:
    y = [1, 1, 0, 0, 0, 1]
    p = [0.9, 0.4, 0.6, 0.1, 0.2, 0.8]
    r = M.binary(y, p, threshold=0.5)
    assert r["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    for k in ("accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"):
        assert r[k] == pytest.approx(2 / 3), k
    assert r["roc_auc"] == pytest.approx(8 / 9)  # 8 of 9 positive-negative pairs ordered
    assert r["brier"] == pytest.approx(0.82 / 6)
    assert r["brier_skill"] == pytest.approx(1 - (0.82 / 6) / 0.25)
    assert r["base_rate"] == pytest.approx(0.5)


def test_one_class_gives_nan_not_an_error() -> None:
    r = M.binary([0, 0, 0], [0.1, 0.2, 0.3])
    assert math.isnan(r["roc_auc"]) and math.isnan(r["balanced_accuracy"])
    assert r["accuracy"] == 1.0 and math.isnan(r["precision"])


def test_confusion_keeps_every_label() -> None:
    cm = M.confusion(["up", "down", "up"], ["up", "up", "flat"], ["down", "flat", "up"])
    assert cm.loc["down"].tolist() == [0, 0, 1]
    assert cm.loc["flat"].tolist() == [0, 0, 0]
    assert cm.loc["up"].tolist() == [0, 1, 1]


def test_multiclass_by_hand() -> None:
    r = M.multiclass(["up", "down", "up"], ["up", "up", "flat"], ["down", "flat", "up"])
    assert r["accuracy"] == pytest.approx(1 / 3)
    assert r["per_class"]["up"]["recall"] == pytest.approx(0.5)
    assert r["per_class"]["up"]["precision"] == pytest.approx(0.5)
    assert r["per_class"]["down"]["recall"] == 0.0
    assert r["balanced_accuracy"] == pytest.approx(0.25)  # mean of up 0.5 and down 0


def test_calibration_table_by_hand() -> None:
    t = M.calibration_table([0, 0, 1, 1], [0.1, 0.1, 0.9, 0.9], bins=2)
    assert [(b["mean_prob"], b["observed"], b["n"]) for b in t["bins"]] == [
        (0.1, 0.0, 2),
        (0.9, 1.0, 2),
    ]
    assert t["ece"] == pytest.approx(0.1)


def test_a_threshold_per_row() -> None:
    r = M.binary([1, 0, 1, 0], [0.3, 0.3, 0.6, 0.6], threshold=[0.2, 0.5, 0.5, 0.7])
    assert r["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert r["threshold"] == pytest.approx(0.475)


def test_a_forecast_equal_to_the_threshold_calls_nothing() -> None:
    r = M.binary([1, 0, 0, 0], [0.25] * 4, threshold=0.25)
    assert r["confusion"] == {"tn": 3, "fp": 0, "fn": 1, "tp": 0}
