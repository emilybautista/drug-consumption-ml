"""Tests for evaluate.py

Hand-worked example: y_true = [1, 1, 1, 0, 0], y_pred = [1, 0, 1, 0, 1]
- error rate: 2 wrong of 5 = 0.4
- sensitivity: 2 of 3 actual users correct = 2/3
- specificity: 1 of 2 actual non-users correct = 0.5
- baseline: always guess 1 (the majority) -> wrong for the 2 zeros = 0.4
(the model is no better than the baseline)

"""

import pytest
from drugml.ml.evaluate import (
    baseline_error,
    error_rate,
    flag_low_support,
    sensitivity_specificity,
)

Y_TRUE = [1, 1, 1, 0, 0]
Y_PRED = [1, 0, 1, 0, 1]


def test_error_rate():
    assert error_rate(Y_TRUE, Y_PRED) == pytest.approx(0.4)


def test_sensitivity_specificity():
    sensitivity, specificity = sensitivity_specificity(Y_TRUE, Y_PRED)
    assert sensitivity == pytest.approx(2 / 3)
    assert specificity == pytest.approx(0.5)


def test_baseline_error():
    assert baseline_error(Y_TRUE) == pytest.approx(0.4)


def test_flag_low_support():
    assert flag_low_support(Y_TRUE, minimum=3)
    assert not flag_low_support(Y_TRUE, minimum=2)
