"""Evaluate trained models using classification metrics and calculate feature importance."""

import numpy as np


def error_rate(y_true, y_pred):
    """Calculate the proportion of incorrect predictions from the model.
    
    y_true = the actual answers
    y_pred = the model's predictions
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # count how many predictions are incorrect
    errors = np.sum(y_true != y_pred)

    return errors / len(y_true)


def sensitivity_specificity(y_true, y_pred):
    """Calculate sensitivity and specificity.
    
    Sensitivity: How well the model identifies positive cases.
    Specificity: How well the model identifies negative cases.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # count correctly predicted positive cases
    tp = np.sum((y_true == 1) & (y_pred == 1))

    # count positive cases that the model missed
    fn = np.sum((y_true == 1) & (y_pred == 0))

    # count correctly predicted negative cases
    tn = np.sum((y_true == 0) & (y_pred == 0))

    # count negative cases incorrectly predicted as positive
    fp = np.sum((y_true == 0) & (y_pred == 1))

    # sensitivity
    if (tp + fn) > 0:
        sensitivity = tp / (tp + fn)
    else:
        sensitivity = np.nan

    # specificity
    if (tn + fp) > 0:
        specificity = tn / (tn + fp)
    else:
        specificity = np.nan
    return sensitivity, specificity


def baseline_error(y_true):
    """Calculate the error rate of a simple model that always predicts the most common class."""
    
    y_true = np.asarray(y_true)

    count_0 = np.sum(y_true == 0)
    count_1 = np.sum(y_true == 1)

    if count_1 >= count_0:
        majority_class = 1
    else:
        majority_class = 0

    errors = np.sum(y_true != majority_class)

    return errors / len(y_true)


def flag_low_support(y_true, minimum=5):
    """Check whether either class has fewer than the minimum number of examples.
    
    returns True if either class has too few examples.
    returns False if both classes have enough examples."""
    
    y_true = np.asarray(y_true)

    count_0 = np.sum(y_true == 0)
    count_1 = np.sum(y_true == 1)

    return bool(count_0 < minimum or count_1 < minimum)

def confusion_counts(y_true, y_pred):
    """Return the confusion matrix counts as plain ints: tp, fn, tn, fp."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))

    return tp, fn, tn, fp
