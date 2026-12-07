"""Compute the reported overlap metrics from a local confusion matrix."""
import numpy as np


def per_class_iou(confusion):
    matrix = np.asarray(confusion, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a square confusion matrix")
    true_positive = np.diag(matrix)
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - true_positive
    return np.divide(true_positive, union, out=np.zeros_like(union), where=union > 0)


def mean_iou(confusion, foreground_only=False):
    values = per_class_iou(confusion)
    return float(values[1 if foreground_only else 0:].mean())


def macro_geography_iou(group_confusion):
    return float(np.mean([mean_iou(m) for m in group_confusion.values()]))
