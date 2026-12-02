"""Métricas oficiales y búsqueda de umbrales; sin selección de modelos."""

import numpy as np

from sklearn.metrics import accuracy_score, hamming_loss, precision_recall_fscore_support

COARSE = np.linspace(0.05, 0.95, 19)

FINE = np.unique(np.round(np.r_[0.001, 0.003, 0.005, 0.01, 0.02,
                                np.arange(0.025, 0.976, 0.005), 0.99, 0.995], 6))

def metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0)
    return {"f1": float(f1), "precision": float(precision), "recall": float(recall),
            "accuracy": float(accuracy_score(labels, predictions)),
            "hamming_loss": float(hamming_loss(labels, predictions))}

def fit_thresholds(labels, probabilities, grid, min_support=10):
    labels = np.asarray(labels, dtype=bool)
    positive = probabilities[:, :, None] >= grid[None, None, :]
    true_positive = (positive & labels[:, :, None]).sum(axis=0)
    denominator = positive.sum(axis=0) + labels.sum(axis=0)[:, None]
    per_class_f1 = np.divide(2 * true_positive, denominator,
                             out=np.zeros_like(denominator, dtype=float), where=denominator != 0)
    scores = per_class_f1.mean(axis=0)
    best = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))
    global_threshold = float(grid[best[np.argmin(abs(grid[best] - 0.5))]])
    thresholds = np.full(labels.shape[1], global_threshold)
    support = labels.sum(axis=0)
    for column in range(labels.shape[1]):
        if min(support[column], len(labels) - support[column]) < min_support:
            continue
        values = per_class_f1[column]
        best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))
        thresholds[column] = grid[best[np.argmin(abs(grid[best] - global_threshold))]]
    return global_threshold, thresholds
