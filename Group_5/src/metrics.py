"""External scores for labeled clustering experiments."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix


def evaluate(y_true, y_pred):
    """Return ACC, NMI, ARI and noise fraction for aligned label vectors.

    Predicted -1 counts as incorrect in Hungarian accuracy. NMI and ARI
    treat noise as a separate group so all methods retain the same samples.
    """
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    if truth.ndim != 1 or truth.shape != pred.shape or not truth.size:
        raise ValueError("Expected nonempty label vectors of identical shape")
    assigned = pred != -1
    matched = 0
    if assigned.any():
        counts = contingency_matrix(truth[assigned], pred[assigned])
        rows, cols = linear_sum_assignment(counts, maximize=True)
        matched = counts[rows, cols].sum()
    return {
        "acc": float(matched / truth.size),
        "nmi": float(normalized_mutual_info_score(truth, pred)),
        "ari": float(adjusted_rand_score(truth, pred)),
        "noise_rate": float(np.mean(~assigned)),
    }
