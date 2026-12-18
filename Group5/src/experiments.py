"""DenMune experiments on fixed coordinates, independent of notebook state."""

from .metrics import evaluate
from .model import DenMune


def _run(X, y, k, assign_weak):
    """Fit without labels, then score predictions against y on all rows."""
    model = DenMune(k, assign_weak=assign_weak).fit(X)
    return dict(k=int(k), assign_weak=assign_weak, clusters=int(model.n_clusters_),
                **evaluate(y, model.labels_))


def stability(X, y, ks=range(1, 201)):
    """Return one score record per k in ks on the same 2D embedding X and labels y."""
    return [_run(X, y, k, True) for k in ks]


def ablation(X, y, k):
    """Compare full and seed-only predictions for identical X, labels y and k."""
    return [_run(X, y, k, flag) for flag in (True, False)]
