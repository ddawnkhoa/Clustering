"""Optional external comparison only. Run in an isolated denmune environment."""
import csv
import sys
import types
import tempfile
import os
from pathlib import Path
from importlib.metadata import version

import numpy as np
from scipy.spatial import cKDTree

from src.data import load_prepared
from src.metrics import evaluate
from src.model import DenMune


class ExactIndex:
    """Provide exact neighbours to the external package when NGT is unavailable."""

    def __init__(self, path):
        self.tree = None

    def batch_insert(self, X):
        self.tree = cKDTree(X)

    def save(self):
        pass

    def search(self, query, k):
        distances, indices = self.tree.query(query, k=k)
        return list(zip(indices.tolist(), distances.tolist()))


def compare():
    """Compare author predictions with ours at identical coordinates and K."""
    backend = "NGT"
    try:
        import ngtpy
    except ModuleNotFoundError:
        backend = "exact-cKDTree"
        sys.modules["ngtpy"] = types.SimpleNamespace(create=lambda *args: None, Index=ExactIndex)
    from denmune import DenMune as Author
    out = Path(__file__).resolve().parents[1] / "results"
    rows = []
    for name in ("aggregation", "spiral", "jain", "wine", "pendigits"):
        with (out / (name+"_best.csv")).open() as f:
            best = next(csv.DictReader(f))
        k = int(best["k"])
        X, y = load_prepared(name)
        ours = DenMune(k).fit_predict(X)
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                model = Author(train_data=np.ascontiguousarray(X.copy()), k_nearest=k)
                labels, _ = model.fit_predict(validate=False, show_plots=False,
                                              show_noise=False, show_analyzer=False)
            finally:
                os.chdir(cwd)
        pred = np.asarray(labels["train"]).reshape(-1)
        pred = np.where(pred < 0, -1, pred)  # normalize both noise types
        rows.append(dict(dataset=name,k=k,backend=backend,denmune=version("denmune"),
                         **evaluate(y,pred),ours=evaluate(y,ours)["nmi"],
                         agreement_ari=evaluate(ours,pred)["ari"]))
    with (out / "reference.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    compare()
