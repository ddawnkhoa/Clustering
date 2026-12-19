"""Run in Linux with denmune 1.18.5 and native ngt 2.9.3. Never use a fallback."""
import csv
import hashlib
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

import ngtpy
import numpy as np
from denmune import DenMune as Author

from src.metrics import evaluate
from src.model import DenMune

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def predict(X, k):
    """Run the unmodified author's model in a clean NGT index directory."""
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            model = Author(train_data=np.ascontiguousarray(X.copy()), k_nearest=k)
            labels, _ = model.fit_predict(validate=False, show_plots=False,
                                          show_noise=False, show_analyzer=False)
            return np.asarray(labels["train"], dtype=np.int32).reshape(-1)
        finally:
            os.chdir(cwd)


def main():
    """Compare identical saved coordinates, preserving the original noise codes."""
    rows, predictions = [], {}
    print("Native NGT", ngtpy.__file__)
    for name in ("spiral", "aggregation", "jain", "wine", "pendigits"):
        with (OUT / f"{name}_best.csv").open() as f:
            best = next(csv.DictReader(f))
        k = int(best["k"])
        with np.load(ROOT / "data" / "processed" / f"{name}.npz") as data:
            X, y = data["X"], data["y"]
        labels = DenMune(k).fit_predict(X)
        ours = evaluate(y, labels)["nmi"]
        if abs(ours - float(best["nmi"])) > 1e-9:
            raise ValueError(f"Recheck the cached embedding for {name}")
        raw = predictions[name] = predict(X, k)
        pred = np.where(raw < 0, -1, raw)
        rows.append(dict(dataset=name, k=k, backend="NGT", denmune=version("denmune"),
                         ngt=version("ngt"), **evaluate(y, pred), ours=ours,
                         agreement_ari=evaluate(labels, pred)["ari"],
                         sha256_X=hashlib.sha256(X.tobytes()).hexdigest()))
    np.savez_compressed(OUT / "ngt_labels.npz", **predictions)
    with (OUT / "reference_ngt.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
