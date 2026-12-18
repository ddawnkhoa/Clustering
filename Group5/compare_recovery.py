"""Compare the optional recovery pass against saved vanilla sweeps on identical inputs."""
import csv
from pathlib import Path

from src.data import load_prepared
from src.metrics import evaluate
from src.model import DenMune

OUT = Path(__file__).resolve().parent / "results"


def compare(name):
    """Evaluate each baseline K, verifying the original score on the same embedding."""
    X, y = load_prepared(name)
    with (OUT / f"{name}_sweep.csv").open() as f:
        original = list(csv.DictReader(f))
    rows = []
    for old in original:
        k = int(old["k"])
        model = DenMune(k, recover_noise=True).fit(X)
        labels = model.labels_.copy()
        scores = evaluate(y, labels)
        labels[model.recovered_mask_] = -1
        baseline = evaluate(y, labels)
        if abs(baseline["nmi"] - float(old["nmi"])) > 1e-9:
            raise ValueError(f"{name} K={k}: baseline changed")
        rows.append(dict(dataset=name, k=k, clusters=model.n_clusters_,
                         recovered=int(model.recovered_mask_.sum()),
                         **{"old_"+key: val for key, val in baseline.items()}, **scores))
    print(name, max(rows, key=lambda r:r["nmi"]), flush=True)
    return rows


if __name__ == "__main__":
    with (OUT / "recovery.csv").open("w", newline="") as f:
        writer = None
        for name in ("aggregation", "spiral", "jain", "wine", "pendigits"):
            rows = compare(name)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
