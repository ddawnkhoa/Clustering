"""Reproduce Tables 8–9 and Figure 7 subsets, with paired extensions."""
import os
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import csv
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from src.baselines import run_baselines
from src.data import load_prepared
from src.experiments import ablation
from src.metrics import evaluate
from src.model import DenMune

OUT = Path(__file__).resolve().parents[1] / "results"
# NMI columns DenMune, KM++, Spectral. Wine is outside the paper.
REFS = {"aggregation": (.99, .73, .90), "spiral": (1, .31, 1),
        "jain": (1, .50, 1), "pendigits": (.88,), "wine": (None,)}


def save(name, rows):
    """Replace one CSV after writing its complete set of records."""
    OUT.mkdir(exist_ok=True)
    target = OUT / (name + ".csv")
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def sweep(name, X, y):
    """Measure vanilla fit only and evaluate optional recovery on the same coordinates."""
    process = psutil.Process()
    rows, paired = [], []
    for k in range(1, 201 if name == "pendigits" else 51):
        cpu = process.cpu_times()
        start = perf_counter()
        model = DenMune(k).fit(X)
        elapsed = perf_counter() - start
        end = process.cpu_times()
        rss = process.memory_info().rss / 2**20
        scores = evaluate(y, model.labels_)
        rows.append(dict(k=k, assign_weak=True, clusters=model.n_clusters_, **scores,
                         seconds=elapsed, cpu_seconds=end.user+end.system-cpu.user-cpu.system,
                         rss_after_mib=rss))
        improved = DenMune(k, recover_noise=True).fit(X)
        reverted = improved.labels_.copy()
        reverted[improved.recovered_mask_] = -1
        if not np.array_equal(reverted, model.labels_):
            raise RuntimeError(f"Recovery changed existing assignments at {name}, K={k}")
        paired.append(dict(dataset=name, k=k, clusters=model.n_clusters_,
                           recovered=int(improved.recovered_mask_.sum()),
                           **{"old_"+key: val for key, val in scores.items()},
                           **evaluate(y, improved.labels_)))
    return rows, paired


def run(name):
    """Evaluate one dataset and return summary records plus paired recovery scores."""
    X, y = load_prepared(name)
    rows, paired = sweep(name, X, y)
    save(name+"_sweep", rows)
    best = max(rows, key=lambda r: r["nmi"])
    save(name+"_ablation", ablation(X, y, best["k"]))
    methods = {"DenMune": rows}
    if len(REFS[name]) == 3:
        trials = {"KMeans": [], "Spectral": []}
        for seed in range(100):
            labels = run_baselines(X, len(np.unique(y)), seed)
            for method, records in trials.items():
                records.append(dict(seed=seed, **evaluate(y, labels[method.lower()])))
        for method, records in trials.items():
            save(name+"_"+method, records)
        methods.update(trials)
    results = []
    for (method, records), ref in zip(methods.items(), REFS[name]):
        row = max(records, key=lambda r: r["nmi"])
        results.append(dict(dataset=name, method=method, k=row.get("k", ""),
                            seed=row.get("seed", ""), embedding_seed=42,
                            **{key: row[key] for key in ("acc", "ari", "noise_rate", "nmi")},
                            mean_nmi=np.mean([r["nmi"] for r in records]),
                            paper_nmi=ref, error_pct=100*abs(row["nmi"]-ref)/ref if ref else None))
    save(name+"_best", results)
    print(name, best, flush=True)
    return results, paired


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(run, ["pendigits", "aggregation", "spiral", "jain", "wine"]))
    save("comparison", [r for summary, _ in runs for r in summary])
    save("recovery", [r for _, paired in runs for r in paired])
    versions = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "psutil")}
    versions.update(python=platform.python_version(), platform=platform.platform(), seed=42)
    (OUT/"environment.json").write_text(json.dumps(versions, indent=2), encoding="utf8")
