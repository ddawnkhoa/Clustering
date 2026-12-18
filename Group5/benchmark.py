"""Run from repository root with python benchmark.py."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from src.data import load_prepared
from src.metrics import evaluate
from src.experiments import stability, ablation

out = Path("results")
out.mkdir(exist_ok=True)
refs = {"aggregation": (.99,.73,.90), "spiral": (1,.31,1), "jain": (1,.50,1),
        "pendigits": (.88,), "wine": (None,)}

def save(name, rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def run(name):
    """Sweep K and compare best NMI, keeping all search results."""
    X,y=load_prepared(name)
    rows=stability(X,y,range(1,201 if name=="pendigits" else 51))
    save(name+"_sweep",rows)
    best=max(rows,key=lambda r:r["nmi"])
    print(name,best,flush=True)
    save(name+"_ablation",ablation(X,y,best["k"]))
    results=[]
    for model,ref in zip(["DenMune","KMeans","Spectral"],refs[name]):
        if model=="DenMune":
            row=best
        else:
            trials=[]
            cls=KMeans if model=="KMeans" else SpectralClustering
            for seed in range(100):
                labels=cls(n_clusters=len(np.unique(y)),random_state=seed).fit_predict(X)
                trials.append(dict(seed=seed,**evaluate(y,labels)))
            save(name+"_"+model,trials)
            row=max(trials,key=lambda r:r["nmi"])
        results.append(dict(dataset=name,method=model,k=row.get("k",""),seed=row.get("seed",""),
            **{key:row[key] for key in ("acc","ari","noise_rate","nmi")},
            paper_nmi=ref,error_pct=100*abs(row["nmi"]-ref)/ref if ref else None))
    save(name+"_best",results)
    return results

if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        save("comparison",[r for group in pool.map(run,["pendigits","aggregation","spiral","jain","wine"]) for r in group])

