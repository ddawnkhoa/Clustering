"""Reproducible data inputs for Table 8, Figure 7 and the Wine experiment."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import sklearn
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen

import numpy as np
from sklearn.datasets import load_wine
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# Source used by DenMune's colab/2D_shapes_datasets.ipynb.
_BASE = ("https://raw.githubusercontent.com/egy1st/datasets/"
         "dd90854f92cb5ef73b4146606c1c158c32e69b94/denmune/")
_FILES = {
    "aggregation": "a2f7055f32c1c504666b122345928fb235c497f268c7507f1d101aabee5122de",
    "spiral": "c49e44ca5dd20b5b1cf679dbca3abf3a9dc444be8412cd4de98947213a669c4e",
    "jain": "136ba206eb3907f441fe637498485dbee41ae1e66b2952d5fb9fd6eaae97596f",
}
_SPLITS = {
    "train": "13a29b9cc1b40503c51030840092d32e0e99efcbd5331146f832a2e815bb4c35",
    "test": "70124fa8a06bc820d38591f297271c364b215174410d9711ffafcfc857ff945f",
}


_DATA = Path(__file__).resolve().parents[1] / "data"
_WINE = "c4003e57a6c3e6f838465a74b24b77d1ed95d529f80870f75cd8c01d1ea80354"


def _fetch(path, digest):
    """Read verified CSV bytes locally or populate the cache on first use."""
    target = _DATA / "raw" / path.replace("shapes/", "").replace("/", "_")
    if target.exists():
        raw = target.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Invalid SHA-256 for {target}. Move it aside and retry.")
        return raw
    if path == "wine.csv":
        buf = BytesIO()
        np.savetxt(buf, np.column_stack(load_wine(return_X_y=True)),
                   delimiter=",", fmt="%.15g")
        raw = buf.getvalue()
    else:
        with urlopen(_BASE + path, timeout=45) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected dataset checksum for {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(target)
    return raw


def load_dataset(name):
    """Return (float features, integer labels) by dataset name.

    Aggregation, Spiral, Jain and PenDigits come from the authors' repository.
    Wine is the separate out-of-paper experiment bundled with scikit-learn.
    """
    key = name.strip().lower()
    if key == "wine":
        files = [("wine.csv", _WINE)]
    elif key in ("pendigits", "pen-based digits"):
        files = [(f"pendigits/{split}.csv", digest) for split, digest in _SPLITS.items()]
    elif key in _FILES:
        files = [(f"shapes/{key}.csv", _FILES[key])]
    else:
        raise ValueError(f"Unknown dataset: {name}")
    rows = np.vstack([
        np.loadtxt(BytesIO(_fetch(path, digest)), delimiter=",")
        for path, digest in files
    ])
    return rows[:, :-1], rows[:, -1].astype(int)


def prepare_2d(X, seed=42, standardize=False):
    """Return 2D coordinates from features X, optionally scaling columns first.

    Set standardize=True for Wine. Reuse one seeded t-SNE embedding across K.
    Input already in two dimensions skips projection.
    """
    features = np.asarray(X, dtype=float)
    if features.ndim != 2 or features.shape[1] < 2 or not np.isfinite(features).all():
        raise ValueError("Expected a finite matrix with at least two columns")
    if standardize:
        features = StandardScaler().fit_transform(features)
    if features.shape[1] == 2:
        return features.copy()
    return TSNE(random_state=seed, init="pca", learning_rate="auto",
                perplexity=30).fit_transform(features)


def _signature(X, seed):
    """Identify the input and preprocessing configuration for cached coordinates."""
    return f"v1:{sklearn.__version__}:{seed}:{sha256(X.tobytes()).hexdigest()}"


def load_prepared(name, seed=42):
    """Return cached 2D coordinates and labels, refreshing after input or seed changes."""
    key = name.strip().lower()
    if key == "pen-based digits":
        key = "pendigits"
    X, y = load_dataset(key)
    path = _DATA / "processed" / f"{key}.npz"
    signature = _signature(X, seed)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["signature"].item() == signature and np.array_equal(data["y"], y):
                return data["X"], y
    coords = prepare_2d(X, seed=seed, standardize=key == "wine")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(tmp, X=coords, y=y, signature=signature)
    Path(tmp.name).replace(path)
    return coords, y
