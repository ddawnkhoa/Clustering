"""Comparison methods for the synthetic benchmarks."""
from sklearn.cluster import KMeans, SpectralClustering


def run_baselines(X, n_clusters, seed=42):
    """Return predicted label arrays keyed by method for the same features X.

    Supply the reference cluster count from Table 3 and a reproducible seed.
    The nearest-neighbor affinity and restart counts are project choices.
    """
    models = {
        "kmeans": KMeans(n_clusters=n_clusters, init="k-means++",
                         n_init=10, random_state=seed),
        "spectral": SpectralClustering(n_clusters=n_clusters,
                                       affinity="nearest_neighbors",
                                       n_neighbors=min(10, len(X) - 1),
                                       n_init=10, random_state=seed),
    }
    return {name: model.fit_predict(X) for name, model in models.items()}
