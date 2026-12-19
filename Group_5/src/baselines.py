"""Reference cluster counts are used only by the two supervised-count baselines."""
from sklearn.cluster import KMeans, SpectralClustering


def run_baselines(X, n_clusters, seed=42):
    """Return labels for both sklearn defaults (paper §4.2) given X, count and seed."""
    return {name: cls(n_clusters=n_clusters, random_state=seed).fit_predict(X)
            for name, cls in (("kmeans", KMeans), ("spectral", SpectralClustering))}
