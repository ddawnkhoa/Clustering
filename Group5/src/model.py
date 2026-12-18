"""DenMune, implemented from Abbas et al., arXiv:2309.13420v1, Algorithms 1-3."""

from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _neighbors(x, k):
    """Return directed adjacency for x, including ties at the kth distance."""
    tree = cKDTree(x)
    radii = tree.query(x, k=[k + 1])[0][:, 0]  # query includes self
    rows = tree.query_ball_point(x, np.nextafter(radii, np.inf))
    offsets = np.cumsum([0] + [len(row) for row in rows])
    indices = np.concatenate(rows)
    graph = csr_matrix((np.ones(len(indices), bool), indices, offsets),
                       shape=(len(x), len(x)))
    graph.setdiag(False)
    graph.eliminate_zeros()
    return graph


class DenMune:
    """Cluster Euclidean points with neighborhood size k.

    Input should already be projected to 2D for the paper experiments.
    Set assign_weak=False to return only the seed skeleton for ablation.
    recover_noise is an optional extension beyond Section 2.6. After seed
    voting, revisit type-2 candidates once in descending vote order.
    Only unanimous labeled mutual neighbors can recover a point.
    """

    def __init__(self, k, *, assign_weak=True, recover_noise=False):
        self.k = k
        self.assign_weak = assign_weak
        self.recover_noise = recover_noise

    def fit(self, X):
        """Fit an (n_samples, n_features) finite array X and return self."""
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Expected a finite sample-by-feature matrix")
        if (not isinstance(self.k, Integral) or isinstance(self.k, bool)
                or not 1 <= self.k < len(x)):
            raise ValueError("k must be an integer in [1, n_samples)")

        graph = _neighbors(x, int(self.k))
        self.votes_ = graph.getnnz(axis=0)
        mutual = graph.minimum(graph.T).tocsr()
        self.noise1_mask_ = mutual.getnnz(axis=1) == 0
        self.seed_mask_ = ~self.noise1_mask_ & (self.votes_ >= graph.getnnz(axis=1))
        self.weak_mask_ = ~(self.noise1_mask_ | self.seed_mask_)
        order = np.argsort(-self.votes_, kind="stable")
        seeds = order[self.seed_mask_[order]]

        # Merging overlapping closed seed neighborhoods is equivalent
        # to finding connected components of the mutual seed graph.
        self.n_clusters_, ids = connected_components(
            mutual[seeds][:, seeds], directed=False
        )
        labels = np.full(len(x), -1, dtype=int)
        labels[seeds] = ids
        if self.assign_weak:
            for i in order[self.weak_mask_[order]]:
                neighbors = mutual.indices[mutual.indptr[i]:mutual.indptr[i + 1]]
                voters = neighbors[self.seed_mask_[neighbors]]
                if len(voters):
                    # Sorted IDs break equal votes in favor of the first seed cluster.
                    clusters, counts = np.unique(labels[voters], return_counts=True)
                    labels[i] = clusters[counts.argmax()]
        self.recovered_mask_ = np.zeros(len(x), dtype=bool)
        if self.assign_weak and self.recover_noise:
            pending = order[(self.weak_mask_ & (labels < 0))[order]]
            for i in pending:
                neighbors = mutual.indices[mutual.indptr[i]:mutual.indptr[i + 1]]
                votes = labels[neighbors]
                votes = votes[votes >= 0]
                if votes.size and np.all(votes == votes[0]):
                    labels[i] = votes[0]
                    self.recovered_mask_[i] = True
        self.labels_ = labels
        self.noise2_mask_ = self.weak_mask_ & (labels == -1) & self.assign_weak
        return self

    def fit_predict(self, X):
        """Return one zero-based label per row of X, with -1 for unassigned rows."""
        return self.fit(X).labels_
