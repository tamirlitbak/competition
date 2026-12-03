"""Learn how a movie's rating compares with other ratings from the same occasion."""

import numpy as np

from competition.session_kernel import SessionKernel, TasteGeometry


def occasion_features(X, factors, relevance):
    ratings = X.iloc[:, :99].to_numpy()
    lags = X.iloc[:, 99:198].to_numpy()
    visible = np.isfinite(ratings)
    _, _, expected = factors.transform(ratings)
    innovations = np.where(visible, ratings - expected, 0)
    ordinary = np.nanmean(ratings, axis=1)
    matrices = [np.zeros_like(ratings) for _ in range(5)]
    summaries = []
    for row, seen in enumerate(visible):
        r, gap = ratings[row, seen], lags[row, seen]
        delta = innovations[row, seen]
        days, group, size = np.unique(gap, return_inverse=True, return_counts=True)
        total = np.bincount(group, weights=r)
        surprises = np.bincount(group, weights=delta)
        related = np.bincount(group, weights=relevance[seen])
        counts = np.vstack([np.bincount(group, weights=r == v) for v in range(1, 6)]).T
        # Exclude the movie itself from each peer average. Small batches borrow
        # strength from the person's other films. A singleton has zero peer surprise.
        peers = size[group] - 1
        level = (total[group] - r + 4 * ordinary[row]) / (peers + 4)
        other_delta = (surprises[group] - delta) / (peers + 4)
        rank = ((counts.cumsum(1) - 0.5 * counts)[group, r.astype(int)-1] - 0.5) / np.maximum(peers, 1)
        matrices[0][row, seen] = r - level
        matrices[1][row, seen] = delta - other_delta
        matrices[2][row, seen] = other_delta
        matrices[3][row, seen] = (rank - 0.5) * peers / (peers + 4)
        matrices[4][row, seen] = (related[group] - relevance[seen] - peers) / (peers + 4)
        # Compare the target occasion to other actual occasions. For a day without
        # auxiliary movies the denominators keep the context at its prior value.
        fields = [np.log1p(len(days)), np.log1p(size.max()), np.mean(size == 1)]
        for eligible in (days == 0, days < 0, days > 0):
            positions = np.flatnonzero(eligible)
            if not len(positions):
                fields.extend([0.0] * 11)
                continue
            g = positions[np.argmin(np.abs(days[positions]))]
            fields.extend([1, np.log1p(abs(days[g])), np.log1p(size[g]),
                           (total[g] - ordinary[row] * size[g]) / (size[g]+4),
                           surprises[g] / (size[g]+4), (related[g] - size[g]) / (size[g]+4)])
            fields.extend(counts[g] / (size[g]+4))
        summaries.append(fields)
    return [*matrices, np.array(summaries)]


class OccasionGeometry(TasteGeometry):
    def fit(self, X, y):
        super().fit(X, y)
        features = occasion_features(X, self.factors, self.relevance)
        floors = [0.30, 0.25, 0.15, 0.12, 0.10, 0.15]
        self.occasion_scales = [(v.mean(0), np.maximum(v.std(0), f)) for v, f in zip(features, floors)]
        return self

    def transform(self, X):
        baseline = super().transform(X)
        features = occasion_features(X, self.factors, self.relevance)
        parts = [np.sqrt(0.68) * baseline]
        weights = [0.075, 0.055, 0.055, 0.04, 0.035, 0.06]
        for j, (v, (mean, scale), w) in enumerate(zip(features, self.occasion_scales, weights)):
            relevance = self.relevance if j < 5 else 1
            normalized = np.clip((v - mean) / scale, -4.5, 4.5)
            parts.append(normalized * np.sqrt(w * relevance / v.shape[1]))
        return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)


class OccasionKernel(SessionKernel):
    """Use the same inner penalty selection and exact solver as the session kernel."""
    geometry_class = OccasionGeometry
