"""Add interpretable genre comparisons to the existing cross-fitted residual booster."""

import numpy as np

from competition.neighborhood_boost import NeighborhoodBoost


def verify_titles(path, anchors):
    titles = [line.split(",", 1)[1] for line in path.read_text(encoding="latin1").splitlines() if line.strip()]
    if len(titles) != 99:
        raise ValueError("Expected the 99 auxiliary movie titles in column order")
    for group in anchors:
        entries = group["titles"]
        positions = [position for position, _ in entries]
        if len(positions) != len(set(positions)) or any(
            not 1 <= pos <= 99 or titles[pos - 1] != title for pos, title in entries
        ):
            raise ValueError("Genre anchors disagree with the supplied movie titles")


def genre_views(frame, anchors):
    ratings = frame.iloc[:, :99].to_numpy()
    lags = frame.iloc[:, 99:198].to_numpy()
    observed = np.isfinite(ratings)
    stars = np.arange(1, 6)
    personal = np.column_stack([(ratings == k).sum(1) for k in stars]) + 1
    personal = personal / personal.sum(1, keepdims=True)
    baseline = personal @ stars
    same = (lags == 0)
    near = np.where(observed, np.exp(-np.abs(lags) / 30), 0)
    fields = []
    for weights in (observed, same, near):
        distributions = {}
        for group in anchors:
            genre, entries = group["name"], group["titles"]
            positions = [position - 1 for position, _ in entries]
            w = weights[:, positions]
            r = ratings[:, positions]
            support = w.sum(1)
            histogram = np.column_stack([(w * (r == k)).sum(1) for k in stars])
            # Four personal pseudo-ratings stabilize small or empty genre histories.
            prob = (histogram + 4 * personal) / (support[:, None] + 4)
            distributions[genre] = prob
            fields.extend([support / len(positions), prob @ stars - baseline,
                           prob[:, :2].sum(1), prob[:, 4]])
        romantic = distributions["romantic_comedy"]
        for genre, prob in distributions.items():
            if genre != "romantic_comedy":
                # Probability that a romantic comedy beats a draw from the other genre;
                # a tie earns half a comparison. Both films belong to this user's history.
                mid_cdf = np.cumsum(prob, axis=1) - prob / 2
                fields.append((romantic * mid_cdf).sum(1) - 0.5)
    return np.column_stack(fields)


class GenrePreferenceBoost(NeighborhoodBoost):
    def __init__(self, genre_anchors, residual=True, seed=42, iterations=440, depth=5):
        super().__init__(residual=residual, seed=seed, iterations=iterations, depth=depth)
        self.genre_anchors = genre_anchors

    def fixed_inputs(self, frame):
        original, neutral = super().fixed_inputs(frame)
        return np.column_stack([original, genre_views(frame, self.genre_anchors)]), neutral
