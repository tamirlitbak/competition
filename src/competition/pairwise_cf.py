"""Learn auxiliary film preferences with both query ratings hidden, then predict target stars."""

import hashlib

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from competition.collaborative import MovieFactors
from competition.neighborhood_boost import NeighborhoodBoost


class UntiedPairs:
    """Sample each user's unordered, differently rated movie pairs with equal probability."""

    def __init__(self, ratings):
        counts = np.column_stack([(ratings == k).sum(1) for k in range(1, 6)])
        self.low, self.high = np.triu_indices(5, k=1)
        mass = counts[:, self.low] * counts[:, self.high]
        self.users = np.flatnonzero(mass.sum(1) > 0)
        counts = counts[self.users]
        self.counts = counts
        self.starts = counts.cumsum(1) - counts
        self.cumulative = mass[self.users].cumsum(1)
        self.order = np.argsort(np.where(ratings[self.users] > 0, ratings[self.users], 6), axis=1)

    def draw(self, rng, n_pairs):
        # Choose two star levels in proportion to the number of available film pairs.
        shape = (len(self.users), n_pairs)
        draw = rng.random(shape) * self.cumulative[:, -1:]
        group = (draw[:, :, None] >= self.cumulative[:, None, :]).sum(2)
        rows = np.arange(len(self.users))[:, None]

        def movie(level):
            position = self.starts[rows, level] + (rng.random(shape) * self.counts[rows, level]).astype(int)
            return self.order[rows, position]

        low, high = movie(self.low[group]), movie(self.high[group])
        high_first = rng.random(shape) < 0.5
        return np.where(high_first, high, low), np.where(high_first, low, high), high_first


def rating_inputs(frame):
    ratings = np.nan_to_num(frame.iloc[:, :99].to_numpy(), nan=0).astype(np.int64)
    lags = np.nan_to_num(frame.iloc[:, 99:198].to_numpy(), nan=0).astype(np.float32)
    return torch.from_numpy(ratings), torch.from_numpy(lags)


class PreferenceEncoder(nn.Module):
    """A film's utility depends on persistent taste and the ratings near its query day."""

    def __init__(self, factors):
        super().__init__()
        basis = torch.tensor(factors.basis, dtype=torch.float32)
        initial = basis * (len(basis) / basis.shape[1])**0.5
        means = torch.tensor(factors.means, dtype=torch.float32)
        self.register_buffer("means", means)
        self.register_buffer("movie_ids", torch.arange(len(means)))
        self.slope = nn.Parameter(initial.clone())
        self.selection = nn.Parameter(torch.zeros_like(initial))
        self.tails = nn.Parameter(torch.zeros_like(initial))
        self.global_loadings = nn.Parameter(initial.clone())
        self.local_loadings = nn.Parameter(0.40 * initial.clone())
        self.bias = nn.Parameter(1.5 * (means - means.mean()))

    def evidence(self, ratings):
        delta = ratings - self.means
        return (self.selection + delta[:, :, None] * self.slope
                + (delta.abs() - 0.8)[:, :, None] * self.tails)

    @staticmethod
    def proximity(gap):
        return 0.7 * (gap == 0) + 0.3 * torch.exp(-gap.abs() / 45)

    def pair_logits(self, r, days, left, right):
        # Each pair gets its own mask. Both values and both selection contributions disappear.
        visible = ((r > 0)[:, None, :] & (self.movie_ids != left[:, :, None])
                   & (self.movie_ids != right[:, :, None])).float()
        evidence = self.evidence(r)
        history = (visible @ evidence) / (4 + visible.sum(2, keepdim=True)).sqrt()

        def score(query):
            query_day = days.gather(1, query)
            nearby = visible * self.proximity(days[:, None, :] - query_day[:, :, None])
            local = (nearby @ evidence) / (4 + nearby.sum(2, keepdim=True)).sqrt()
            return (self.bias[query] + (history * self.global_loadings[query]).sum(2)
                    + (local * self.local_loadings[query]).sum(2))

        return score(left) - score(right)

    def target_features(self, r, days):
        # Score auxiliary films at the target date. Remove each film's own contribution
        # before scoring it, then compare its predicted and observed personal rank.
        observed = (r > 0).float()
        nearby = observed * self.proximity(days)
        evidence = self.evidence(r)
        def states(weight):
            weighted = evidence * weight[:, :, None]
            total, count = weighted.sum(1), weight.sum(1, keepdim=True)
            whole = total / (4 + count).sqrt()
            excluded = (total[:, None, :] - weighted) / (4 + count - weight).sqrt()[:, :, None]
            return whole, excluded
        stable, stable_loo = states(observed)
        local, local_loo = states(nearby)
        utility = (self.bias + (stable_loo * self.global_loadings).sum(2)
                   + (local_loo * self.local_loadings).sum(2))
        score = utility.numpy()
        mask = observed.numpy().astype(bool)
        rank_gap = (rankdata(np.where(mask, r.numpy(), np.nan), axis=1, nan_policy="omit")
                    - rankdata(np.where(mask, score, np.nan), axis=1, nan_policy="omit"))
        rank_gap = np.nan_to_num(rank_gap) / mask.sum(1, keepdims=True)
        return np.column_stack([stable.numpy(), local.numpy(), score, rank_gap])


class PairwisePreferenceBoost(NeighborhoodBoost):
    def __init__(self, epochs=20, pairs_per_user=12, diagnostic_pairs=32, width=16,
                 batch_size=192, learning_rate=0.004, iterations=440, depth=5, seed=42):
        super().__init__(residual=True, seed=seed, iterations=iterations, depth=depth)
        self.epochs = epochs
        self.pairs_per_user = pairs_per_user
        self.diagnostic_pairs = diagnostic_pairs
        self.width = width
        self.batch_size = batch_size
        self.learning_rate = learning_rate

    def fit(self, X, y):
        torch.set_num_threads(1)
        r, days = rating_inputs(X)
        factors = MovieFactors(self.width).fit(X.iloc[:, :99].to_numpy())
        self.encoder_ = PreferenceEncoder(factors)
        pairs = UntiedPairs(r.numpy())
        self.n_train_pairs_ = self.epochs * len(pairs.users) * self.pairs_per_user
        rng = np.random.default_rng(self.seed)
        optimizer = torch.optim.AdamW(self.encoder_.parameters(), lr=self.learning_rate, weight_decay=0.04)
        for _ in range(self.epochs):
            left, right, label = [torch.from_numpy(a) for a in pairs.draw(rng, self.pairs_per_user)]
            order = rng.permutation(len(pairs.users))
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                users = pairs.users[idx]
                logits = self.encoder_.pair_logits(r[users], days[users], left[idx], right[idx])
                loss = F.binary_cross_entropy_with_logits(logits, label[idx].float())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.encoder_.parameters(), 2)
                optimizer.step()
        self.encoder_.eval()
        # The target head is identical in both arms and sees only this fit's target labels.
        return super().fit(X, y)

    @torch.no_grad()
    def fixed_inputs(self, frame):
        original, neutral = super().fixed_inputs(frame)
        r, days = rating_inputs(frame)
        extra = [self.encoder_.target_features(a, b) for a, b in zip(r.split(128), days.split(128))]
        return np.column_stack([original, np.vstack(extra)]), neutral

    @torch.no_grad()
    def pair_diagnostics(self, frame, fold):
        r, days = rating_inputs(frame)
        pairs = UntiedPairs(r.numpy())
        left, right, labels = [torch.from_numpy(a) for a in pairs.draw(
            np.random.default_rng(self.seed + 1000 + fold), self.diagnostic_pairs)]
        parts = []
        for start in range(0, len(pairs.users), 128):
            batch = slice(start, start + 128)
            users = pairs.users[batch]
            parts.append(self.encoder_.pair_logits(r[users], days[users], left[batch], right[batch]))
        logits = torch.cat(parts)
        truth = labels.float()
        def accuracy(score):
            return ((score * (2 * truth - 1) > 0).float() + 0.5 * (score == 0)).mean().item()
        movie_only = self.encoder_.means[left] - self.encoder_.means[right]
        # Fingerprint the held-out users, ordered pairs and answers to verify matched evaluation.
        digest = hashlib.sha256()
        for array in (frame.index.to_numpy()[pairs.users], left.numpy(), right.numpy(), labels.numpy()):
            digest.update(np.ascontiguousarray(array, dtype="<i8").tobytes())
        return dict(pair_users=len(pairs.users), pair_draws=truth.numel(), pair_hash=digest.hexdigest(),
                    pair_accuracy=accuracy(logits), pair_log_loss=F.binary_cross_entropy_with_logits(logits, truth).item(),
                    movie_mean_accuracy=accuracy(movie_only), training_pair_draws=self.n_train_pairs_)
