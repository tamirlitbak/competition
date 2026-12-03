"""Learn user tastes from stars and, optionally, which auxiliary ratings are observed."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold
from torch import nn
from torch.nn import functional as F

from competition.collaborative import CollaborativeRegressor
from competition.masked_cf import tensors
from competition.validation import clipped_rmse


def sample_optional_movies(n_users, count, generator):
    """Draw independent uniform movie positions, including genuinely missing entries."""
    return 14 + torch.rand(n_users, 85, generator=generator).topk(count, dim=1).indices


class TasteEncoder(nn.Module):
    def __init__(self, means, frequencies, width, rank):
        super().__init__()
        self.register_buffer("means", means)
        self.register_buffer("frequencies", frequencies)
        self.encoder = nn.Sequential(
            nn.Linear(99 * 5, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Dropout(0.15), nn.Linear(width, rank), nn.Tanh(),
        )
        self.stars = nn.Linear(rank, 99)
        self.presence = nn.Linear(rank, 85)
        self.target = nn.Linear(rank, 1)
        # Start at training-movie prevalences, mean stars and zero correction.
        with torch.no_grad():
            self.presence.bias.copy_(frequencies[14:].clamp(0.001, 0.999).logit())
            self.presence.weight.zero_()
            self.target.weight.zero_()
            self.target.bias.zero_()

    def movie_inputs(self, ratings, lags):
        observed = (ratings > 0).float()
        delta = (ratings - self.means) * observed
        same = (lags == 0).float() * observed
        close = (-lags.abs() / 45).exp() * observed
        return torch.stack([delta, observed - self.frequencies, same, close, close * delta], dim=2)

    def context(self, inputs, queries=None):
        if queries is not None:
            # Remove all five channels, including dates and the presence flag.
            # There are no user summaries that could preserve a queried film's values.
            inputs = inputs.clone()
            inputs.scatter_(1, queries[:, :, None].expand(-1, -1, inputs.shape[2]), 0.0)
        return self.encoder(inputs.flatten(1))


class ObservationCF(RegressorMixin, BaseEstimator):
    def __init__(self, presence_weight=1.0, epochs=18, width=64, rank=16,
                 batch_size=192, queries=16, rating_weight=0.8, seed=42):
        self.presence_weight = presence_weight
        self.epochs = epochs
        self.width = width
        self.rank = rank
        self.batch_size = batch_size
        self.queries = queries
        self.rating_weight = rating_weight
        self.seed = seed

    def base_model(self, n):
        # The shared temporal ridge supplies a strong estimate before the correction.
        return CollaborativeRegressor(rank=10, temporal=True, landmarks=256,
                                      seed=self.seed, alpha=0.5 * n)

    def train_epochs(self, X, y, checkpoints=(), validation=None):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        y = np.asarray(y)
        held_out_base = np.empty(len(y))
        for fit, held in KFold(3, shuffle=True, random_state=self.seed).split(X):
            base = self.base_model(len(fit)).fit(X.iloc[fit], y[fit])
            held_out_base[held] = base.predict(X.iloc[held])
        self.base_ = self.base_model(len(X)).fit(X, y)
        target_residual = torch.tensor(y - held_out_base, dtype=torch.float32)

        ratings, lags = tensors(X)
        observed = ratings > 0
        means = ratings.sum(0) / observed.sum(0).clamp_min(1)
        net = TasteEncoder(means, observed.float().mean(0), self.width, self.rank)
        self.network_ = net
        inputs = net.movie_inputs(ratings, lags)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.04)
        generator = torch.Generator().manual_seed(self.seed + 7)
        scores = {}
        if validation is not None:
            valid_x, valid_y = validation
            valid_base = self.base_.predict(valid_x)
            valid_inputs = net.movie_inputs(*tensors(valid_x))

        def score_epoch(epoch):
            if epoch in checkpoints:
                net.eval()
                scores[epoch] = clipped_rmse(valid_y, valid_base + self.corrections(valid_inputs))
                net.train()

        score_epoch(0)
        for epoch in range(self.epochs):
            if epoch == 12:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.35
            for rows in torch.randperm(len(X), generator=generator).split(self.batch_size):
                q = sample_optional_movies(len(rows), self.queries, generator)
                batch = inputs[rows]
                target_adjustment = net.target(net.context(batch)).squeeze(1)
                hidden = net.context(batch, q)
                stars = net.stars(hidden).gather(1, q) + means[q]
                true_stars = ratings[rows].gather(1, q)
                seen = true_stars > 0
                # Every queried position has a presence label. Only observed stars have a rating loss.
                star_loss = ((stars - true_stars).square() * seen).sum() / seen.sum().clamp_min(1)
                logits = net.presence(hidden).gather(1, q - 14)
                presence_loss = F.binary_cross_entropy_with_logits(logits, seen.float())
                loss = (F.mse_loss(target_adjustment, target_residual[rows])
                        + self.rating_weight * star_loss + self.presence_weight * presence_loss)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2)
                optimizer.step()
            score_epoch(epoch + 1)
        net.eval()
        return scores

    def fit(self, X, y):
        self.train_epochs(X, y)
        return self

    @torch.no_grad()
    def corrections(self, inputs):
        net = self.network_
        return torch.cat([net.target(net.context(batch)).squeeze(1)
                          for batch in inputs.split(self.batch_size)]).numpy()

    @torch.no_grad()
    def predict(self, X):
        inputs = self.network_.movie_inputs(*tensors(X))
        return self.base_.predict(X) + self.corrections(inputs)

    @torch.no_grad()
    def presence_diagnostics(self, X, fold):
        """Score held-out presence only, using the same masked queries for both arms."""
        net = self.network_
        ratings, lags = tensors(X)
        inputs = net.movie_inputs(ratings, lags)
        q = sample_optional_movies(len(X), self.queries,
                                   torch.Generator().manual_seed(10000 + self.seed + fold))
        actual = (ratings.gather(1, q) > 0).float()
        logits = torch.cat([net.presence(net.context(batch, ids)).gather(1, ids - 14)
                            for batch, ids in zip(inputs.split(self.batch_size), q.split(self.batch_size))])
        prevalence = net.frequencies[q].clamp(0.001, 0.999)
        return dict(query_count=q.numel(), observed_count=int(actual.sum()),
                    prevalence_logloss=F.binary_cross_entropy(prevalence, actual).item(),
                    presence_logloss=F.binary_cross_entropy_with_logits(logits, actual).item())
