"""Ordinal multi-task CF with film similarity and time-conditioned attention."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn
from torch.nn import functional as F

from competition.masked_cf import sample_queries, tensors


def similarity_prior(ratings, target):
    """Estimate movie affinities on fitting users, relative to personal rating level."""
    observed = ratings > 0
    mean = ratings.sum(1) / observed.sum(1)
    centered = (ratings - mean[:, None]) * observed
    pooled = torch.cat((centered, (target - mean)[:, None]), 1)
    mask = torch.cat((observed, torch.ones_like(target[:, None], dtype=torch.bool)), 1)
    pooled = (pooled - pooled.sum(0) / mask.sum(0).clamp_min(1)) * mask
    norm = pooled.square().sum(0).sqrt().clamp_min(1)
    return ((pooled.T @ pooled) / (norm[:, None] * norm[None, :]))[:, :99]


class ConditionalRatings(nn.Module):
    def __init__(self, ratings, target):
        super().__init__()
        obs = ratings > 0
        self.register_buffer("means", ratings.sum(0) / obs.sum(0).clamp_min(1))
        self.register_buffer("freq", obs.float().mean(0))
        self.register_buffer("affinity", similarity_prior(ratings, target))
        self.register_buffer("stars", torch.arange(1, 6, dtype=torch.float32))
        self.user = nn.Sequential(
            nn.Linear(396, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(96, 40),
            nn.Tanh(),
        )
        self.items = nn.Embedding(100, 24)
        self.learned_affinity = nn.Parameter(torch.zeros(100, 99))
        self.decoder = nn.Sequential(
            nn.Linear(40 + 24 + 4 * 6, 72),
            nn.LayerNorm(72),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(72, 5),
        )
        self.film_logits = nn.Embedding(100, 5)
        counts = torch.stack(
            [
                torch.cat(((ratings == v).sum(0), (target == v).sum()[None]))
                for v in range(1, 6)
            ],
            1,
        )
        with torch.no_grad():
            self.film_logits.weight.copy_(
                torch.log((counts + 1) / (counts.sum(1, keepdim=True) + 5))
            )

    def forward(self, ratings, lags, visible, queries):
        obs = visible.float()
        deviations = (ratings - self.means) * obs
        bias = deviations.sum(1, keepdim=True) / (4 + obs.sum(1, keepdim=True))
        inputs = torch.cat(
            (
                (deviations - bias) * obs,
                obs - self.freq,
                (3 - ratings).clamp_min(0) * obs,
                (ratings - 4).clamp_min(0) * obs,
            ),
            1,
        )
        user = self.user(inputs)[:, None, :].expand(-1, queries.size(1), -1)
        query_days = torch.cat((lags, torch.zeros_like(lags[:, :1])), 1).gather(
            1, queries
        )
        distance = (lags[:, None, :] - query_days[:, :, None]).abs()
        log_affinity = 7 * self.affinity[queries] + self.learned_affinity[
            queries
        ].clamp(-2, 2)
        positive = torch.exp(log_affinity.clamp(-5, 5))
        negative = torch.exp((-log_affinity).clamp(-5, 5))
        nearby = 0.7 * (distance == 0) + 0.3 * torch.exp(-distance / 45)
        blocks = [user, self.items(queries)]
        markers = torch.stack(
            (
                deviations,
                (ratings - 3.5) * obs,
                (ratings <= 2) * obs,
                (ratings == 4) * obs,
                (ratings == 5) * obs,
            ),
            2,
        )
        # Compare similar and dissimilar titles globally and inside the target session.
        for weight in (positive, negative, nearby, nearby * positive):
            weights = weight * obs[:, None, :]
            count = weights.sum(2, keepdim=True)
            blocks.append(
                torch.cat(
                    ((weights @ markers) / (3 + count), torch.log1p(count) / 4), 2
                )
            )
        return self.film_logits(queries) + self.decoder(torch.cat(blocks, 2))


class AttentiveCF(RegressorMixin, BaseEstimator):
    def __init__(self, epochs=32, seed=42, batch_size=192, aux_weight=22):
        self.epochs = epochs
        self.seed = seed
        self.batch_size = batch_size
        self.aux_weight = aux_weight

    def train_epochs(self, frame, target, checkpoints=(), validation=None):
        from competition.validation import clipped_rmse
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        ratings, lags = tensors(frame)
        y = torch.tensor(np.array(target, copy=True), dtype=torch.float32)
        net = ConditionalRatings(ratings, y)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.04)
        self.network_ = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.975))
        scores = {}
        for epoch in range(1, self.epochs + 1):
            net.train()
            for rows in torch.randperm(len(y)).split(self.batch_size):
                batch = ratings[rows]
                visible, queries = sample_queries(batch, 12)
                logits = net(batch, lags[rows], visible, queries)
                actual = torch.cat((y[rows, None], batch.gather(1, queries[:, 1:])), 1)
                predicted = logits.softmax(2) @ net.stars
                categorical = F.cross_entropy(
                    logits.transpose(1, 2), actual.long() - 1, reduction="none"
                )
                loss = (predicted - actual).square() + 0.65 * categorical
                objective = (
                    loss[:, 0].mean() + self.aux_weight * loss[:, 1:].mean()
                ) / (1 + self.aux_weight)
                optimizer.zero_grad()
                objective.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2)
                optimizer.step()
                self.network_.update_parameters(net)
            if epoch in checkpoints:
                x_valid, y_valid = validation
                scores[epoch] = clipped_rmse(y_valid, self.predict(x_valid))
        return scores

    def fit(self, X, y):
        self.train_epochs(X, y)
        return self

    def predict(self, X):
        self.network_.eval()
        ratings, lags = tensors(X)
        result = []
        with torch.no_grad():
            for batch, days in zip(ratings.split(256), lags.split(256)):
                queries = torch.full((len(batch), 1), 99, dtype=torch.long)
                logits = self.network_(batch, days, batch > 0, queries)[:, 0, :]
                result.append(logits.softmax(1) @ self.network_.module.stars)
        return torch.cat(result).numpy().astype(float)
