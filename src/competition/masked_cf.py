"""Predict a withheld rating using the same user encoder for all 100 movies."""

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import ShuffleSplit
from torch import nn

from competition.validation import clipped_rmse


def tensors(frame):
    # Column 99 (zero based) of the decoder is reserved for the target movie.
    ratings = np.nan_to_num(frame.iloc[:, :99].to_numpy(), nan=0.0)
    lags = np.nan_to_num(frame.iloc[:, 99:198].to_numpy(), nan=0.0)
    return (
        torch.tensor(ratings, dtype=torch.float32),
        torch.tensor(lags, dtype=torch.float32),
    )


class MaskedNetwork(nn.Module):
    def __init__(self, movie_means, frequency, width):
        super().__init__()
        self.register_buffer("means", movie_means)
        self.register_buffer("frequency", frequency)
        self.encoder = nn.Sequential(
            nn.Linear(396, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(0.23),
            nn.Linear(width, 48),
            nn.Tanh(),
        )
        self.decoder = nn.Linear(48, 100)
        self.skip = nn.Linear(198, 100, bias=False)
        self.affinity = nn.Parameter(torch.zeros(100, 99))
        self.session = nn.Sequential(nn.Linear(15, 32), nn.SiLU(), nn.Linear(32, 1))
        self.session_item = nn.Embedding(100, 4)
        nn.init.zeros_(self.session_item.weight)
        nn.init.normal_(self.skip.weight, std=0.003)
        nn.init.normal_(self.decoder.weight, std=0.025)

    def forward(self, ratings, lags, visible, queries, query_days=None):
        # Held-out movie ratings never enter either the global or the local branch.
        obs = visible.float()
        deviation = (ratings - self.means[:99]) * obs
        bias = deviation.sum(1, keepdim=True) / (4 + obs.sum(1, keepdim=True))
        centered = (deviation - bias) * obs
        implicit = obs - self.frequency
        inputs = torch.cat(
            (
                centered,
                implicit,
                (3 - ratings).clamp_min(0) * obs,
                (ratings - 4).clamp_min(0) * obs,
            ),
            1,
        )
        encoded = self.encoder(inputs)
        global_prediction = (
            self.means
            + bias
            + self.decoder(encoded)
            + self.skip(torch.cat((centered, implicit), 1))
        )
        if query_days is None:
            query_days = torch.cat((lags, torch.zeros_like(lags[:, :1])), 1).gather(
                1, queries
            )
        distance = (lags[:, None, :] - query_days[:, :, None]).abs()
        # Positive weights learn which movies are informative for each query film.
        affinity = torch.exp(self.affinity[queries].clamp(-3, 3)) * obs[:, None, :]
        summaries = []
        for locality in ((distance == 0).float(), torch.exp(-distance / 45)):
            weights = locality * affinity
            count = weights.sum(2)
            denominator = 3 + count
            summaries.extend(
                [
                    (weights * centered[:, None, :]).sum(2) / denominator,
                    (weights * (ratings[:, None, :] <= 2)).sum(2) / denominator,
                    (weights * (ratings[:, None, :] == 5)).sum(2) / denominator,
                    torch.log1p(count) / 3,
                ]
            )
        base = global_prediction.gather(1, queries)
        summaries.extend(
            [
                bias.expand_as(base),
                base - 3.5,
                (obs.sum(1, keepdim=True) / 99).expand_as(base),
            ]
        )
        context = torch.cat((torch.stack(summaries, 2), self.session_item(queries)), 2)
        return base + self.session(context).squeeze(2)


def sample_queries(ratings, n_aux):
    """Sample observed auxiliary labels and remove all of them from the context."""
    observed = ratings > 0
    sampled = (
        torch.rand_like(ratings).masked_fill(~observed, -1).topk(n_aux, dim=1).indices
    )
    visible = observed.scatter(1, sampled, False)
    target_column = torch.full_like(sampled[:, :1], 99)
    return visible, torch.cat((target_column, sampled), 1)


class MaskedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, epochs=24, seed=42, width=112, n_aux=10, batch_size=192):
        self.epochs = epochs
        self.seed = seed
        self.width = width
        self.n_aux = n_aux
        self.batch_size = batch_size

    def train_epochs(self, frame, target, checkpoints=(), validation=None):
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        ratings, lags = tensors(frame)
        labels = torch.tensor(np.array(target, copy=True), dtype=torch.float32)
        observed = ratings > 0
        if observed.sum(1).min() < self.n_aux:
            raise ValueError("Too few observed ratings for auxiliary masking")
        means = ratings.sum(0) / observed.sum(0).clamp_min(1)
        means = torch.cat((means, labels.mean().reshape(1)))
        self.network_ = MaskedNetwork(means, observed.float().mean(0), self.width)
        optimizer = torch.optim.AdamW(
            self.network_.parameters(), lr=0.0018, weight_decay=0.045
        )
        scores = {}
        for epoch in range(1, self.epochs + 1):
            self.network_.train()
            # One shuffled pass per epoch. Only the current fitting users supply labels.
            for rows in torch.randperm(len(labels)).split(self.batch_size):
                batch = ratings[rows]
                visible, queries = sample_queries(batch, self.n_aux)
                predictions = self.network_(batch, lags[rows], visible, queries)
                auxiliary_y = batch.gather(1, queries[:, 1:])
                loss = (predictions[:, 0] - labels[rows]).square().mean() + 3 * (
                    predictions[:, 1:] - auxiliary_y
                ).square().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network_.parameters(), 2)
                optimizer.step()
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
        predictions = []
        with torch.no_grad():
            for batch, days in zip(ratings.split(256), lags.split(256)):
                queries = torch.full((len(batch), 1), 99, dtype=torch.long)
                predictions.append(self.network_(batch, days, batch > 0, queries)[:, 0])
        return torch.cat(predictions).numpy().astype(float)


def tune_masked(model, frame, target, config):
    """Choose training duration on internal users, then refit on every training row."""
    settings = config["inner_cv"]
    train, validation = next(ShuffleSplit(**settings).split(frame))
    epochs = config["epoch_grid"]
    model.set_params(epochs=max(epochs))
    scores = model.train_epochs(
        frame.iloc[train],
        target[train],
        epochs,
        (frame.iloc[validation], target[validation]),
    )
    best = min(scores, key=scores.get)
    table = pd.DataFrame(
        [dict(epochs=e, inner_rmse=s, selected=e == best) for e, s in scores.items()]
    )
    model.set_params(epochs=best).fit(frame, target)
    return model, best, table, [(train, validation)]
