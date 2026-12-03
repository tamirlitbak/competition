"""Conditional categorical recommender with tied movie factors and exact query masking."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn
from torch.nn import functional as F


def tensors(frame):
    r = np.nan_to_num(frame.iloc[:, :99].to_numpy(), nan=0).astype(np.int64)
    lag = np.nan_to_num(frame.iloc[:, 99:198].to_numpy(), nan=0).astype(np.float32)
    return torch.from_numpy(r), torch.from_numpy(lag)


class ConditionalEnergy(nn.Module):
    def __init__(self, ratings, y, width):
        super().__init__()
        full = torch.cat([ratings, y[:, None]], dim=1)
        counts = torch.stack([(full == v).sum(0) for v in range(1, 6)], dim=1).float() + 1
        freq = counts / counts.sum(1, keepdim=True)
        self.register_buffer("frequency", freq)
        self.register_buffer("movie_index", torch.arange(99))
        self.register_buffer("stars", torch.arange(1, 6).float())
        self.register_buffer("popularity", (ratings > 0).float().mean(0))
        self.bias = nn.Parameter(torch.log(freq))
        self.taste = nn.Parameter(torch.randn(100, 5, width) * 0.10)
        self.session = nn.Parameter(torch.randn(100, 5, width) * 0.085)
        self.implicit = nn.Parameter(torch.randn(99, width) * 0.06)
        self.hidden_bias = nn.Parameter(torch.zeros(width))
        # Give adjacent response levels a shared linear taste direction at initialization.
        with torch.no_grad():
            for factors in (self.taste, self.session):
                slope = torch.randn(100, 1, width) * 0.17
                factors.add_((self.stars - 3)[None, :, None] * slope)

    def forward(self, r, lag, query):
        visible = r > 0
        code = (r - 1).clamp_min(0)
        qday = torch.cat([lag, torch.zeros_like(lag[:, :1])], 1).gather(1, query)
        other = (self.movie_index != query[:, :, None]) & visible[:, None, :]
        # Leave out only the requested movie. Other queries in the same mini-batch
        # keep their own visible histories, including films sampled as other queries.
        mass = other.float()
        gap = (qday[:, :, None] - lag[:, None, :]).abs()
        nearby = mass * (0.70 * (gap == 0) + 0.30 * torch.exp(-gap / 50))
        freq = self.frequency[:99, :, None]
        def evidence(weights, factors):
            centered = factors[:99] - (freq * factors[:99]).sum(1, keepdim=True)
            gathered = centered[self.movie_index, code]
            return (weights @ gathered) / (4 + weights.sum(2, keepdim=True)).sqrt()
        hidden = evidence(mass, self.taste)
        selected = ((mass - self.popularity) * (self.movie_index != query[:, :, None])).matmul(self.implicit)
        hidden = hidden + selected / 8 + self.hidden_bias
        local = evidence(nearby, self.session)
        # Summing the two hidden states of a binary latent unit gives softplus.
        # The same five category embeddings encode observed ratings and score choices.
        def energy(state, factors):
            weights = factors[query]
            return (F.softplus(state[:, :, None, :] + weights)
                    - F.softplus(state[:, :, None, :]) - 0.5 * weights).sum(-1)
        logits = self.bias[query] + energy(hidden, self.taste) + energy(local, self.session)
        # A smoothed personal response distribution supplies an explicit star-scale prior.
        onehot = F.one_hot(code, 5).float()
        personal = (mass + nearby) @ onehot
        prior = (personal + 2) / (personal.sum(2, keepdim=True) + 10)
        return logits + 0.55 * prior.log()


class EnergyCF(RegressorMixin, BaseEstimator):
    def __init__(self, epochs=36, width=32, auxiliary=8, seed=42):
        self.epochs = epochs
        self.width = width
        self.auxiliary = auxiliary
        self.seed = seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        r, days = tensors(X)
        y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        self.model_ = ConditionalEnergy(r, y, self.width)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=0.004, weight_decay=0.09)
        checkpoints = []
        for epoch in range(1, self.epochs + 1):
            if epoch == 1 + self.epochs * 2 // 3:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.40
            for rows in torch.randperm(len(y)).split(256):
                batch = r[rows]
                # Sample observed auxiliary responses uniformly within each user.
                aux = torch.multinomial((batch > 0).float(), self.auxiliary, replacement=False)
                query = torch.cat([torch.full_like(aux[:, :1], 99), aux], 1)
                observed = torch.cat([y[rows, None], batch.gather(1, aux)], 1)
                logits = self.model_(batch, days[rows], query)
                ce = F.cross_entropy(logits.transpose(1, 2), observed - 1, reduction="none")
                mean = logits.softmax(2) @ self.model_.stars
                losses = ce + 0.40 * (mean - observed).square()
                loss = losses[:, 0].mean() + 2.5 * losses[:, 1:].mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), 3)
                optimizer.step()
            if epoch in {max(1, self.epochs * 2 // 3), max(1, self.epochs * 5 // 6), self.epochs}:
                checkpoints.append({k: v.detach().clone() for k, v in self.model_.named_parameters()})
        with torch.no_grad():
            for key, parameter in self.model_.named_parameters():
                parameter.copy_(torch.stack([s[key] for s in checkpoints]).mean(0))
        return self

    def predict(self, X):
        r, days = tensors(X)
        predictions = []
        with torch.no_grad():
            for batch, lag in zip(r.split(256), days.split(256)):
                query = torch.full((len(batch), 1), 99, dtype=torch.long)
                logits = self.model_(batch, lag, query)
                predictions.append((logits[:, 0].softmax(1) @ self.model_.stars).numpy())
        return np.concatenate(predictions)
