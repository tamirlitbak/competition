"""Learn transferable, date-aware movie preferences without target-film labels."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from torch import nn

from competition.collaborative import CollaborativeDesign, ridge_path
from competition.masked_cf import MaskedNetwork, sample_queries, tensors


class TransferCF(RegressorMixin, BaseEstimator):
    def __init__(self, epochs=36, seed=42, penalty=0.52, width=112):
        self.epochs = epochs
        self.seed = seed
        self.penalty = penalty
        self.width = width

    def pretrain(self, frame):
        # Only the auxiliary 99 movies supply responses to representation learning.
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        ratings, lags = tensors(frame)
        observed = ratings > 0
        means = ratings.sum(0) / observed.sum(0).clamp_min(1)
        self.network_ = MaskedNetwork(
            torch.cat((means, means.mean()[None])), observed.float().mean(0), self.width
        )
        optimizer = torch.optim.AdamW(
            self.network_.parameters(), lr=0.0018, weight_decay=0.05
        )
        for epoch in range(self.epochs):
            if epoch == self.epochs * 2 // 3:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.35
            self.network_.train()
            for rows in torch.randperm(len(ratings)).split(192):
                batch = ratings[rows]
                visible, queries = sample_queries(batch, 14)
                queries = queries[:, 1:]
                prediction = self.network_(batch, lags[rows], visible, queries)
                loss = (prediction - batch.gather(1, queries)).square().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network_.parameters(), 2)
                optimizer.step()
        self.network_.eval()

    def preferences(self, frame):
        ratings, lags = tensors(frame)
        result = []
        # Hide each proxy movie before predicting its rating at the target date.
        # Five interleaved groups make this practical, including for new test users.
        with torch.no_grad():
            for batch, days in zip(ratings.split(192), lags.split(192)):
                outlook = torch.zeros_like(batch)
                ordinary = torch.zeros_like(batch)
                for offset in range(5):
                    movies = torch.arange(offset, 99, 5)
                    queries = movies.expand(len(batch), -1)
                    visible = batch > 0
                    visible[:, movies] = False
                    outlook[:, movies] = self.network_(
                        batch,
                        days,
                        visible,
                        queries,
                        query_days=torch.zeros_like(queries),
                    )
                    ordinary[:, movies] = self.network_(batch, days, visible, queries)
                result.append(torch.cat((outlook, outlook - ordinary), 1).numpy())
        return np.concatenate(result)

    def design(self, frame, fit=False):
        matrix = self.static_.transform(frame, fit=fit)
        profiles = self.preferences(frame)
        if fit:
            self.scale_ = StandardScaler().fit(profiles)
        features = (profiles - self.scale_.mean_) / np.maximum(self.scale_.scale_, 0.15)
        return np.column_stack([matrix, features])

    def fit(self, X, y):
        self.pretrain(X)
        self.static_ = CollaborativeDesign(10, True, 384, self.seed)
        features = self.design(X, fit=True)
        self.coef_, self.intercept_ = ridge_path(
            features, np.asarray(y), [self.penalty * len(X)]
        )[0]
        return self

    def predict(self, X):
        return self.design(X) @ self.coef_ + self.intercept_
