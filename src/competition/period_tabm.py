"""Supervised TabM regression using the official implementation and the common period design."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from tabm import TabM

from competition.period_features import PeriodDesign
from competition.validation import clipped_rmse


class PeriodTabM(RegressorMixin, BaseEstimator):
    def __init__(self, use_period=False, prior=40, epochs=32, members=8, width=96, blocks=2,
                 dropout=0.15, learning_rate=0.001, batch_size=256, weight_decay=0.015, seed=42):
        self.use_period = use_period
        self.prior = prior
        self.epochs = epochs
        self.members = members
        self.width = width
        self.blocks = blocks
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.seed = seed

    @torch.no_grad()
    def forecast(self, matrix):
        self.net_.eval()
        outputs = [self.net_(batch).squeeze(-1).mean(1) for batch in matrix.split(self.batch_size)]
        return self.mean_ + self.sd_ * torch.cat(outputs).numpy().astype(float)

    def train_epochs(self, X, y, checkpoints=(), validation=None):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self.design_ = PeriodDesign(self.use_period, self.prior)
        matrix = torch.from_numpy(self.design_.fit_transform(X).astype(np.float32))
        self.mean_, self.sd_ = float(np.mean(y)), float(np.std(y)) or 1.0
        target = torch.tensor((y - self.mean_) / self.sd_, dtype=torch.float32)
        self.net_ = TabM.make(n_num_features=matrix.shape[1], d_out=1, k=self.members,
                              d_block=self.width, n_blocks=self.blocks, dropout=self.dropout)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        if validation is not None:
            valid_x, valid_y = validation
            valid_matrix = torch.from_numpy(self.design_.transform(valid_x).astype(np.float32))
        scores = {}
        order = torch.Generator().manual_seed(self.seed)
        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            for rows in torch.randperm(len(X), generator=order).split(self.batch_size):
                members = self.net_(matrix[rows]).squeeze(-1)
                # Each member learns the target separately. Evaluation averages their predictions.
                loss = (members - target[rows, None]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in checkpoints:
                scores[epoch] = clipped_rmse(valid_y, self.forecast(valid_matrix))
        return scores

    def fit(self, X, y):
        self.train_epochs(X, y)
        return self

    def predict(self, X):
        return self.forecast(torch.from_numpy(self.design_.transform(X).astype(np.float32)))
