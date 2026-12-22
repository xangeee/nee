"""PyTorch models wrapped as scikit-learn regressors.

* TorchMLPRegressor  - feed-forward network on daily feature vectors.
* SequenceRegressor  - GRU / LSTM over the previous seq_len calendar days of
  the same tower.  Sequences are built inside fit/predict from the rows passed
  in, so a test tower's sequences are built from test-tower predictors only and
  no validation-tower information ever enters training.

Early stopping uses a site-grouped inner validation split (a random 15 % of
the training towers), never random rows and never the LOSO test tower.

X for SequenceRegressor contains two helper columns, _site (tower id)
and _day (integer day number); they are used to place rows on a daily
calendar and are not used as predictors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn

from .preprocessing import build_preprocessor
from .sequences import calendar_sequences  # shared with src.inference (no torch needed there)

SEED = 42


def _set_seed(seed, threads):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)


def _group_split(groups, frac, seed):
    rng = np.random.default_rng(seed)
    sites = np.unique(groups)
    n_val = max(1, int(round(frac * len(sites))))
    val_sites = rng.choice(sites, n_val, replace=False)
    return ~np.isin(groups, val_sites), np.isin(groups, val_sites)


class _MLP(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class _RNN(nn.Module):
    def __init__(self, n_in, hidden, cell, dropout, n_layers=1):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU())
        self.rnn = rnn(hidden, hidden, num_layers=n_layers, batch_first=True,
                       dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden // 2),
                                  nn.SiLU(), nn.Linear(hidden // 2, 1))

    def forward(self, x):
        h, _ = self.rnn(self.inp(x))
        return self.head(h[:, -1]).squeeze(-1)


def _train(net, get_batch, n_tr, n_va, y_tr, y_va, epochs, lr, batch, patience,
           weight_decay, seed):
    """Generic loop with Huber loss and early stopping on grouped validation."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.HuberLoss(delta=2.0)
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, history = np.inf, None, 0, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_tr, generator=g)
        for i in range(0, n_tr, batch):
            b = perm[i:i + batch]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(net(get_batch("tr", b)), y_tr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(get_batch("va", torch.arange(i, min(i + 4096, n_va))))
                            for i in range(0, n_va, 4096)])
            v = torch.sqrt(torch.mean((pv - y_va) ** 2)).item()
        history.append(v)
        sched.step(v)
        if v < best - 1e-4:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    return best, history


class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, hidden=(256, 128, 64), dropout=0.15, lr=1e-3, epochs=80,
                 batch=512, patience=10, weight_decay=1e-4, val_frac=0.15,
                 threads=2, random_state=SEED, impute="median"):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch = batch
        self.patience = patience
        self.weight_decay = weight_decay
        self.val_frac = val_frac
        self.threads = threads
        self.random_state = random_state
        self.impute = impute

    def fit(self, X, y, groups=None):
        _set_seed(self.random_state, self.threads)
        y = np.asarray(y, np.float32)
        groups = np.asarray(groups) if groups is not None else np.zeros(len(y))
        tr, va = _group_split(groups, self.val_frac, self.random_state)
        self.pre_ = build_preprocessor(scale=True, clip=True, impute=self.impute)
        Xt = self.pre_.fit_transform(np.asarray(X)[tr]).astype(np.float32)
        Xv = self.pre_.transform(np.asarray(X)[va]).astype(np.float32)
        self.net_ = _MLP(Xt.shape[1], self.hidden, self.dropout)
        data = {"tr": torch.from_numpy(Xt), "va": torch.from_numpy(Xv)}
        self.best_val_rmse_, self.history_ = _train(
            self.net_, lambda k, b: data[k][b], len(Xt), len(Xv),
            torch.from_numpy(y[tr]), torch.from_numpy(y[va]), self.epochs, self.lr,
            self.batch, self.patience, self.weight_decay, self.random_state)
        # Refit preprocessor statistics stay from the inner-train part (fine:
        # still training-fold-only information).
        return self

    def predict(self, X):
        Xt = torch.from_numpy(self.pre_.transform(np.asarray(X)).astype(np.float32))
        self.net_.eval()
        with torch.no_grad():
            return self.net_(Xt).numpy().astype(float)


class SequenceRegressor(BaseEstimator, RegressorMixin):
    """GRU/LSTM on per-tower daily sequences of length seq_len.

    Calendar gaps: missing days are forward-filled for up to ffill_limit
    days, otherwise set to the (scaled) training mean, i.e. 0; an extra
    observed channel tells the network which days are real observations.
    """

    def __init__(self, cell="gru", seq_len=30, hidden=64, dropout=0.2, lr=1e-3,
                 epochs=40, batch=256, patience=6, weight_decay=1e-4, val_frac=0.15,
                 ffill_limit=3, threads=2, random_state=SEED):
        self.cell = cell
        self.seq_len = seq_len
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch = batch
        self.patience = patience
        self.weight_decay = weight_decay
        self.val_frac = val_frac
        self.ffill_limit = ffill_limit
        self.threads = threads
        self.random_state = random_state

    # -- sequence construction ------------------------------------------------
    def _build(self, X: pd.DataFrame):
        """Return padded calendar array (T, F+1) and index of each input row."""
        feats = X.drop(columns=["_site", "_day"])
        Z = self.pre_.transform(feats.to_numpy()).astype(np.float32)
        arr, row_pos = calendar_sequences(Z, X["_site"].to_numpy(), X["_day"].to_numpy(),
                                          self.seq_len, self.ffill_limit)
        return torch.from_numpy(arr), torch.from_numpy(row_pos)

    def _windows(self, arr, ends):
        idx = ends[:, None] - torch.arange(self.seq_len - 1, -1, -1)[None, :]
        return arr[idx]

    def fit(self, X: pd.DataFrame, y, groups=None):
        _set_seed(self.random_state, self.threads)
        y = np.asarray(y, np.float32)
        groups = X["_site"].to_numpy()
        tr, va = _group_split(groups, self.val_frac, self.random_state)
        feats = X.drop(columns=["_site", "_day"]).to_numpy()
        self.pre_ = build_preprocessor(scale=True, clip=True, impute=True).fit(feats[tr])
        a_tr, e_tr = self._build(X[tr])
        a_va, e_va = self._build(X[va])
        data = {"tr": (a_tr, e_tr), "va": (a_va, e_va)}
        self.net_ = _RNN(a_tr.shape[1], self.hidden, self.cell, self.dropout)
        self.best_val_rmse_, self.history_ = _train(
            self.net_, lambda k, b: self._windows(data[k][0], data[k][1][b]),
            len(e_tr), len(e_va), torch.from_numpy(y[tr]), torch.from_numpy(y[va]),
            self.epochs, self.lr, self.batch, self.patience, self.weight_decay,
            self.random_state)
        return self

    def predict(self, X: pd.DataFrame):
        arr, ends = self._build(X)
        self.net_.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(ends), 4096):
                out.append(self.net_(self._windows(arr, ends[i:i + 4096])))
        return torch.cat(out).numpy().astype(float)
