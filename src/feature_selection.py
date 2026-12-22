"""Fold-safe feature selection (after feature engineering).

FoldFeatureSelector is placed as the first step of
every model pipeline, so it is refitted on the training towers of each LOSO
fold: the held-out tower never influences which features are kept.

Two stages, both fitted on the training data only:

1. Redundancy filter - features are visited in order of decreasing relevance
   (|Spearman rho| with NEE) and a feature is dropped if |rho| with an
   already kept feature exceeds redundancy (default 0.95). From the 
   vegetation indices only the most target-relevant member survives.
   This matters for the next stage. Permutation importance breaks 
   down when features are near-duplicates.
2. Ranking of the surviving features by method and keeping the best k:

   * "corr"          |Spearman rho| with NEE (univariate filter).
   * "mrmr"          minimum-redundancy-maximum-relevance: greedy, relevance
                     |rho_y| minus mean |rho| with the already selected features.
   * "lgbm_gain"     split-gain importance of a quick LightGBM (embedded).
   * "grouped_perm"  It runs an inner GroupKFold over the training towers. 
                    Each inner fold holds out whole towers.In each inner fold it 
                    fits a quick LightGBM on the inner-training towers and computes 
                    a baseline error on the inner-held-out towers. The error metric is _tower_rmse, 
                    the mean of per-tower RMSEs. Every tower counts equally, no matter how many 
                    rows it has, so towers with long records can't dominate. For each feature, 
                    it shuffles that column within the validation rows, re-predicts, 
                    and records how much the error went up. It then restores the column. 
                    Importance is the error increase averaged over the inner folds.

Columns whose names start with _ (such as _site and _day) are metadata that the sequence models need. 
They're set aside as passthrough_ and never scored or dropped.
If no groups argument is given, _site is used as the tower label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import GroupKFold

SEED = 42
METHODS = ("corr", "mrmr", "lgbm_gain", "grouped_perm")


def _quick_lgbm(n_jobs, seed):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         n_jobs=n_jobs, random_state=seed, verbose=-1)


def _tower_rmse(y, p, g):
    e = pd.DataFrame({"e2": (np.asarray(p) - np.asarray(y)) ** 2, "g": g})
    return float(np.sqrt(e.groupby("g").e2.mean()).mean())


class FoldFeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, k: int = 30, method: str = "grouped_perm", redundancy: float = 0.95,
                 n_inner: int = 3, max_rows: int = 20000, n_jobs: int = 2,
                 random_state: int = SEED):
        self.k = k
        self.method = method
        self.redundancy = redundancy
        self.n_inner = n_inner
        self.max_rows = max_rows
        self.n_jobs = n_jobs
        self.random_state = random_state

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y, groups=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FoldFeatureSelector needs a DataFrame (feature names).")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        y = np.asarray(y, float)
        if groups is None and "_site" in X.columns:
            groups = X["_site"].to_numpy()
        self.passthrough_ = [c for c in X.columns if str(c).startswith("_")]
        cols = [c for c in X.columns if c not in self.passthrough_]
        F = X[cols]
        rng = np.random.default_rng(self.random_state)
        sub = (rng.choice(len(F), self.max_rows, replace=False) if len(F) > self.max_rows
               else np.arange(len(F)))
        # Spearman = Pearson on ranks (NaN kept out of the ranks, pairwise)
        R = F.iloc[sub].rank()
        yr = pd.Series(y[sub]).rank().to_numpy()
        self.relevance_ = R.corrwith(pd.Series(yr, index=R.index)).abs().fillna(0.0)
        corr = R.corr().abs().fillna(0.0)

        # 1. redundancy filter
        kept, self.dropped_redundant_ = [], {}
        for c in self.relevance_.sort_values(ascending=False).index:
            hit = next((k for k in kept if corr.loc[c, k] > self.redundancy), None)
            if hit is None:
                kept.append(c)
            else:
                self.dropped_redundant_[c] = hit
        self.n_after_redundancy_ = len(kept)

        # 2. ranking
        if self.method == "corr":
            scores = self.relevance_[kept]
            order = list(scores.sort_values(ascending=False).index)
        elif self.method == "mrmr":
            order, left = [], list(kept)
            scores = pd.Series(np.nan, index=kept)
            while left and len(order) < self.k:
                red = (corr.loc[left, order].mean(axis=1) if order
                       else pd.Series(0.0, index=left))
                s = self.relevance_[left] - red
                best = s.idxmax()
                scores[best] = s[best]
                order.append(best)
                left.remove(best)
        elif self.method == "lgbm_gain":
            m = _quick_lgbm(self.n_jobs, self.random_state).fit(F[kept], y)
            scores = pd.Series(m.booster_.feature_importance("gain"), index=kept)
            order = list(scores.sort_values(ascending=False).index)
        else:  # grouped_perm
            if groups is None:
                raise ValueError("grouped_perm needs groups (fit(..., groups=) or a _site column)")
            g = np.asarray(groups)
            n_inner = min(self.n_inner, len(np.unique(g)))
            imp = pd.Series(0.0, index=kept)
            for tr, va in GroupKFold(n_splits=n_inner).split(F, y, g):
                m = _quick_lgbm(self.n_jobs, self.random_state).fit(F.iloc[tr][kept], y[tr])
                Xv = F.iloc[va][kept].copy()
                base = _tower_rmse(y[va], m.predict(Xv), g[va])
                for c in kept:
                    orig = Xv[c].to_numpy().copy()
                    Xv[c] = orig[rng.permutation(len(orig))]
                    imp[c] += (_tower_rmse(y[va], m.predict(Xv), g[va]) - base) / n_inner
                    Xv[c] = orig
            scores = imp
            order = list(scores.sort_values(ascending=False).index)
        self.scores_ = scores
        self.selected_ = order[: self.k]
        return self

    def transform(self, X: pd.DataFrame):
        return X[self.selected_ + self.passthrough_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_ + self.passthrough_, dtype=object)


class SelectedModel(BaseEstimator, RegressorMixin):
    """Feature selection + any estimator, with one fit(X, y, groups) call.
    Estimator is the actual prediction model that runs after feature selection.

    The selector is fitted first (on the same training rows, with the tower
    groups), the estimator is then fitted on the selected columns; groups are
    forwarded to the estimator only if its fit accepts them (MLP / two-stage
    early stopping).  Works for sklearn Pipelines, TorchMLPRegressor,
    SequenceRegressor (passes _site/_day through) and TwoStageNEE."""

    def __init__(self, estimator, selector=None):
        self.estimator = estimator
        self.selector = selector

    def fit(self, X, y, groups=None):
        # The groups are tower IDs, one label per row
        import inspect
        from sklearn.base import clone
        self.selector_ = clone(self.selector if self.selector is not None else FoldFeatureSelector())
        self.selector_.fit(X, y, groups=groups)
        Xs = self.selector_.transform(X)
        self.estimator_ = clone(self.estimator)
        takes_groups = "groups" in inspect.signature(self.estimator_.fit).parameters
        if takes_groups and groups is not None:
            self.estimator_.fit(Xs, y, groups=groups)
        else:
            self.estimator_.fit(Xs, y)
        return self

    @property
    def selected_(self):
        return self.selector_.selected_

    def predict(self, X):
        return self.estimator_.predict(self.selector_.transform(X))

    def components(self, X):
        """Two-stage diagnostics (TwoStageNEE.components) on the selected features."""
        return self.estimator_.components(self.selector_.transform(X))
