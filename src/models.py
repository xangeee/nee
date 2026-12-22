"""Model registry: each entry is a factory returning an unfitted Pipeline.

Preprocessing choices per model family
--------------------------------------
* Linear / SVR / MLP : clip outliers + impute (+indicators) + scale
* RF / GB (sklearn)  : median impute (+indicators); no scaling / clipping needed
* HGB / XGB / LGBM / CatBoost : native NaN handling, no imputation, no scaling
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from .preprocessing import build_preprocessor

SEED = 42


class SubsampledRegressor(BaseEstimator, RegressorMixin):
    """Fit `estimator` on a random subsample of the training fold (for SVR,
    whose high computational cost).  Subsampling uses only training-fold rows."""

    def __init__(self, estimator, max_samples: int = 10000, random_state: int = SEED):
        self.estimator = estimator
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        idx = (rng.choice(len(y), self.max_samples, replace=False)
               if len(y) > self.max_samples else np.arange(len(y)))
        self.estimator_ = clone(self.estimator).fit(X[idx], y[idx])
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))


def _pipe(est, **pre):
    return Pipeline([("pre", build_preprocessor(**pre)), ("model", est)])


SCALED = dict(scale=True, clip=True, impute=True)
IMPUTED = dict(scale=False, clip=False, impute=True)
NATIVE = dict(scale=False, clip=False, impute=False)


def mean_predictor():
    return _pipe(DummyRegressor(strategy="mean"), **IMPUTED)


def linear():
    return _pipe(LinearRegression(), **SCALED)


def ridge(alpha=10.0):
    return _pipe(Ridge(alpha=alpha, random_state=SEED), **SCALED)


def random_forest(n_jobs=2, **kw):
    # max_samples=0.5: each tree bootstraps 50 % of the training rows -> ~3x
    # faster and slightly more decorrelated trees (daily rows are autocorrelated)
    params = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33,
                  max_samples=0.5, n_jobs=n_jobs, random_state=SEED) | kw
    return _pipe(RandomForestRegressor(**params), **IMPUTED)


def gradient_boosting(**kw):
    params = dict(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                  min_samples_leaf=20, loss="huber", random_state=SEED) | kw
    return _pipe(GradientBoostingRegressor(**params), **IMPUTED)


def hist_gradient_boosting(**kw):
    params = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                  min_samples_leaf=40, l2_regularization=1.0, random_state=SEED) | kw
    return _pipe(HistGradientBoostingRegressor(**params), **NATIVE)


def xgboost(n_jobs=2, **kw):
    from xgboost import XGBRegressor
    params = dict(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                  colsample_bytree=0.7, min_child_weight=10, reg_lambda=1.0,
                  tree_method="hist", n_jobs=n_jobs, random_state=SEED) | kw
    return _pipe(XGBRegressor(**params), **NATIVE)


def lightgbm(n_jobs=2, **kw):
    from lightgbm import LGBMRegressor
    params = dict(n_estimators=600, learning_rate=0.05, num_leaves=31,
                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=1.0, n_jobs=n_jobs,
                  random_state=SEED, verbose=-1) | kw
    return _pipe(LGBMRegressor(**params), **NATIVE)


def catboost(n_jobs=2, **kw):
    from catboost import CatBoostRegressor
    params = dict(iterations=1000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                  thread_count=n_jobs, random_seed=SEED, verbose=0,
                  allow_writing_files=False) | kw
    return _pipe(CatBoostRegressor(**params), **NATIVE)


def svr(max_samples=10000, **kw):
    params = dict(C=3.0, epsilon=0.2, gamma="scale") | kw
    return _pipe(SubsampledRegressor(SVR(**params), max_samples=max_samples), **SCALED)


REGISTRY = {
    "mean": mean_predictor,
    "linear": linear,
    "ridge": ridge,
    "rf": random_forest,
    "gbr": gradient_boosting,
    "hgb": hist_gradient_boosting,
    "xgb": xgboost,
    "lgbm": lightgbm,
    "catboost": catboost,
    "svr": svr,
}
