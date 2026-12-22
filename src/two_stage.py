"""Two-stage NEE model: sink/source classifier + one regressor per class.

Stage 1  classifier  : P(source | x), source = NEE > 0 (sink = NEE <= 0).
Stage 2  regressors  : MLP trained only on observed-sink training days and MLP
                       trained only on observed-source training days.

Prediction modes
----------------
* hard (default): the classifier decides the class and
  only the corresponding regressor is used.  With sign_consistent=True the
  regressor output is clipped to the predicted class (sink <= 0 < source), so
  the predicted sign is exactly the classifier's decision and the predicted
  magnitude comes from the class-specific regressor.
* soft (variant): probability-weighted mixture
  p_source * f_source(x) + (1 - p_source) * f_sink(x)
  (the expected NEE under the classifier's probabilities).

All three components are fitted on the training fold only (the estimator is
refitted from scratch in every LOSO fold), so no information from the
validation tower enters any stage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from .dl import TorchMLPRegressor
from .models import SEED

SOURCE_MIN = 1e-3   # smallest positive value used to keep "source" predictions > 0


def lgbm_classifier(n_jobs=2, **kw):
    from lightgbm import LGBMClassifier
    params = dict(n_estimators=600, learning_rate=0.05, num_leaves=31,
                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=1.0, class_weight="balanced",
                  n_jobs=n_jobs, random_state=SEED, verbose=-1) | kw
    return LGBMClassifier(**params)


class TwoStageNEE(BaseEstimator, RegressorMixin):
    def __init__(self, classifier_params=None, regressor_params=None, mode="hard",
                 sign_consistent=True, threshold=0.5, threads=2, random_state=SEED):
        self.classifier_params = classifier_params
        self.regressor_params = regressor_params
        self.mode = mode
        self.sign_consistent = sign_consistent
        self.threshold = threshold
        self.threads = threads
        self.random_state = random_state

    def _mlp(self):
        return TorchMLPRegressor(threads=self.threads, random_state=self.random_state,
                                 **(self.regressor_params or {}))

    def fit(self, X, y, groups=None):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y, float)
        groups = np.asarray(groups) if groups is not None else np.zeros(len(y))
        source = y > 0
        self.clf_ = lgbm_classifier(n_jobs=self.threads, random_state=self.random_state,
                                    **(self.classifier_params or {}))
        self.clf_.fit(X, source.astype(int))
        # class-specific regressors: each sees only its own class of training days;
        # early stopping inside the MLP uses a tower-grouped split of those days
        self.reg_sink_ = self._mlp().fit(X[~source], y[~source], groups=groups[~source])
        self.reg_source_ = self._mlp().fit(X[source], y[source], groups=groups[source])
        return self

    def components(self, X):
        """All stage outputs for every row (used for diagnostics)."""
        X = pd.DataFrame(X)
        p = self.clf_.predict_proba(X)[:, 1]
        f_sink = self.reg_sink_.predict(X)
        f_source = self.reg_source_.predict(X)
        is_source = p >= self.threshold
        hard_sink = np.minimum(f_sink, 0.0) if self.sign_consistent else f_sink
        hard_source = np.maximum(f_source, SOURCE_MIN) if self.sign_consistent else f_source
        return pd.DataFrame({
            "p_source": p,
            "f_sink": f_sink,
            "f_source": f_source,
            "pred_hard": np.where(is_source, hard_source, hard_sink),
            "pred_soft": p * f_source + (1 - p) * f_sink,
        })

    def predict(self, X):
        c = self.components(X)
        return c["pred_hard" if self.mode == "hard" else "pred_soft"].to_numpy()
