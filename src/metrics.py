"""Regression and carbon sink/source metrics for signed NEE.

Conventions
-----------
* Sink   : NEE < -eps      (CO2 uptake)
* Source : NEE > +eps      (CO2 release)
* Neutral: |NEE| <= eps    (sign not resolvable given measurement uncertainty)

MBE (mean bias error) = mean(predicted − observed). 
A positive MBE means the model predicts NEE that is too high: too much emission or too little uptake. 

eps is a dead band around zero. 
EPS_GRID = (0, 0.25, 0.5, 1.0) test how much the sign metrics depend on it. 

"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score)

SINK, SOURCE = 0, 1
EPS_DEFAULT = 0.0
EPS_GRID = (0.0, 0.25, 0.5, 1.0)


def regression_metrics(y, p) -> dict:
    # r is the Pearson correlation. 
    # It's set to NaN if there are 2 or fewer points or either series is constant.
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    err = p - y
    n = len(y)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(err ** 2) / ss_tot if ss_tot > 0 else np.nan
    r = np.corrcoef(y, p)[0, 1] if n > 2 and y.std() > 0 and p.std() > 0 else np.nan
    return {
        "n": n,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(r2),
        "mbe": float(np.mean(err)),
        "r": float(r),
    }


def sign_metrics(y, p, eps: float = EPS_DEFAULT) -> dict:
    """Binary sink/source metrics. Positive class for precision/recall = sink."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    keep = np.abs(y) > eps if eps > 0 else np.ones_like(y, bool)
    yc = (y[keep] > 0).astype(int)          # 1 = source, 0 = sink
    pc = (p[keep] > 0).astype(int)
    out = {"eps": eps, "n_binary": int(keep.sum()), "n_neutral": int((~keep).sum()),
           "frac_sink_obs": float(np.mean(yc == SINK)) if keep.any() else np.nan}
    if keep.sum() == 0:
        return out | {k: np.nan for k in ["accuracy", "balanced_accuracy", "mcc",
                                          "precision_sink", "recall_sink", "f1_sink",
                                          "precision_source", "recall_source",
                                          "f1_source", "f1_macro"]}
    two_classes = len(np.unique(yc)) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(zero_division=np.nan)
        out.update({
            "accuracy": accuracy_score(yc, pc),
            # If a tower only shows one observed class (a tower that is always a sink 
            # in the test period), balanced accuracy, MCC and macro F1 are undefined, 
            # so they're set to NaN instead of producing misleading values.
            "balanced_accuracy": balanced_accuracy_score(yc, pc) if two_classes else np.nan,
            # mcc (Matthews correlation, ranging from −1 to 1, robust to imbalance)
            "mcc": matthews_corrcoef(yc, pc) if two_classes else np.nan,
            "precision_sink": precision_score(yc, pc, pos_label=SINK, **kw),
            "recall_sink": recall_score(yc, pc, pos_label=SINK, **kw),
            "f1_sink": f1_score(yc, pc, pos_label=SINK, **kw),
            "precision_source": precision_score(yc, pc, pos_label=SOURCE, **kw),
            "recall_source": recall_score(yc, pc, pos_label=SOURCE, **kw),
            "f1_source": f1_score(yc, pc, pos_label=SOURCE, **kw),
        })
        out["f1_macro"] = (np.nanmean([out["f1_sink"], out["f1_source"]])
                           if two_classes else np.nan)
    cm = confusion_matrix(yc, pc, labels=[SINK, SOURCE])
    # sink_as_source: observed sink predicted as source, and vice versa
    out.update({"tn_sink_ok": int(cm[0, 0]), "sink_as_source": int(cm[0, 1]),
                "source_as_sink": int(cm[1, 0]), "tp_source_ok": int(cm[1, 1])})
    return out


def classify3(x, eps):
    x = np.asarray(x, float)
    return np.where(x < -eps, "sink", np.where(x > eps, "source", "neutral"))


def three_class_confusion(y, p, eps) -> pd.DataFrame:
    labels = ["sink", "neutral", "source"]
    cm = confusion_matrix(classify3(y, eps), classify3(p, eps), labels=labels)
    return pd.DataFrame(cm, index=[f"obs_{l}" for l in labels],
                        columns=[f"pred_{l}" for l in labels])


def all_metrics(y, p, eps: float = EPS_DEFAULT) -> dict:
    # merges the regression and sign metrics into one dictionary (| is dictionary union)
    return regression_metrics(y, p) | sign_metrics(y, p, eps)


def per_site_metrics(pred: pd.DataFrame, eps: float = EPS_DEFAULT,
                     site_col="site_id", obs="obs", prd="pred") -> pd.DataFrame:
    # groups the predictions by site_id and computes all_metrics for each tower, giving one row per tower
    rows = []
    for site, g in pred.groupby(site_col):
        rows.append({site_col: site} | all_metrics(g[obs], g[prd], eps))
    return pd.DataFrame(rows)


HEADLINE = ["rmse", "mae", "r2", "mbe", "r", "balanced_accuracy", "f1_macro", "mcc",
            "accuracy", "f1_sink", "f1_source"]


def aggregate_site_metrics(site_df: pd.DataFrame, min_n: int = 1,
                           cols=HEADLINE) -> pd.Series:
    """Mean / median / std across towers (towers weighted equally)."""
    d = site_df[site_df["n"] >= min_n]
    out = {}
    for c in cols:
        v = d[c].astype(float)
        out[f"{c}_mean"] = v.mean()
        out[f"{c}_median"] = v.median()
        out[f"{c}_std"] = v.std()
    out["n_sites"] = len(d)
    return pd.Series(out)


def summarize(pred: pd.DataFrame, model_name: str, eps: float = EPS_DEFAULT,
              min_n: int = 30) -> tuple[pd.DataFrame, pd.Series]:
    """Per-site table + one-row summary (site-aggregated and pooled)."""
    site = per_site_metrics(pred, eps)
    agg_all = aggregate_site_metrics(site, 1)
    agg_big = aggregate_site_metrics(site, min_n).add_prefix(f"n{min_n}_")
    pooled = pd.Series(all_metrics(pred["obs"], pred["pred"], eps)).add_prefix("pooled_")
    summary = pd.concat([pd.Series({"model": model_name, "eps": eps}), agg_all, agg_big, pooled])
    site.insert(0, "model", model_name)
    return site, summary
