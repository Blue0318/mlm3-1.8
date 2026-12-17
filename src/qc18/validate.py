"""True quality where ground truth exists, and the validation metrics.
All metrics are computed per ROI before averaging."""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0


def object_f1(pred, gt, iou=0.5, min_size=0):
    """Per-object F1: a predicted object is found when its IoU with a true object exceeds 0.5
    (IoU > 0.5 makes the matching one-to-one). Predicted components smaller than min_size
    are ignored, mirroring the minimum-size filter applied to the vesicle ground truth."""
    pred = np.asarray(pred, bool)
    if min_size:
        lab, _ = ndi.label(pred)
        pred = np.isin(lab, np.flatnonzero(np.bincount(lab.ravel()) >= min_size)) & pred
    lp, n_p = ndi.label(pred)
    lg, n_g = ndi.label(np.asarray(gt, bool))
    if n_p == 0 or n_g == 0:
        return float(n_p == n_g)
    both = (lp > 0) & (lg > 0)
    pairs = lp[both].astype(np.int64) * (n_g + 1) + lg[both]
    keys, inter = np.unique(pairs, return_counts=True)
    ip, ig = keys // (n_g + 1), keys % (n_g + 1)
    sp, sg = np.bincount(lp.ravel()), np.bincount(lg.ravel())
    tp = np.unique(ip[inter / (sp[ip] + sg[ig] - inter) > iou]).size
    return 2 * tp / (n_p + n_g)


def spearman_per_roi(df, score, target):
    return df.groupby("roi").apply(
        lambda d: spearmanr(d[score], d[target]).statistic if d[target].nunique() > 1 else np.nan,
        include_groups=False)


def top1(df, score, target):
    """Per ROI: did we pick the best, and how much true quality did the pick lose."""
    def one(d):
        pick, best = d.loc[d[score].idxmax(), target], d[target].max()
        return pd.Series({"hit": float(pick == best), "loss": best - pick})
    return df.groupby("roi").apply(one, include_groups=False)


def aurc(confidence, quality):
    """Area under the risk-coverage curve; risk = 1 - quality of the accepted items."""
    order = np.argsort(-np.asarray(confidence))
    risk = 1 - np.asarray(quality, float)[order]
    return float(np.mean(np.cumsum(risk) / np.arange(1, risk.size + 1)))


def leave_one_group_out(df, fit_score, group="roi"):
    """Out-of-fold scores: fit_score(train_df, test_df) -> scores for test_df.
    Every modelling choice must happen inside fit_score, never on the held-out group."""
    out = pd.Series(np.nan, index=df.index)
    for g in df[group].unique():
        test = df[group] == g
        out[test] = fit_score(df[~test], df[test])
    return out
