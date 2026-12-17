"""Within-ROI normalisation and a pairwise linear ranker.

Score s_k = w . f_k. Trained on pairs from the same ROI: P(i better than j) =
sigmoid(w . (f_i - f_j)). With one known best per ROI (lamellae) this is the
pairwise form of the conditional logit P(k best) = softmax_k(s)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def add_relative_volume(df):
    """Labelled volume relative to the ROI median: the one measure that sees missing objects."""
    df = df.copy()
    df["rel_volume"] = df["volume"] / df.groupby("roi")["volume"].transform("median")
    return df


def within_roi(df, cols, how="rank"):
    """Rank (percentile) or z-score each measure among the candidates of its ROI.
    Ranks are preferred for small groups: with 2 candidates z-scores are always +-0.71."""
    g = df.groupby("roi")[cols]
    if how == "rank":
        return g.rank(pct=True)
    z = (df[cols] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return z.fillna(0.0)


def make_pairs(df, cols, target):
    """Difference vectors for every within-ROI pair whose targets differ, both orientations."""
    X, y = [], []
    for _, d in df.groupby("roi"):
        f, t = d[cols].to_numpy(float), d[target].to_numpy(float)
        i, j = np.triu_indices(len(d), 1)
        keep = t[i] != t[j]
        diff = f[i[keep]] - f[j[keep]]
        lab = (t[i[keep]] > t[j[keep]]).astype(int)
        X += [diff, -diff]
        y += [lab, 1 - lab]
    return np.vstack(X), np.concatenate(y)


class PairwiseRanker:
    def __init__(self, cols, C=1.0):
        self.cols, self.C = list(cols), C

    def fit(self, df, target):
        X, y = make_pairs(df, self.cols, target)
        self.scale_ = X.std(0) + 1e-12
        lr = LogisticRegression(C=self.C, fit_intercept=False, max_iter=1000)
        lr.fit(X / self.scale_, y)
        self.coef_ = lr.coef_.ravel() / self.scale_
        return self

    def score(self, df):
        return df[self.cols].to_numpy(float) @ self.coef_

    def weights(self):
        return pd.Series(self.coef_, self.cols).sort_values(key=abs, ascending=False)


def signed_rank_score(df, signs):
    """Training-free baseline: average of within-ROI ranks with signs fixed from
    physics, e.g. {'fragment_frac': -1, 'contrast': +1}."""
    r = within_roi(df, list(signs))
    return sum(s * r[c] for c, s in signs.items()) / len(signs)
