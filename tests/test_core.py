import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from qc18 import features, model, submit, validate


def shells(shape=(40, 96, 96), n=12, r=7, seed=0):
    """Synthetic vesicle membranes: hollow spheres."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape)
    m = np.zeros(shape, bool)
    for c in rng.integers([r + 2] * 3, np.array(shape) - r - 2, size=(n, 3)):
        d = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
        m |= (d > r - 1.5) & (d < r + 0.5)
    return m


def degrade(gt, kind, rng):
    if kind == "drop":
        lab, n = ndi.label(gt)
        return gt & ~np.isin(lab, rng.choice(np.arange(1, n + 1), n // 2, replace=False))
    if kind == "noise":
        return gt ^ (rng.random(gt.shape) < 0.01)
    if kind == "erode":
        return ndi.binary_erosion(gt) | (gt & (rng.random(gt.shape) < 0.3))
    return gt.copy()


def test_metrics():
    gt = shells()
    assert validate.dice(gt, gt) == 1.0
    assert validate.object_f1(gt, gt) == 1.0
    assert features.ring_features(gt)["ring_frac"] > 0.5
    assert validate.aurc([3, 2, 1], [1.0, 0.5, 0.0]) < validate.aurc([1, 2, 3], [1.0, 0.5, 0.0])


def test_ranking_pipeline(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for r in range(6):
        gt = shells(seed=r)
        for kind in ["none", "drop", "noise", "erode"]:
            c = degrade(gt, kind, rng)
            rows.append({"roi": f"roi{r}", "file": f"roi{r}_pred_{kind}.mrc",
                         "dice": validate.dice(c, gt),
                         **features.shape_features(c), **features.ring_features(c)})
    df = model.add_relative_volume(pd.DataFrame(rows))
    cols = ["fragment_frac", "roughness", "ring_frac", "rel_volume"]
    norm = pd.concat([df[["roi", "file", "dice"]], model.within_roi(df, cols)], axis=1)

    def fit_score(train, test):
        return model.PairwiseRanker(cols).fit(train, "dice").score(test)

    norm["score"] = validate.leave_one_group_out(norm, fit_score)
    assert validate.spearman_per_roi(norm, "score", "dice").mean() > 0.5
    submit.write_ranking(norm, "score", tmp_path / "ranking.csv")
