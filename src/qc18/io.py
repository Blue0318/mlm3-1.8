"""File discovery and loading for the three 1.8 datasets."""
from pathlib import Path

import numpy as np
import pandas as pd

PRED_TAG = "_pred_"


def roi_of(path):
    """ROI name is the part of the file name before '_pred_'."""
    name = Path(path).name
    if PRED_TAG not in name:
        raise ValueError(f"no '{PRED_TAG}' in {name}")
    return name.split(PRED_TAG)[0]


def list_candidates(pred_dir, pattern="*"):
    """One row per prediction file: roi, file, path. Prints candidates per ROI."""
    paths = sorted(p for p in Path(pred_dir).rglob(pattern) if p.is_file() and PRED_TAG in p.name)
    df = pd.DataFrame({"roi": [roi_of(p) for p in paths],
                       "file": [p.name for p in paths],
                       "path": [str(p) for p in paths]})
    print(df.groupby("roi").size().describe().to_string())
    return df


def load(path, mmap=False):
    """Load an image or mask as a numpy array (MRC, TIFF, NPY, PNG)."""
    path = Path(path)
    ext = "".join(path.suffixes[-2:]).lower() if path.suffix == ".gz" else path.suffix.lower()
    if ext in (".mrc", ".rec", ".map"):
        import mrcfile
        opener = mrcfile.mmap if mmap else mrcfile.open
        with opener(path, permissive=True) as f:
            return np.asarray(f.data) if mmap else f.data.copy()
    if ext in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(path)
    if ext == ".npy":
        return np.load(path, mmap_mode="r" if mmap else None)
    if ext in (".png", ".jpg", ".jpeg"):
        from skimage.io import imread
        return imread(path)
    raise ValueError(f"unsupported file type: {path.name}")


def binarise(mask):
    return np.asarray(mask) > 0


def check_labels(mask, allowed=range(5)):
    """Lamellae: reject any class value outside 0-4."""
    bad = np.setdiff1d(np.unique(mask), list(allowed))
    if bad.size:
        raise ValueError(f"unexpected label values {bad}")
    return mask
