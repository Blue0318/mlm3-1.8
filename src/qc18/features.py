"""Per-candidate measures. Every shape measure is a fraction of the candidate's own
size, so large and small labels compare fairly (Zenk et al. 2025 on size bias)."""
import numpy as np
from scipy import ndimage as ndi


def shape_features(mask, min_size=50, smooth=3, open_size=7):
    """Mask-only measures, valid in 2D and 3D. `mask` is boolean."""
    m = np.asarray(mask, bool)
    vol = int(m.sum())
    if vol == 0:
        return {"volume": 0}
    lab, n = ndi.label(m)
    sizes = np.bincount(lab.ravel())[1:]
    smoothed = ndi.uniform_filter(m.astype(np.float32), smooth) > 0.5
    opened = ndi.binary_opening(m, structure=np.ones((open_size,) * m.ndim, bool))
    border = np.zeros_like(m)
    for ax in range(m.ndim):
        idx = [slice(None)] * m.ndim
        idx[ax] = [0, -1]
        border[tuple(idx)] = True
    return {
        "volume": vol,
        "n_components": n,
        "largest_frac": sizes.max() / vol,
        "fragment_frac": sizes[sizes < min_size].sum() / vol,
        "roughness": (m ^ smoothed).sum() / vol,
        "surface_frac": (m & ~ndi.binary_erosion(m)).sum() / vol,
        "blob_frac": opened.sum() / vol,
        "hole_frac": (ndi.binary_fill_holes(m) & ~m).sum() / vol,
        "edge_frac": (m & border).sum() / vol,
    }


def ring_features(mask, arc_range=(20, 60)):
    """Vesicles: share of the label forming closed rings in each XY slice (axis 0 = z),
    and share in short open arcs. Counted per slice because the missing wedge removes
    vesicle tops and bottoms, so rings close only within slices."""
    m = np.asarray(mask, bool)
    vol = m.sum()
    if vol == 0:
        return {"ring_frac": 0.0, "arc_frac": 0.0}
    ring = arc = 0
    for sl in m:
        if not sl.any():
            continue
        lab, _ = ndi.label(sl)
        holes = ndi.binary_fill_holes(sl) & ~sl
        closed = np.unique(lab[ndi.binary_dilation(holes) & sl])
        is_ring = np.isin(lab, closed[closed > 0])
        ring += is_ring.sum()
        sizes = np.bincount(lab.ravel())
        open_lab = np.where(is_ring, 0, lab)
        short = np.flatnonzero((sizes >= arc_range[0]) & (sizes <= arc_range[1]))
        arc += np.isin(open_lab, short[short > 0]).sum()
    return {"ring_frac": ring / vol, "arc_frac": arc / vol}


def robust_sigma(image, step=4):
    x = np.asarray(image, np.float32)[tuple(slice(None, None, step) for _ in image.shape)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12


def highpass(image, sigma=20):
    """Remove slow brightness changes before contrast measures."""
    img = np.asarray(image, np.float32)
    return img - ndi.gaussian_filter(img, sigma)


def boundary_contrast(image, mask, width=2, sigma=None):
    """(mean just outside - mean just inside) / noise sigma. A label shifted off the
    structure it should follow loses this contrast."""
    m = np.asarray(mask, bool)
    if not m.any():
        return {"contrast": np.nan}
    outer = ndi.binary_dilation(m, iterations=width) & ~m
    inner = m & ~ndi.binary_erosion(m, iterations=width)
    img = np.asarray(image, np.float32)
    sigma = sigma or robust_sigma(img)
    return {"contrast": (img[outer].mean() - img[inner].mean()) / sigma}


def multiclass_features(mask, classes=range(1, 5), **kw):
    """Lamellae: shape measures per class, keys prefixed c<k>_."""
    out = {}
    for k in classes:
        for name, v in shape_features(np.asarray(mask) == k, **kw).items():
            out[f"c{k}_{name}"] = v
    return out
