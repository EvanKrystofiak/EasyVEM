"""How good is the alignment? Each half of the frames is judged with the motion found from the other half alone.

The halves share scan lines but no tissue, so motion found in one can only help the other if it is real.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .solve import SolveConfig, _info, displacement

FAST = 6.0         # slices; only motion faster than this is judged, the slow part cannot be


def fast(a):
    return a - gaussian_filter1d(a, FAST, axis=0, mode="nearest")


def score(checks, halves, cfg=SolveConfig()):
    """{spacing: {method: numbers}} for the source, whole-frame shifts only, and the full correction."""
    P, out = checks["P"], {}
    for k in checks["left"][0]:
        out[k] = {}
        for name in ("source", "frames", "lines"):
            frame, band = [], []
            for i in (0, 1):                                        # motion found on side i, judged on the other
                G, b = _info(checks["left"][i][k], cfg)
                used = halves[i]
                X = dict(source=0 * used, frames=checks["rigid"][i], lines=used)[name]
                change = (X[k:] - X[:-k]) - (used[k:] - used[:-k])
                e = displacement(G, b) - np.einsum("bci,zi->zbc", P, change)
                w = np.stack([G[..., 0, 0], G[..., 1, 1]], -1)      # what each band knows about x and y
                whole = (e * w).sum(1) / np.maximum(w.sum(1), 1e-9)
                frame.append(fast(whole))
                keep = w >= np.quantile(w, 0.25, axis=(0, 1))
                band.append(np.where(keep, e - np.median(whole, 0), np.nan))
            f, b = np.concatenate(frame), np.concatenate(band)[..., 1]
            out[k][name] = dict(frame_x=float(np.sqrt((f[:, 0] ** 2).mean())), frame_y=float(np.sqrt((f[:, 1] ** 2).mean())),
                                bands_off=float(100 * np.mean(np.abs(b[np.isfinite(b)]) > 1)))
    return out


def agreement(halves, motion):
    """Difference between the two independent solutions, which bounds the error of the jitter correction."""
    a, b = (motion.shifts(fast(h), motion.at) for h in halves)
    err = np.sqrt(((a - b) ** 2).mean((0, 1))) / 2                  # the final fit uses both halves
    per = np.sqrt(((a - b)[..., 1] ** 2).mean(1)) / 2
    am, bm = a.mean(1), b.mean(1)
    la, lb = a[..., 1] - am[:, 1:], b[..., 1] - bm[:, 1:]
    c = lambda p, q: float(np.corrcoef(p.ravel(), q.ravel())[0, 1]) if p.std() > 0 and q.std() > 0 else 0.0
    slow = [h - fast(h) for h in halves]
    far = np.abs((slow[0] - slow[1]) - (slow[0] - slow[1]).mean(0)).max(0)
    return dict(error_x=float(err[0]), error_y=float(err[1]), frame_corr_x=c(am[:, 0], bm[:, 0]), frame_corr_y=c(am[:, 1], bm[:, 1]),
                line_corr=c(la, lb), slow_disagreement_x=float(far[0]), slow_disagreement_y=float(far[1:].max()), per_slice=per)
