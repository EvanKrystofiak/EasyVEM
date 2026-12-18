"""Looks for problems in the slices before anything is aligned."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import median_filter

BLOCK = 48


def _one(vol, z):
    n = vol.shape[0]
    f = [vol.float(i) for i in range(z, min(z + 3, n))]
    a = f[0]
    detail = cv2.GaussianBlur(a, (0, 0), 1) - cv2.GaussianBlur(a, (0, 0), 2)
    out = dict(mean=float(a.mean()), sd=float(a.std()), detail=float(detail.std()), blank=float(np.mean(a == a.flat[0])))
    if len(f) > 1:
        out["same_as_next"] = bool(np.array_equal(a, f[1]))
    # Noise shared with the next slice, in the smoothest blocks. Faint structure is shared with the slice after that
    # as well, noise is not, so the difference between the two is what counts.
    h, w = a.shape[0] // BLOCK * BLOCK, a.shape[1] // BLOCK * BLOCK
    if h and w and len(f) == 3:
        q = [(v - cv2.GaussianBlur(v, (0, 0), 3))[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).transpose(0, 2, 1, 3)
             .reshape(-1, BLOCK * BLOCK) for v in f]
        s = np.max([v.std(1) for v in q], axis=0)
        pick = np.argsort(s)[:max(4, len(s) // 20)]
        q = [v[pick] for v in q]
        c1, c2 = (float((q[0] * v).sum() / max(np.sqrt((q[0] ** 2).sum() * (v ** 2).sum()), 1e-9)) for v in q[1:])
        out["shared_noise"] = (c1 - c2) / (1 - c2) if c2 < 0.3 else np.nan       # above that there is no empty area to judge
    return out


def _implied_thickness(c, dz):
    """Slice thickness that explains the mean shared noise if the source was interpolated linearly along z."""
    if not dz or not 0.02 < c < 0.6:
        return None
    best = None
    for h in np.arange(0.5, 1.6, 0.02):         # in units of the voxel
        x = np.arange(4000) + 0.37
        i, f = np.divmod(x / h, 1)
        w = {0: 1 - f, 1: f}
        s = sum((i[:-1] + a == i[1:] + b) * w[a][:-1] * w[b][1:] for a in (0, 1) for b in (0, 1))
        v = (1 - f) ** 2 + f ** 2
        e = abs(float((s / np.sqrt(v[:-1] * v[1:])).mean()) - c)
        if best is None or e < best[0]:
            best = (e, h * dz)
    return round(best[1], 1)


def check(vol, workers=4, progress=lambda *a: None):
    n, rows = vol.shape[0], []
    with ThreadPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(lambda z: _one(vol, z), range(n)), 1):
            rows.append(r)
            progress("check", k, n)
    col = lambda k: np.array([r.get(k, np.nan) for r in rows], float)
    win = min(31, n // 2 * 2 - 1) if n > 4 else 1
    detail, mean = col("detail"), col("mean")
    rel = detail / np.maximum(median_filter(detail, win, mode="nearest"), 1e-6)
    copy_of = np.arange(n)                      # a repeated slice points to the first of its run
    for z in range(1, n):
        if rows[z - 1].get("same_as_next"):
            copy_of[z] = copy_of[z - 1]
    blank = col("blank") > 0.98
    spread = 1.4826 * np.median(np.abs(rel - np.median(rel)))
    soft = np.flatnonzero(rel < 1 - max(0.1, 4 * spread))
    shared = col("shared_noise")
    noise = float(np.nanmean(shared)) if np.isfinite(shared).mean() > 0.2 else np.nan
    return dict(mean=mean, detail=rel, shared_noise=col("shared_noise"), copy_of=copy_of, repeated=np.flatnonzero(copy_of != np.arange(n)),
                blank=np.flatnonzero(blank), soft=soft, flicker=float(np.std(np.diff(mean, 2)) / np.sqrt(6)) if n > 3 else 0.0,
                noise=noise, thickness_nm=_implied_thickness(noise, vol.voxel_nm[2]))
