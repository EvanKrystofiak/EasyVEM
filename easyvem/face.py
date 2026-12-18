"""Finds the cut face in frames that show more than the face.

A microscope that looks at the face from the side also sees the walls of the trench and the surface of the sample above it.
To keep the face in place it moves the image after every slice, so everything that is not the face slides through the frame
at a steady rate. Only the face belongs to the volume: the rest would mislead the alignment, which it outweighs in contrast,
and it is not data of any slice.

Measured on a cryo FIB-SEM stack: walls and surface moved 1.8 px per slice, the face 0. Aligned as a whole, the stack came
out with a path of 1.45 px per slice that fits neither.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, gaussian_filter1d, label, median_filter

WIDTH = 512                         # px; frames are reduced to about this width
TILE = 64                           # px of the reduced frame; pieces that vote for a motion
STEADY = 0.5                        # px per slice; a slower slide is left to the alignment
APART = (3, 5, 8)                   # slices; distances at which a frame is compared with others
NEAR = (6.0, 10.0)                  # slices, reduced px: evidence is gathered over this neighborhood
LIMIT = 0.2                         # of -1 (holds still) to 1 (slides): above it a place is not face
SHARE = (0.2, 0.97)                 # of the frame; outside this range there is no face to tell apart
PAD = 2                             # reduced px; the sides are drawn this far inside the edge of the face
REACH = 32                          # reduced px; how far the edge of the face is looked for around where the slide ends


@dataclass
class Face:
    mask: np.ndarray                # (slices, h, w) of the reduced frames: True on the face
    factor: int                     # reduction of those frames
    rate: tuple                     # px per slice (x, y) at which the rest slides
    share: float                    # of the frame that is face, in a typical slice

    def full(self, z, shape, shift=(0.0, 0.0), margin=0):
        """Mask of slice z at full size, for a frame that was moved: out(x, y) = source(x + shift x, y + shift y).
        ``margin``: reduced px to stay inside the outline."""
        m = self.mask[z].astype(np.uint8)
        if margin:
            m = cv2.erode(m, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
        M = np.float32([[self.factor, 0, (self.factor - 1) / 2 - shift[0]], [0, self.factor, (self.factor - 1) / 2 - shift[1]]])
        return cv2.warpAffine(m, M, (shape[1], shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0


def reduced(vol, slices, factor, progress=lambda *a: None):
    """Every slice made smaller, and its detail between about 2 and 12 reduced px: two float32 arrays (slices, h, w)."""
    h, w = vol.shape[1] // factor, vol.shape[2] // factor
    plain, out = np.empty((len(slices), h, w), np.float32), np.empty((len(slices), h, w), np.float32)
    for i, z in enumerate(slices):
        a = plain[i] = cv2.resize(vol.float(z)[:h * factor, :w * factor], (w, h), interpolation=cv2.INTER_AREA)
        out[i] = cv2.GaussianBlur(a, (0, 0), 1) - cv2.GaussianBlur(a, (0, 0), 6)
        progress("face", i + 1, 2 * len(slices))
    return plain, out


def steady(S, factor):
    """The motion most of the contrast agrees on, in px of the full frame per slice (x, y), and the share that agrees."""
    n, h, w = S.shape
    win = np.outer(np.hanning(TILE), np.hanning(TILE)).astype(np.float32)
    votes = []
    for k in (2, 4):
        for z in range(0, n - k, max(1, (n - k) // 80)):
            for i in range(0, h - TILE + 1, TILE):
                for j in range(0, w - TILE + 1, TILE):
                    (dx, dy), r = cv2.phaseCorrelate(S[z, i:i + TILE, j:j + TILE] * win, S[z + k, i:i + TILE, j:j + TILE] * win)
                    votes.append((dx * factor / k, dy * factor / k, r * r))
    v = np.array(votes)
    edges = np.arange(-8.1, 8.11, 0.2)
    H = np.histogram2d(v[:, 0], v[:, 1], bins=(edges, edges), weights=v[:, 2])[0]
    H = cv2.blur(H, (3, 3))
    i, j = np.unravel_index(int(H.argmax()), H.shape)
    near = (np.abs(v[:, 0] - edges[i] - 0.1) < 0.4) & (np.abs(v[:, 1] - edges[j] - 0.1) < 0.4)
    rate = np.average(v[near, :2], axis=0, weights=v[near, 2] + 1e-12)
    return rate, float(v[near, 2].sum() / max(v[:, 2].sum(), 1e-12))


def slides(S, rate, factor, progress=lambda *a: None):
    """For every place, -1 to 1: does it hold still from slice to slice (-1), or slide at ``rate`` (1)?"""
    n, (h, w) = len(S), S.shape[1:]
    out = np.zeros_like(S)
    for z in range(n):
        A = B = 0
        for k in [s * k for k in APART for s in (-1, 1) if 0 <= z + s * k < n]:
            M = np.float32([[1, 0, -rate[0] * k / factor], [0, 1, -rate[1] * k / factor]])
            moved = cv2.warpAffine(S[z + k], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            A = A + cv2.GaussianBlur((S[z] - S[z + k]) ** 2, (0, 0), 4)
            B = B + cv2.GaussianBlur((S[z] - moved) ** 2, (0, 0), 4)
        out[z] = (A - B) / (A + B + 1e-9)
        progress("face", n + z + 1, 2 * n)
    return out


def _run(row, at):
    """First and last index of the run of True in ``row`` that holds ``at``; nan if there is none."""
    if not row[at]:
        return np.nan, np.nan
    off = np.flatnonzero(~row)
    lo, hi = off[off < at], off[off > at]
    return (lo[-1] + 1 if len(lo) else 0), (hi[0] - 1 if len(hi) else len(row) - 1)


def _line(at, v):
    """Straight line through the values ``v`` at ``at`` that one stray value cannot turn: offset and slope."""
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return (float(v[ok][0]) if ok.any() else np.nan), 0.0
    at, v = at[ok], v[ok]
    i, j = np.triu_indices(len(v), 1)
    b = float(np.median((v[j] - v[i]) / (at[j] - at[i])))
    return float(np.median(v - b * at)), b


def sides(s):
    """Left and right bound of the face in one frame, as straight lines (offset, slope, offset, slope), or None.
    ``s``: -1 to 1 for every place, from ``slides``. A bound is where most of a band of rows agrees, so that a dent in the
    outline does not move it."""
    lab, k = label(s < LIMIT)
    if not k:
        return None
    m = binary_fill_holes(lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    ys, xs = np.nonzero(m)
    cx = int(np.median(xs))
    y0, y1 = (int(q) for q in np.percentile(ys, (10, 90)))
    at, lr = [], []
    for rows in np.array_split(np.arange(y0, y1 + 1), 4):
        if len(rows):
            at.append(rows.mean())
            lr.append(_run(m[rows].mean(0) >= 0.5, cx))
    at, lr = np.array(at), np.array(lr, float)
    return [*_line(at, lr[:, 0]), *_line(at, lr[:, 1])]


def snap(profile, at, sign):
    """The sharpest step of brightness near ``at`` along a profile across the trench: where the face ends and the trench
    begins. ``sign``: 1 for dark to bright. The place found, or ``at`` if no step stands out."""
    lo, hi = int(max(1, at - REACH)), int(min(len(profile) - 1, at + REACH + 1))
    if hi - lo < 8:
        return at
    g = np.gradient(gaussian_filter1d(profile, 1.5))[lo:hi] * sign
    i = int(g.argmax())
    spread = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-9
    return lo + i if g[i] > 4 * spread else at


def ends(out, strip, edge):
    """Top and bottom bound of the face along x, in a frame already cut to its sides (``strip``). ``out``: True where the
    frame slides. Only what lies along the top or the bottom of the frame for a good part of its width counts: surface and
    trench floor do. Tissue that leans at the rate of the slide looks like sliding too, but comes in patches."""
    h, w = out.shape
    lab, _ = label(out & strip)
    rows = np.arange(h)[:, None]

    def wide(part, room):
        ids = [i for i in np.setdiff1d(np.unique(part), [0]) if (part == i).any(0).sum() >= 0.25 * max(room, 1)]
        return np.isin(lab, ids)
    top, low = wide(lab[:edge], strip[:edge].any(0).sum()), wide(lab[-edge:], strip[-edge:].any(0).sum())
    return np.where(top, rows + 1, 0).max(0), np.where(low, rows - 1, h - 1).min(0)


def uncut(path, rate):
    """How many slices at the start show the face before the ion beam took anything off it: there the face moves with the
    rest of the frame. ``path``: position of the face in every slice along the direction of the slide, ``rate``: the slide."""
    k, with_rest = 0, np.diff(path) * np.sign(rate) > 0.5 * abs(rate)
    while k < len(with_rest) and with_rest[k]:
        k += 1
    return k if k >= 2 else 0


def find(vol, slices, progress=lambda *a: None, log=lambda s: None):
    """The face in the slices ``slices``, or None if the frames show nothing else (or nothing that tells it apart)."""
    factor = max(1, int(round(vol.shape[2] / WIDTH)))
    n, h, w = len(slices), vol.shape[1] // factor, vol.shape[2] // factor
    if n < 2 * max(APART) or min(h, w) < 3 * TILE:
        return None
    plain, S = reduced(vol, slices, factor, progress)
    rate, agree = steady(S, factor)
    if np.hypot(*rate) < STEADY or agree < 0.05:
        progress("face", 1, 1)
        return None
    raw = slides(S, rate, factor, progress)
    sc = gaussian_filter(raw, (NEAR[0], NEAR[1], NEAR[1]), mode="nearest")
    # Before the ion beam reaches the face, and whenever it takes nothing off, the face slides along with everything else.
    # Such slices say nothing about where the face is.
    core = cv2.erode(((sc < LIMIT).mean(0) > 0.5).astype(np.uint8), np.ones((2 * (h // 8) + 1,) * 2, np.uint8)) > 0
    if core.sum() < 100:
        return None
    held = np.array([float((gaussian_filter(r, NEAR[1])[core] < LIMIT).mean()) for r in raw]) > 0.5
    if held.sum() < 2 * max(APART):
        return None
    if not held.all():                                      # and they must not blur the outline in the slices next to them
        near = gaussian_filter1d(held.astype(np.float32), NEAR[0], mode="nearest")
        raw[~held] = 0
        sc = gaussian_filter(raw, (NEAR[0], NEAR[1], NEAR[1]), mode="nearest") / np.maximum(near, 1e-3)[:, None, None]
    lines = np.full((n, 4), np.nan)
    for z in np.flatnonzero(held):
        got = sides(sc[z])
        if got:
            lines[z] = got
    if np.isfinite(lines).all(1).mean() < 0.5:
        return None
    idx = np.arange(n)

    def along(a, size):                                     # bounds change slowly from slice to slice
        ok = np.isfinite(a)
        a = np.interp(idx, idx[ok], a[ok])
        return gaussian_filter1d(median_filter(a, min(size, n // 2 * 2 - 1), mode="reflect"), size / 4, mode="nearest")
    # The walls of the trench keep their direction through the stack, and their place changes slowly. Where the slide ends
    # is known to a few dozen pixels only; the face itself ends at a sharp step of brightness near there.
    rows = np.flatnonzero(core.any(1))
    bands = [r for r in np.array_split(rows, 2) if len(r)]
    for o, k, sign in ((0, 1, 1), (2, 3, -1)):
        lean = float(np.nanmedian(lines[:, k]))
        start = float(np.nanmedian(lines[:, o] + lines[:, k] * h / 2)) - lean * h / 2
        edge = np.array([[snap(plain[z][r].mean(0), start + lean * r.mean(), sign) for r in bands] for z in range(n)], float)
        edge[~held] = np.nan
        edge = np.stack([along(edge[:, i], 25) for i in range(len(bands))], 1)
        lean = (edge[:, -1] - edge[:, 0]) / (bands[-1].mean() - bands[0].mean()) if len(bands) > 1 else np.zeros(n)
        lines[:, o], lines[:, k] = edge[:, 0] - lean * bands[0].mean(), lean
    yy, xx = np.mgrid[0:h, 0:w]
    strip = [(xx >= la + lb * yy + PAD) & (xx <= ra + rb * yy - PAD) for la, lb, ra, rb in lines]
    curves = np.array([ends(sc[z] >= LIMIT, strip[z], max(2, h // 16)) for z in range(n)], float)       # (slices, 2, w)
    ok = np.flatnonzero(held)
    curves = curves[ok[np.abs(idx[:, None] - ok[None]).argmin(1)]]         # where the face slid along: as in the nearest slice where it held
    curves = gaussian_filter1d(median_filter(curves, (min(9, n // 2 * 2 - 1), 1, max(3, w // 32 * 2 + 1)), mode="reflect"), 2, axis=0, mode="nearest")
    mask = np.stack([strip[z] & (yy >= curves[z, 0][None]) & (yy <= curves[z, 1][None]) for z in range(n)])
    share = float(np.median(mask.mean((1, 2))))
    if not SHARE[0] < share < SHARE[1]:
        return None
    log(f"the face takes {100 * share:.0f}% of the frame; the rest slides by {rate[0]:.2f}, {rate[1]:.2f} px per slice and is left out")
    return Face(mask, factor, (float(rate[0]), float(rate[1])), share)
