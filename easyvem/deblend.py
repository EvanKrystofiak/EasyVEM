"""Takes apart slices that are two displaced images in one.

Atlas 3D exports slices at even distances, each a mix of the two frames nearest to it:  E = (1 - w) A + w B.  Where the
image jumped between A and B, the mix is a double image, blurred along Y, and no shift can put that right. The mix
itself can be undone. With T the tissue at that place, and a and b the displacements of the two frames,

    E(y) = (1 - w) T(y + a(y)) + w T(y + b(y))

w, a and b are found by comparing E with what the neighboring slices show; T then follows from E by solving the equation
above. Where the two images cancel (detail of twice the displacement, if w is near one half), E holds nothing about T and
the neighbors fill in. Nothing else is taken from them.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import linalg, sparse

from .render import TAPS, _lanczos, resample

FINE, WIDE = 1.5, 25.0              # px; detail between these sizes is compared
REACH = 14                          # px; largest displacement between the two images that is looked for


@dataclass
class Mix:
    w: float                        # share of the second image
    a: np.ndarray                   # displacement of either image for every source line: it shows tissue line y + a(y)
    b: np.ndarray
    x: float                        # X shift, as in the correction
    single: float                   # what one displaced image leaves unexplained, and what two leave (gray value squared)
    double: float

    @property
    def spread(self):
        """Squared blur along Y (px^2) that the mix causes, for every source line."""
        return self.w * (1 - self.w) * (self.a - self.b) ** 2


def band(a):
    return cv2.GaussianBlur(a, (0, 0), FINE, borderType=cv2.BORDER_REFLECT) - cv2.GaussianBlur(a, (0, 0), WIDE, borderType=cv2.BORDER_REFLECT)


def sampler(at, h):
    """Sparse matrix that reads an image of ``h`` lines at the line positions ``at``."""
    i = np.floor(at).astype(int)
    cols = np.clip(i[:, None] + np.arange(1 - TAPS // 2, TAPS // 2 + 1), 0, h - 1)
    return sparse.csr_matrix((_lanczos(at - i).ravel().astype(np.float32), cols.ravel(), np.arange(len(at) + 1) * TAPS), (len(at), h))


def seen(shift_y):
    """Correction ``out(y) = source(y + shift)`` turned around: source line y shows tissue line y + seen(y)."""
    y = np.arange(len(shift_y), dtype=float)
    return -np.interp(y, y + shift_y, shift_y)


def second_moment(E, P):
    """Excess blur of E over P (both in the same place) along Y and X, px^2. Doubling shows in Y only."""
    v, p = band(E), band(P)
    m = 24
    gy, gx = np.gradient(p)
    yy, xx = cv2.filter2D(p, -1, np.array([[1.0], [-2], [1]])), cv2.filter2D(p, -1, np.array([[1.0, -2, 1]]))
    M = np.stack([q[m:-m, m:-m].ravel() for q in (gy, gx, yy / 2, xx / 2, p)], 1).astype(np.float64)
    r = np.linalg.solve(M.T @ M, M.T @ (v - p)[m:-m, m:-m].ravel())
    return float(r[2]), float(r[3])


def _hats(h, spacing):
    from .motion import LineMotion
    return LineMotion(h, spacing).hats(np.arange(h))


def fit(E, P, start, x=0.0, spacing=96, rounds=12):
    """Find the mix. ``start``: displacement of every source line as solved for a single image; ``P``: tissue expected here."""
    h, w = E.shape
    lines = np.arange(h, dtype=float)
    e, p = band(E), band(P)
    side = int(REACH + abs(x)) + 8
    core = slice(side, w - side)
    gx = np.gradient(p, axis=1)[:, core].astype(np.float32)
    gy, p = np.gradient(p, axis=0)[:, core].astype(np.float32), p[:, core]
    e = resample(e, np.stack([np.full(h, x), np.zeros(h)], 1), fill=None)[:, core]
    good = ((lines + start > side) & (lines + start < h - side)).astype(np.float32)

    # which two whole displacements, and how much of each: all pairs, compared through their products
    s = np.arange(-REACH, REACH + 1)
    im = np.stack([(sampler(lines + start + d, h) @ p) * good[:, None] for d in s]).reshape(len(s), -1)
    t = (e * good[:, None]).ravel()
    G, c, ee = (im @ im.T).astype(float), (im @ t).astype(float), float(t @ t)
    dd = np.diag(G)[:, None] + np.diag(G)[None] - 2 * G
    with np.errstate(all="ignore"):
        share = np.clip(np.nan_to_num((c[None] - c[:, None] - G + np.diag(G)[:, None]) / dd), 0, 1)
    cost = ee - 2 * ((1 - share) * c[:, None] + share * c[None]) + (1 - share) ** 2 * np.diag(G)[:, None] + share ** 2 * np.diag(G)[None] + 2 * share * (1 - share) * G
    one = _refine(e, p, gy, gx, good, start + s[np.argmin(ee - 2 * c + np.diag(G))], None, 0.0, _hats(h, spacing), rounds)
    best = None
    for k in np.argsort(cost, axis=None)[:12:4]:             # a few starts: neighboring pairs are nearly alike
        i, j = np.unravel_index(k, cost.shape)
        if i == j:
            continue
        r = _refine(e, p, gy, gx, good, start + s[i], start + s[j], share[i, j], _hats(h, spacing), rounds)
        if best is None or r[-1] < best[-1]:
            best = r
    if best is None:
        best = one
    a, b, q, dx, left = best
    return Mix(float(q), a, b, float(x + dx), one[-1], left)


def _refine(e, p, gy, gx, good, a, b, q, hats, rounds):
    """Least squares for both curves, the share and the X shift. Without ``b`` for one image."""
    h, K = len(a), hats.shape[1]
    a0, b0 = a.copy(), None if b is None else b.copy()
    ka, kb, dx = np.zeros(K), np.zeros(K), 0.0
    bend = np.diff(np.eye(K), 2, axis=0)
    lines, n = np.arange(h, dtype=float), max(float(good.sum()) * e.shape[1], 1.0)
    left = np.inf
    for it in range(rounds + 1):
        A = sampler(lines + a0 + hats @ ka, h)
        pa, ga = A @ p, A @ gy
        if b is None:
            m, parts, gm = pa, [ga], A @ gx
        else:
            B = sampler(lines + b0 + hats @ kb, h)
            pb, gb = B @ p, B @ gy
            m, parts, gm = (1 - q) * pa + q * pb, [(1 - q) * ga, q * gb, pb - pa], (1 - q) * (A @ gx) + q * (B @ gx)
        r = (e - m) + dx * gm
        now = float(((e - m + dx * gm) ** 2 * good[:, None]).sum()) / n
        if it == rounds or (it > 3 and now > left * (1 - 1e-5)):
            left = min(now, left)
            break
        left = now
        dot = lambda u, v: np.einsum("ij,ij->i", u, v).astype(float) * good
        size = K if b is None else 2 * K + 2
        H, f = np.zeros((size + (b is None),) * 2), np.zeros(size + (b is None))
        strength = float(dot(ga, ga).sum()) / h
        knots = [slice(0, K)] if b is None else [slice(0, K), slice(K, 2 * K)]
        for i, si in enumerate(knots):
            for j, sj in enumerate(knots):
                H[si, sj] = hats.T @ (dot(parts[i], parts[j])[:, None] * hats)
            f[si] = hats.T @ dot(parts[i], r)
            H[si, si] += 0.02 * strength * h / K * bend.T @ bend + 1e-3 * strength * h / K * np.eye(K)
            f[si] -= 0.02 * strength * h / K * bend.T @ (bend @ (ka if i == 0 else kb))
        last = [] if b is None else [(2 * K, parts[2], 1.0)]
        last.append((len(f) - 1, gm, -1.0))                  # the source is read at x + dx: it moves against the expected image
        for u, (i, v, sg) in enumerate(last):
            for j, sj in enumerate(knots):
                H[i, sj] = H[sj, i] = sg * hats.T @ dot(v, parts[j])
            for k, v2, sg2 in last:
                H[i, k] = sg * sg2 * dot(v, v2).sum()
            f[i] = sg * dot(v, r).sum()
        H[np.diag_indices_from(H)] += 1e-6 * np.trace(H) / len(H)
        step = np.linalg.solve(H, f)
        lim = lambda d: np.clip(d, -1.5, 1.5)
        ka = ka + lim(step[knots[0]])
        if b is not None:
            kb = kb + lim(step[knots[1]])
            q = float(np.clip(q + np.clip(step[2 * K], -0.2, 0.2), 0.02, 0.98))
        dx = step[-1]
    return a0 + hats @ ka, None if b is None else b0 + hats @ kb, q, dx, left


def solve(E, P, mix, trust=0.1):
    """The tissue shown by E, and for every line how much of its detail had to come from the neighbors (0 to 1).

    ``trust``: weight of the neighbors. Small values leave more noise where the two images nearly cancel."""
    h = len(E)
    lines = np.arange(h, dtype=float)
    K = ((1 - mix.w) * sampler(lines + mix.a, h) + mix.w * sampler(lines + mix.b, h)).toarray().astype(np.float64)
    inside = [(lines + c > -0.5) & (lines + c < h - 0.5) for c in (mix.a, mix.b)]
    K *= (inside[0] & inside[1])[:, None]                    # a line that shows something outside the frame tells nothing here
    e = resample(E.astype(np.float32), np.stack([np.full(h, mix.x), np.zeros(h)], 1), fill=None).astype(np.float64)
    N = K.T @ K
    L = linalg.cho_factor(N + trust * np.eye(h))
    T = P + linalg.cho_solve(L, K.T @ (e * (inside[0] & inside[1])[:, None] - K @ P))
    filled = trust * np.diag(linalg.cho_solve(L, np.eye(h)))
    reach = np.zeros(h)
    for c, k in zip((mix.a, mix.b), inside):
        at = np.rint(lines + c)[k].astype(int)
        reach[np.clip(at, 0, h - 1)] = 1
    first, last = np.flatnonzero(reach)[[0, -1]]
    T[:first], T[last + 1:] = np.nan, np.nan                 # never imaged
    return T, filled
