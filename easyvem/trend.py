"""Decides how much of the solved path is motion of the microscope.

Slices can only be compared with each other, so tissue that leans or changes shape looks like motion too. The left
and the right part of a frame are scanned together but hold different tissue: what both show is motion, what only one
shows is tissue or noise. In two FIB-SEM volumes both agreed on motion that takes up to about 30 slices and disagreed
beyond that, so a fixed limit would either leave motion in or bend tissue.

On real volumes with known added motion, 0.20 px of distortion (Y, RMS) was left, against 1.11 px in the source and 0.88 px
when everything faster than about 25 slices was corrected.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

SLOW = 6.0                          # slices; a path smoother than this is taken for tissue, short bursts excepted
WIDTHS = (1, 2, 4, 8)               # slices; speeds that are judged separately


def _modes(K):
    """Orthonormal shapes of the line curve: mean, stretch, then finer and finer."""
    y = np.linspace(-1, 1, K)
    q, r = np.linalg.qr(np.stack([y ** 0, y], 1))
    q = q * np.sign(np.diag(r))
    c = np.cos(np.pi * np.arange(2, K)[None] * (np.arange(K)[:, None] + 0.5) / K)
    c -= q @ (q.T @ c)
    return np.concatenate([q, np.linalg.qr(c)[0]], 1)


def _groups(K):
    """Numbers that are judged together: X shift, Y shift, Y stretch, finer curves in two steps."""
    cut = min(K, 8)
    g = [slice(0, 1), slice(1, 2), slice(2, 3), slice(3, 1 + cut)]
    return g + ([slice(1 + cut, 1 + K)] if K > cut else [])


def _ends(a, s):
    """Gaussian smoothing that continues slopes past both ends of the stack instead of flattening them."""
    n = len(a)
    p = min(n - 1, int(4 * s) + 1)
    b = np.concatenate([2 * a[:1] - a[p:0:-1], a, 2 * a[-1:] - a[-2:-p - 2:-1]])
    return gaussian_filter1d(b, s, axis=0)[p:p + n]


def _split(a):
    """Parts of a path by speed, fastest first; they add up to the path."""
    out = []
    for s in WIDTHS:
        low = _ends(a, s)
        out.append(a - low)
        a = low
    return out + [a]


def slow(U, width=SLOW, loss=1.0, rounds=6):
    """Robust local straight-line fit along z, for every number of the motion separately. Bursts of motion lose
    weight, so they do not pull the slow path along."""
    n = len(U)
    z = np.arange(n)
    r = min(n - 1, int(3.5 * width))
    off = np.arange(-r, r + 1)
    idx = np.clip(z[:, None] + off, 0, n - 1)
    g = np.exp(-0.5 * (off / width) ** 2) * ((z[:, None] + off >= 0) & (z[:, None] + off < n))
    out = np.empty_like(U)
    for c in range(U.shape[1]):
        w = np.ones(n)
        for _ in range(rounds):
            k, y = g * w[idx] + 1e-9 * g, U[idx, c]
            s0, s1, s2 = k.sum(1), (k * off).sum(1), (k * off * off).sum(1)
            t0, t1 = (k * y).sum(1), (k * off * y).sum(1)
            out[:, c] = (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1)
            w = 1 / (1 + ((U[:, c] - out[:, c]) / loss) ** 2) ** 2
    return out


def agreed(U, left, right):
    """The part of path ``U`` that the two halves of the frames confirm, and the weights used.

    For each kind of motion, speed and place in the stack the weight is S / (S + N), with S the power common to both
    halves nearby and N the noise of their average over the whole stack."""
    K = U.shape[1] - 1
    M = np.eye(1 + K)
    M[1:, 1:] = _modes(K)
    parts = [_split((p - slow(p)) @ M) for p in (U, left, right)]
    out, weights = np.zeros_like(U), []
    for s, u, a, b in zip(WIDTHS + WIDTHS[-1:], *parts):
        row = []
        for g in _groups(K):
            both, diff = (a[:, g] * b[:, g]).mean(1), ((a[:, g] - b[:, g]) ** 2).mean(1) / 4
            near = 2.0 * s
            S = np.maximum(gaussian_filter1d(both, near, mode="nearest"), 0)
            N = np.maximum(gaussian_filter1d(diff, near, mode="nearest"), np.median(diff)) + 1e-9
            w = S / (S + N)
            out[:, g] += u[:, g] * w[:, None]
            row.append(w)
        weights.append(row)
    return out @ M.T, np.array(weights)             # (speeds, kinds, slices)
