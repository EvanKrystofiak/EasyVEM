"""Finds the motion of all slices at once from the pairwise measurements."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solveh_banded


@dataclass
class SolveConfig:
    spacings: tuple = (1, 2, 3)
    weights: tuple = (1.0, 0.5, 1 / 3)      # trust in each spacing: tissue changes with distance
    sample: float = 25.0            # px that count as one independent observation (the images are blurred)
    floor: float = 0.15             # px; no band of lines is trusted more than this, whatever its contrast
    outlier: float = 3.0            # standard deviations at which a measurement starts losing weight
    bend: float = 0.15              # px; expected change of slope of the line curve from knot to knot
    kink: float = 2.0               # bends beyond this many times that are taken as real jumps and held less
    curve: float = 1.0              # px; expected size of the line curve
    rounds: int = 4                 # rounds of reweighting


def _info(m, cfg):
    """Information matrices and vectors with the trust limit applied."""
    m = m / cfg.sample
    G = np.stack([np.stack([m[:, 0], m[:, 1]], -1), np.stack([m[:, 1], m[:, 2]], -1)], -2)      # pairs, bands, 2, 2
    b = np.stack([m[:, 3], m[:, 4]], -1)
    c = 1 / (1 + (G[..., 0, 0] + G[..., 1, 1]) * cfg.floor ** 2)
    return G * c[..., None, None], b * c[..., None]


def displacement(G, b):
    """Remaining displacement and how well it is known, per band."""
    eye = np.eye(2) * 1e-3
    return np.linalg.solve(G + eye, b[..., None])[..., 0]


def solve(meas, U0, motion, P, cfg=SolveConfig(), rigid=False):
    """``meas``: {k: (pairs, 5, bands)} taken with the estimate ``U0``. Returns the new estimate."""
    n, size = U0.shape
    S = np.eye(size)
    if rigid:
        S = np.zeros((size, 2))
        S[0, 0], S[1:, 1] = 1, 1
    Q, m = P @ S, S.shape[1]
    start = np.linalg.lstsq(S, U0.T, rcond=None)[0].T
    obs = []
    for k, w in zip(cfg.spacings, cfg.weights):
        if k in meas:
            G, b = _info(meas[k], cfg)
            G, b = G * w, b * w
            was = np.einsum("bci,zi->zbc", P, U0[k:] - U0[:-k])
            obs.append((k, G, b + np.einsum("zbcd,zbd->zbc", G, was)))
    kmax = max(k for k, *_ in obs)
    D2 = np.zeros((0, m))
    if not rigid:
        D2 = np.zeros((motion.knots - 2, m))
        D2[:, 1:] = np.diff(np.eye(motion.knots), 2, axis=0)
        C = np.zeros((m, m))
        C[1:, 1:] = (np.eye(motion.knots) - 1 / motion.knots) / cfg.curve ** 2 / motion.knots
    W = [np.ones(G.shape[:2]) for _, G, _ in obs]
    B = np.ones((n, len(D2)))
    x = start
    for it in range(cfg.rounds):
        D = np.zeros((kmax + 1, n, m, m))
        rhs = np.zeros((n, m))
        D[0] += np.eye(m) * 1e-6                     # the overall position is arbitrary
        rhs += start * 1e-6
        for (k, G, b), w in zip(obs, W):
            H = np.einsum("bci,zbcd,bdj->zij", Q, G * w[..., None, None], Q, optimize=True)
            v = np.einsum("bci,zbc->zi", Q, b * w[..., None])
            D[0, :-k] += H
            D[0, k:] += H
            D[k, :n - k] -= H                        # block (z + k, z)
            rhs[:-k] -= v
            rhs[k:] += v
        if not rigid:
            D[0] += C + np.einsum("zr,ri,rj->zij", B / cfg.bend ** 2, D2, D2)
        x = _banded(D, rhs)
        W = []
        for k, G, b in obs:
            e = displacement(G, b) - np.einsum("bci,zi->zbc", Q, x[k:] - x[:-k])
            W.append(1 / (1 + np.einsum("zbc,zbcd,zbd->zb", e, G, e) / cfg.outlier ** 2))
        if not rigid:
            B = 1 / (1 + (x @ D2.T / cfg.bend / cfg.kink) ** 2)
    return x @ S.T


def _banded(D, rhs):
    """Solve the symmetric block-banded system with blocks D[k][z] at (z + k, z)."""
    kk, n, m, _ = D.shape
    ab = np.zeros((kk * m, n * m))
    i, j = np.mgrid[0:m, 0:m]
    for k in range(kk):
        off = k * m + i - j
        ok = off >= 0
        for a, b, o in zip(i[ok], j[ok], off[ok]):
            ab[o, np.arange(n - k) * m + b] = D[k, :n - k, a, b]
    return solveh_banded(ab, rhs.ravel(), lower=True, check_finite=False).reshape(n, m)
