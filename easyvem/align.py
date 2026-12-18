"""Alignment, end to end."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .measure import Measurer
from .motion import LineMotion
from .solve import SolveConfig, solve
from .trend import agreed


@dataclass
class Result:
    motion: LineMotion
    used: np.ndarray                    # slices that took part in the fit
    path: np.ndarray                    # solved motion of every slice, tissue that looks like motion included
    trend: np.ndarray                   # the part that is kept: slow, or not confirmed by both halves of the frames
    correction: np.ndarray              # what is applied
    halves: tuple = ()                  # path from the left and the right half of the frames alone
    checks: dict = field(default_factory=dict)      # remaining displacement, for validate.py


def fit(ms, cfg=SolveConfig(), log=lambda s: None, progress=lambda *a: None, steps=(8, 4, 4, 1, 1), rounds=4, tol=0.02):
    """``steps``: image reduction of each whole-frame round, coarse to fine. Then come rounds with line motion."""
    motion, P = ms.motion, ms.P
    U = ms.rough()
    if np.any(U):
        log(f"rough pass: jumps of up to {np.abs(np.diff(U, axis=0)).max():.0f} px between neighbors")
    total = len(steps) + rounds
    for i in range(total):
        rigid = i < len(steps)
        f = steps[i] if rigid else 1
        meas = ms(U, cfg.spacings, lambda d, t: progress("measure", i * t + d, total * t), f)
        new = solve(meas, U, motion, P, cfg, rigid)
        step = np.diff(new - U, axis=0)                     # only differences between slices are measured
        change = float(np.sqrt((step ** 2).mean()))
        U = new
        log(f"{'frames' if rigid else 'lines'}, round {i + 1}{f', images {f}x smaller' if f > 1 else ''}: changed by {change:.3f} px")
        if not rigid and change < tol:
            break
    return U


def halves(ms, cfg=SolveConfig(), test=(2, 5), log=lambda s: None, progress=lambda *a: None):
    """Fits the left and the right part of the frames from scratch, each without any knowledge of the other, then
    measures on each part what the other's motion leaves there."""
    sides, paths, rigid, left = (ms.side(0), ms.side(1)), [], [], []
    for i, m in enumerate(sides):
        log(f"{('left', 'right')[i]} part of the frames alone")
        paths.append(fit(m, cfg, progress=lambda s, d, t: progress("validate", (i * t + d) * 45, 100 * t)))
        rigid.append(solve(m(paths[i], cfg.spacings), paths[i], ms.motion, ms.P, cfg, rigid=True))
    for i in (0, 1):
        left.append(sides[1 - i](paths[i], test))
        progress("validate", 95 + 5 * i, 100)
    return tuple(paths), tuple(rigid), tuple(left)


def spread(U, used, copy_of, n):
    """Motion for every slice of the file: repeats take that of their original, unusable slices are interpolated."""
    out = np.stack([np.interp(np.arange(n), used, U[:, c]) for c in range(U.shape[1])], -1)
    return out[copy_of]


def align(vol, found, device="auto", cfg=SolveConfig(), trend="keep", cache=None, log=lambda s: None, progress=lambda *a: None, spacing=48):
    n = vol.shape[0]
    skip = set(found["repeated"].tolist()) | set(found["blank"].tolist())
    used = np.array([z for z in range(n) if z not in skip])
    if len(used) < 8:
        raise ValueError(f"Only {len(used)} usable slices; at least 8 are needed.")
    motion = LineMotion(vol.shape[1], spacing)
    ms = Measurer(vol, used, motion, device, cache=cache, progress=progress)
    log(f"measuring on the {'GPU' if ms.dev.type == 'cuda' else 'CPU'}, {ms.batch} pairs at a time")
    U = fit(ms, cfg, log, progress)
    two, rigid, left = halves(ms, cfg, log=log, progress=progress)
    ms.close()
    C, weights = agreed(U, *two)
    if trend == "remove":
        C = U - U.mean(0)
    n_all = lambda a: spread(a, used, found["copy_of"], n)
    return Result(motion, used, n_all(U), n_all(U - C), n_all(C), two, dict(left=left, rigid=rigid, P=ms.P, weights=weights))
