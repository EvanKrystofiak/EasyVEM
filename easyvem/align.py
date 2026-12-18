"""Alignment, end to end."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch

import cv2

from . import face as faces
from .measure import Measurer
from .motion import LineMotion
from .solve import SolveConfig, solve
from .trend import agreed, slow


@dataclass
class Result:
    motion: LineMotion
    used: np.ndarray                    # slices that took part in the fit
    path: np.ndarray                    # solved motion of every slice, tissue that looks like motion included
    trend: np.ndarray                   # the part that is kept: slow, or not confirmed by both halves of the frames
    correction: np.ndarray              # what is applied
    halves: tuple = ()                  # path from the left and the right half of the frames alone
    checks: dict = field(default_factory=dict)      # remaining displacement, for validate.py
    face: object = None                 # where the cut face is, if the frames show more than that (face.py)
    reference: dict = None              # what the parts fixed to the sample said about the slow path
    uncut: int = 0                      # slices at the start that show the face before anything was taken off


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


def fixed(ms, face, used, cfg, log, progress):
    """Slow path of the frames from what is fixed to the sample around the face: trench walls and surface.

    The face cannot say how it moves slowly, because tissue that leans looks the same; curtains make it worse, since they
    creep sideways through the stack. Walls and surface are sharp, do not change, and hold still on the sample. They slide
    through the frame at the steady rate at which the microscope follows the face; that straight line is not motion.
    On a cryo stack the two walls agreed to 0.16 px per slice, and their path took 0.11 px of jitter off the face, which had
    no part in finding it. They showed the image drifting 45 px sideways over 248 slices, the face alone the opposite."""
    outer = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)) == 0 for m in face.mask])
    if outer.mean() < 0.03:
        return None, None
    log("following what is fixed to the sample around the face")
    mw = copy.copy(ms)
    mw.mask = torch.from_numpy(outer)
    R = fit(mw, cfg, progress=lambda s, d, t: progress("reference", d, 2 * t), rounds=0)
    a, b = (fit(mw.side(i), cfg, progress=lambda s, d, t: progress("reference", (2 + i) * t + d, 4 * t), steps=(8, 4, 1), rounds=0) for i in (0, 1))
    along = int(abs(face.rate[1]) >= abs(face.rate[0]))         # the frame follows the face along x (0) or y (1)
    xy = lambda p: np.stack([p[:, 0], p[:, 1:].mean(1)], 1)
    line = np.polyfit(used, xy(R)[:, along], 1)
    R = R - R.mean(0)
    R[:, slice(1, None) if along else slice(0, 1)] -= (np.polyval(line, used) - np.polyval(line, used).mean())[:, None]
    d = np.diff(xy(a) - xy(b), axis=0)
    info = dict(slide_px_per_slice=round(float(line[0]), 4), drift_px=[round(float(np.ptp(v)), 2) for v in xy(R).T],
                sides_differ_px=[round(float(v), 3) for v in d.std(0) / 2])       # error of a step of their mean
    log(f"walls and surface slide {line[0]:.3f} px per slice; apart from that the frames drift {info['drift_px'][0]:.1f} px in X and {info['drift_px'][1]:.1f} px in Y; "
        f"the two sides agree to {info['sides_differ_px'][0]:.2f} and {info['sides_differ_px'][1]:.2f} px per slice")
    return slow(R), info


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
    face = faces.find(vol, used, progress, log)
    inner = None
    if face is not None:                                    # a little inside its outline, which is not exact
        inner = np.stack([cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for m in face.mask])
        inner_face = copy.copy(face)                            # as found, one mask for every slice used
        face.mask = face.mask[np.clip(np.searchsorted(used, found["copy_of"]), 0, len(used) - 1)]         # for every slice of the file
    ms = Measurer(vol, used, motion, device, cache=cache, progress=progress, mask=inner)
    log(f"measuring on the {'GPU' if ms.dev.type == 'cuda' else 'CPU'}, {ms.batch} pairs at a time")
    U, P = fit(ms, cfg, log, progress), ms.P
    two, rigid, left = halves(ms, cfg, log=log, progress=progress)
    ref, early, cut = None, 0, lambda a: a
    if face is not None:
        along = int(abs(face.rate[1]) >= abs(face.rate[0]))
        first = faces.uncut(U[:, 1:].mean(1) if along else U[:, 0], face.rate[along])
        if first:
            early = int(used[first])                            # as a slice of the file
            log(f"slices 0 to {early - 1} show the face before the ion beam reached it; they are left empty")
            cut = lambda a: np.concatenate([np.repeat(a[first:first + 1], first, 0), a[first:]])      # their slide is no drift of the face
    C, weights = agreed(cut(U), *(cut(h) for h in two))
    if trend == "remove":
        C = U - U.mean(0)
    elif face is not None:
        path, ref = fixed(ms, inner_face, used, cfg, log, progress)
        if path is not None:
            C = C + path
    ms.close()
    n_all = lambda a: spread(a, used, found["copy_of"], n)
    return Result(motion, used, n_all(U), n_all(U - C), n_all(C), two, dict(left=left, rigid=rigid, P=P, weights=weights), face, ref, early)
