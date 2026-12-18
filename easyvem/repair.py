"""Repairs double-image slices of a finished alignment: python -m easyvem.repair <result folder>

Writes <name>_repaired.* beside the aligned volume, which stays as it is, and repair.json, which says what was done to
which slice. All other slices are copies of the aligned ones."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import REPAIRING as STAGING
from . import __version__, deblend, render
from .motion import LineMotion
from .readers import read

KINDS = {".mrc": render.write_mrc, ".ome.tif": render.write_tiff, ".ome.zarr": render.write_zarr}
PARTS = 4                           # a slice may be doubled in a part of its lines only
WORTH = 1.0                         # px^2 of blur along Y; below that a repair gains nothing (tests/test_repair.py)
TRUST = 0.2                         # weight of the neighbors, see deblend.solve


def screen(get, n, skip, workers=4, progress=lambda *a: None):
    """Excess blur along Y and X of every slice over the mean of its neighbors, (slices, parts, 2), nan where unknown."""
    out = np.full((n, PARTS, 2), np.nan)

    def one(z):
        e, p = deblend.band(get(z)), (deblend.band(get(z - 1)) + deblend.band(get(z + 1))) / 2
        gy, gx = np.gradient(p)
        yy = cv2.filter2D(p, -1, np.array([[1.0], [-2], [1]]))
        xx = cv2.filter2D(p, -1, np.array([[1.0, -2, 1]]))
        m, cuts = 24, np.linspace(24, p.shape[0] - 24, PARTS + 1).astype(int)
        for k in range(PARTS):
            s = (slice(cuts[k], cuts[k + 1]), slice(m, -m))
            M = np.stack([q[s].ravel() for q in (gy, gx, yy / 2, xx / 2, p)], 1).astype(np.float64)
            N = M.T @ M
            out[z, k] = np.linalg.solve(N + 1e-9 * np.trace(N) * np.eye(5), M.T @ (e - p)[s].ravel())[2:4]

    todo = [z for z in range(1, n - 1) if not skip & {z - 1, z, z + 1}]
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(one, todo)):
            progress("screen", k + 1, len(todo))
    return out


def suspects(blur):
    """Slices that are blurred along Y more than along X and more than usual. The check after the repair is the judge."""
    y = blur[..., 0] - np.nanmedian(blur[..., 0], 0)
    x = blur[..., 1] - np.nanmedian(blur[..., 1], 0)
    usual = 1.48 * np.nanmedian(np.abs(y), 0)
    over = (y - np.maximum(x, 0)) > np.maximum(0.8 * WORTH, 3 * usual)
    whole = (y - np.maximum(x, 0)).mean(1)
    with np.errstate(invalid="ignore"):
        return np.flatnonzero(over.any(1) | (whole > max(0.7 * WORTH, 3 * 1.48 * np.nanmedian(np.abs(whole)))))


class Repairer:
    def __init__(self, src, aligned, motion, correction, skip=()):
        self.src, self.al, self.m, self.C, self.skip = src, aligned, motion, correction, set(skip)
        self.n, self.h, self.w = src.shape
        self.done = {}

    def now(self, z):
        return self.done[z] if z in self.done else self.al.float(z)

    def expected(self, z, avoid, sides=(-1, 1)):
        """What the nearest usable neighbors show at slice z, and which they are."""
        near = {}
        for s in sides:
            q = z + s
            while 0 <= q < self.n and (q in avoid or q in self.skip):
                q += s
            if 0 <= q < self.n and abs(q - z) <= 5:
                near[s] = q
        if not near:
            return None, []
        q = list(near.values())
        if len(q) == 1:
            return self.now(q[0]), q
        wide = q[1] - q[0]
        a, b = (self.now(k) for k in q)
        f = (z - q[0]) / wide
        a, b = np.where(a == 0, b, a), np.where(b == 0, a, b)    # 0: not imaged there
        return (1 - f) * a + f * b, q

    def slice(self, z, avoid, sides=(-1, 1), mix=None):
        P, q = self.expected(z, avoid, sides)
        if P is None:
            return None
        E = self.src.float(z)
        start = deblend.seen(self.m.shifts(self.C[z], np.arange(self.h))[:, 1])
        mix = mix or deblend.fit(E, P, start, x=float(self.C[z, 0]))
        if mix.b is None:
            return None
        T, filled = deblend.solve(E, P, mix, TRUST)
        return mix, T, filled, q

    def check(self, z, avoid, mix):
        """Excess blur along Y before and after, judged by a neighbor that gave no detail (px^2, mean of both sides).

        The mix itself comes from both sides: some twenty numbers, found from a million pixels.

        Likeness to that neighbor is no measure: blur hides noise, so a doubled slice is more alike than a repaired one,
        also where the repair is known to be right."""
        out = []
        for s in (-1, 1):
            P, other = self.expected(z, avoid, (-s,))
            r = self.slice(z, avoid, (s,), mix) if other else None
            if r:
                out.append([deblend.second_moment(np.nan_to_num(q).astype(np.float32), P)[0] for q in (self.al.float(z), r[1])])
        return np.mean(out, 0).tolist() if out else None

    def run(self, found, workers=4, log=lambda s: None, progress=lambda *a: None):
        """Repairs the slices ``found``. Returns the record, one entry per slice that was worth it."""
        found, total, count = [int(z) for z in found], 3 * len(found), 0
        record, avoid, mixes = {}, set(found), {}
        for turn in (0, 1):                                  # the second time neighbors that were repaired may be used too
            todo = found if turn == 0 else list(record)
            hide = avoid if turn == 0 else set()

            def one(z):
                return z, self.slice(z, hide | {z})
            new = {}
            with ThreadPoolExecutor(workers) as ex:
                for z, r in ex.map(one, todo):
                    count += 1
                    progress("repair", count, total)
                    if r is None:
                        continue
                    mix, T, filled, q = r
                    if turn == 0 and (mix.spread.reshape(-1)[: self.h // PARTS * PARTS].reshape(PARTS, -1).mean(1).max() < WORTH or mix.double > 0.995 * mix.single):
                        continue                             # not doubled after all, or too little to matter
                    new[z], mixes[z] = T.astype(np.float32), mix
                    record[z] = dict(slice=z, share=round(mix.w, 3), step_px=round(float((mix.b - mix.a).mean()), 2),
                                     largest_step_px=round(float(np.abs(mix.b - mix.a).max()), 2), blur_px2=round(float(mix.spread.mean()), 2),
                                     from_neighbors=round(float(filled.mean()), 3), neighbors=q)
            self.done.update({z: np.nan_to_num(T) for z, T in new.items()})
        dropped = self.dropped = []
        for z in record:
            c = self.check(z, set(record), mixes[z])
            count += 1
            progress("repair", count, total)
            if c is None or c[1] > c[0] - 0.25 * record[z]["blur_px2"]:
                log(f"slice {z} stays as it is: the neighbors do not confirm the repair")
                dropped.append(z)
            else:
                record[z]["blur_left"] = dict(before=round(c[0], 2), after=round(c[1], 2))
        for z in dropped:
            del record[z], self.done[z]
        progress("repair", 1, 1)
        return [record[z] for z in sorted(record)]


class Patched:
    """The aligned volume with the repaired slices in it, as the writers want it."""

    def __init__(self, aligned, done, copies):
        self.vol, self.done, self.copies = aligned, done, copies
        self.shape, self.dtype = aligned.shape, aligned.dtype.newbyteorder("=")

    def slice(self, z):
        z = self.copies.get(z, z)
        if z not in self.done:
            return np.asarray(self.vol.read(z)).astype(self.dtype)
        a, gone = self.done[z], self.done[z] == 0
        if self.dtype.kind in "ui":
            i = np.iinfo(self.dtype)
            a = np.clip(np.rint(a), 1 if self.dtype.kind == "u" else i.min, i.max)
        return np.where(gone, 0, a).astype(self.dtype)


def load(folder):
    """(result, source, aligned volume, its file name) of a finished alignment."""
    try:
        with open(os.path.join(folder, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
        name = next(f for f in r["volumes"] for k in KINDS if f.endswith("_aligned" + k) and os.path.exists(os.path.join(folder, f)))
        src, al = read(r["source"]), read(os.path.join(folder, name))
    except (OSError, ValueError, KeyError, StopIteration) as e:
        raise ValueError(f"This folder holds no finished alignment whose files can be opened: {folder} ({type(e).__name__}: {e})")
    if src.shape != al.shape or list(src.shape) != r["shape"]:
        raise ValueError("The source is no longer the volume that was aligned. Align it again first.")
    return r, src, al, name


def main(argv=None):
    ap = argparse.ArgumentParser(prog="easyvem.repair", description="Repairs slices of an aligned volume that are two displaced images in one.")
    ap.add_argument("folder", help="result folder of an alignment")
    ap.add_argument("--workers", type=int, default=4, help="parallel threads (default 4)")
    ap.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.workers < 1:
        ap.error("--workers must be positive")
    cv2.setNumThreads(1)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0, last = time.time(), {}

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    def progress(stage, done, total):
        pct = 100 * done // max(total, 1)
        if a.progress and last.get(stage) != pct:
            last[stage] = pct
            print("@" + json.dumps(dict(stage=stage, percent=pct)), flush=True)

    try:
        r, src, al, name = load(a.folder)
    except ValueError as e:
        sys.exit(str(e))
    motion = LineMotion(src.shape[1])
    C = np.array(r["path"]) - np.array(r["trend_path"])
    if motion.size != C.shape[1]:
        sys.exit("This alignment was made by another version. Align the volume again first.")
    copies, skip = {}, set(r["checks"]["blank"])
    for z in r["checks"]["repeated"]:                        # a repeated slice follows its original
        copies[z] = copies.get(z - 1, z - 1)
    log(f"{src.name}: {src.shape[0]} slices")
    cache = {}

    def get(z):
        b = cache.get(z)
        if b is None:
            b = cache[z] = al.float(z)
            for k in [k for k in list(cache) if k < z - 8 * a.workers]:
                cache.pop(k, None)
        return b

    blur = screen(get, len(C), skip | set(copies), a.workers, progress)
    cache.clear()
    found = suspects(blur)
    log(f"{len(found)} slices may be double images")
    rep = Repairer(src, al, motion, C, skip | set(copies))
    record = rep.run(found, a.workers, log, progress)
    for s in record:
        u = s["blur_left"]
        log(f"slice {s['slice']}: two images {abs(s['step_px']):.1f} px apart, {100 * min(s['share'], 1 - s['share']):.0f}% of the weaker one; {100 * s['from_neighbors']:.0f}% of the detail from neighbors"
            f"; blur against an unseen neighbor {u['before']:.1f} -> {u['after']:.1f} px^2")
    stem, files = os.path.join(a.folder, STAGING), []
    shutil.rmtree(stem, ignore_errors=True)
    os.makedirs(stem)
    patched = Patched(al, rep.done, copies)
    for f in r["volumes"]:
        kind = next(k for k in KINDS if f.endswith("_aligned" + k))
        files.append(f.replace("_aligned" + kind, "_repaired" + kind))
        log("writing " + files[-1])
        KINDS[kind](patched, os.path.join(stem, files[-1]), al.voxel_nm, a.workers, progress)
    changed = sorted(set(rep.done) | {z for z, q in copies.items() if q in rep.done})
    info = dict(easyvem=__version__, aligned=name, volumes=files, trust=TRUST, changed=changed, not_confirmed=rep.dropped, slices=record)
    with open(os.path.join(stem, "repair.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    from .__main__ import publish
    publish(stem, a.folder, files + ["repair.json"])
    log(f"done: {len(record)} slices repaired")


if __name__ == "__main__":
    main()
