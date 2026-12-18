"""Takes curtains and uneven brightness out of a volume: python -m easyvem.even <result folder>

Curtains are stripes that the ion beam leaves down the cut face, below anything that mills more slowly or faster than its
surroundings. Uneven brightness comes from charge that builds up on a face that does not conduct, as on frozen samples: broad
clouds, bright or dark, that follow no tissue.

Curtains are told from tissue by how straight they are, and removed if they are found. Clouds cannot be told from tissue that
is brighter here and darker there: in two resin volumes without charging, brightness changed over more than 500 nm by 1.6 and
2.2 times the detail, in a frozen one with charging by 2.5 times, and neither how large the changes are, nor where they lie,
nor the noise set the two apart. So brightness is evened out only on request.

Starts from the denoised volume if there is one, else from the repaired or the aligned one. Writes <name>_evened.* and
even.json. The other volumes stay as they are.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import shutil
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import EVENING as STAGING
from . import __version__
from .readers import read
from .repair import KINDS, load

WIDTHS = (1.5, 3.0, 6.0, 12.0, 24.0)    # px; stripes are taken out width by width, each up to twice the one before
LENGTH = 601                        # px; a curtain runs at least this far down the face
STEPS = 40                          # the running median looks at this many places along that length, each the mean of the rows between
SPARE = 1.0                         # a stripe counts as curtain once it is this many times what tissue alone gives
NEAR = 64.0                         # px; over this distance the tissue is taken to be alike, for what it alone gives
BROAD = 64.0                        # px; brightness that changes more slowly than this is evened out
ROUNDS = 3                          # of fitting the broad brightness, each one heeding outliers less
BROAD_NM = 500.0                    # the same where the pixel size is known: smaller than organelles are apart
WORTH = 0.1                         # curtains weaker than this share of the detail are left in,
STRAIGHT = 2.0                      # and so are stripes that are not this many times as strong as detail that leans a little
SAMPLE = 16                         # slices that are measured before anything is written
STAGES = ("sharpen.json", "_sharpened"), ("denoise.json", "_denoised"), ("repair.json", "_repaired")


def _kernel(sigma, device):
    r = max(1, int(3.5 * sigma + 0.5))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-x * x / 2 / sigma / sigma)
    return k / k.sum(), r


def blur(a, sigma, axis):
    """Gaussian blur of (h, w) along one axis (0: down, 1: across), mirrored at the edges."""
    k, r = _kernel(sigma, a.device)
    n = a.shape[axis]
    while r >= n:                                           # a frame smaller than the kernel: mirror as far as it goes
        r = n - 1
        k = k[len(k) // 2 - r:len(k) // 2 + r + 1] / k[len(k) // 2 - r:len(k) // 2 + r + 1].sum()
    a = a[None, None]
    if axis == 1:
        return F.conv2d(F.pad(a, (r, r, 0, 0), mode="reflect"), k[None, None, None])[0, 0]
    return F.conv2d(F.pad(a, (0, 0, r, r), mode="reflect"), k[None, None, :, None])[0, 0]


def smooth(a, ok, sigma, axis=None):
    """Blur that counts only the places ``ok``; elsewhere, and where nothing is near, 0. ``axis=None``: both ways."""
    w = ok.float()
    v, w = a * w, w.clone()
    for ax in ((0, 1) if axis is None else (axis,)):
        v, w = blur(v, sigma, ax), blur(w, sigma, ax)
    return torch.where(w > 1e-3, v / w.clamp(min=1e-3), torch.zeros_like(v))


def running(b, ok, length):
    """Median of every column over ``length`` rows around each place, counting only ``ok``; nan where none are."""
    h, w = b.shape
    p = max(1, length // STEPS)
    p = p if h >= 8 * p else 1
    hh = -(-h // p) * p
    v = torch.where(ok, b, torch.nan)
    v = F.pad(v[None], (0, 0, 0, hh - h), value=torch.nan)[0].reshape(hh // p, p, w).nanmean(1)
    half = max(1, min(length // p // 2, (v.shape[0] - 1) // 2))
    v = torch.cat([v[1:half + 1].flip(0), v, v[-half - 1:-1].flip(0)])                  # mirrored at both ends
    out = torch.empty((hh // p, w), device=b.device)
    step = max(1, int(4e7 // ((2 * half + 1) * w)))         # rows at a time, to bound the memory
    for i in range(0, hh // p, step):
        out[i:i + step] = v[i:i + step + 2 * half].unfold(0, 2 * half + 1, 1).nanmedian(-1).values
    out = torch.nan_to_num(out)
    return F.interpolate(out[None, None], size=(hh, w), mode="bilinear", align_corners=False)[0, 0, :h]


def bands(a, ok, axis):
    """Detail of ``a`` across ``axis`` by width: finer than WIDTHS[0], then between each width and the next."""
    out, prev = [], a
    for s in WIDTHS:
        low = smooth(a, ok, s, axis)
        out.append(torch.where(ok, prev - low, torch.zeros_like(a)))
        prev = low
    return out


def curtains(a, ok, spare=SPARE, length=LENGTH):
    """The stripes that run down the frame ``a`` (h, w), where ``ok`` says it was imaged.

    A stripe is what a whole stretch of a column shares, width by width: the median over the stretch, which a membrane that
    crosses the column does not move, and which follows a curtain that begins or ends. Tissue alone leaves something in such
    a median as well. How much shows across the other direction, where no curtains run: the same medians along the rows. A
    stripe is taken out by as much as it exceeds that, so that a frame without curtains is left alone.

    The median takes a curtain that begins or ends in the stretch, or grows steadily weaker, as it is; a longer stretch only
    makes it surer of what is tissue."""
    length = min(length, a.shape[0] // 3 * 2 // 2 * 2 + 1, a.shape[1] // 3 * 2 // 2 * 2 + 1)
    out = torch.zeros_like(a)
    for down, across in zip(bands(a, ok, 1), bands(a.T, ok.T, 1)):
        e = running(down, ok, length)
        if spare:
            alone = running(across, ok.T, length).T          # medians along the rows: tissue only
            alone = torch.sqrt(smooth(alone * alone, ok, NEAR))
            e = e * (1 - (spare * alone) ** 2 / (e * e).clamp(min=1e-12)).clamp(min=0)
        out += e
    return torch.where(ok, out, torch.zeros_like(out))


def _zero(a, sigma, axis):
    """Gaussian blur along one axis with nothing beyond the edges."""
    k, r = _kernel(sigma, a.device)
    k = k.to(a.dtype)
    if axis == 1:
        return F.conv2d(a[None, None], k[None, None, None], padding=(0, r))[0, 0]
    return F.conv2d(a[None, None], k[None, None, :, None], padding=(r, 0))[0, 0]


def sloped(v, w, sigma):
    """At every place the value there of the plane that fits ``v`` best around it, with weights ``w`` and a Gaussian
    neighborhood. A plain weighted mean is pulled towards the inside at an edge, where a cloud does not end; a plane is not."""
    v, w = v.double(), w.double()
    y, x = torch.meshgrid(torch.arange(v.shape[0], device=v.device, dtype=torch.float64) / sigma,
                          torch.arange(v.shape[1], device=v.device, dtype=torch.float64) / sigma, indexing="ij")
    g = lambda q: _zero(_zero(q, sigma, 0), sigma, 1)
    s0, sx, sy, sxx, sxy, syy = g(w), g(w * x), g(w * y), g(w * x * x), g(w * x * y), g(w * y * y)
    t0, tx, ty = g(w * v), g(w * v * x), g(w * v * y)
    mx, my = sx - x * s0, sy - y * s0                       # moments about the place itself
    mxx, mxy, myy = sxx - 2 * x * sx + x * x * s0, sxy - x * sy - y * sx + x * y * s0, syy - 2 * y * sy + y * y * s0
    keep = 0.1 * s0 + 1e-9                                  # holds the slopes back where few places around say anything
    A = torch.stack([torch.stack([s0 + 1e-9, mx, my], -1), torch.stack([mx, mxx + keep, mxy], -1), torch.stack([my, mxy, myy + keep], -1)], -2)
    fit = torch.linalg.solve(A, torch.stack([t0, tx - x * t0, ty - y * t0], -1)[..., None])[..., 0, 0]
    return torch.where(s0 > 1e-3, fit, torch.zeros_like(fit)).float()


def broad(a, ok, sigma=BROAD):
    """Brightness of ``a`` that changes slowly across the frame: a smooth surface through it that small strong things, such
    as bright rims and dark droplets, pull along less with every round."""
    small = max(1, int(sigma // 8))
    v = F.avg_pool2d((a * ok)[None, None], small, ceil_mode=True)[0, 0]
    w = F.avg_pool2d(ok.float()[None, None], small, ceil_mode=True)[0, 0]
    v, has = torch.where(w > 0.25, v / w.clamp(min=1e-3), torch.zeros_like(v)), w > 0.25
    g = sloped(v, has, sigma / small)
    for _ in range(ROUNDS - 1):
        r = torch.where(has, v - g, torch.zeros_like(v))
        s = 1.4826 * r[has].abs().median() + 1e-6
        g = sloped(v, has / (1 + (r / (2.5 * s)) ** 2), sigma / small)
    g = F.interpolate(g[None, None], size=(v.shape[0] * small, v.shape[1] * small), mode="bilinear", align_corners=False)[0, 0]
    g = F.pad(g[None, None], (0, max(0, a.shape[1] - g.shape[1]), 0, max(0, a.shape[0] - g.shape[0])), mode="replicate")[0, 0][:a.shape[0], :a.shape[1]]
    return torch.where(ok, g, torch.zeros_like(g))


def striped(a, ok):
    """How much stronger the detail of ``a`` is that runs straight down the frame than detail that leans a little: power at
    no change along Y over power next to it, for stripes between 4 and 64 px wide. 1 where there are no curtains."""
    rows, cols = torch.where(ok.any(1))[0], torch.where(ok.any(0))[0]
    if len(rows) < 64 or len(cols) < 64:
        return float("nan")
    t, m = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], ok[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].float()
    t = (t - smooth(t, m > 0, 32.0)) * m
    h, w = t.shape
    t = t * torch.hann_window(h, device=a.device)[:, None] * torch.hann_window(w, device=a.device)[None]
    p = torch.fft.rfft2(t).abs() ** 2
    fx = torch.fft.rfftfreq(w, device=a.device)
    keep = (fx > 1 / 64) & (fx < 1 / 4)
    k = max(2, h // 128)                                    # rows of the spectrum next to the one of straight stripes
    straight = p[0, keep].sum()
    near = (p[k:3 * k, keep].sum() + p[-3 * k + 1:-k + 1, keep].sum()) / (4 * k)
    return float(straight / near.clamp(min=1e-12))


class Evened:
    """The volume without curtains and with even brightness, as the writers want it."""

    def __init__(self, vol, skip, device, stripes=True, sigma=0.0, level=0.0):
        self.vol, self.skip, self.device, self.stripes, self.sigma, self.level = vol, skip, device, stripes, sigma, level
        self.shape, self.dtype, self.lock = vol.shape, vol.dtype.newbyteorder("="), threading.Lock()

    def parts(self, z):
        """(slice, curtains, broad brightness, where it was imaged) as tensors; None for a slice that is passed over."""
        a = np.nan_to_num(np.asarray(self.vol.read(z)).astype(np.float32))
        if z in self.skip or not (a > 0).any():
            return None
        with self.lock:
            t = torch.as_tensor(a, device=self.device)
            ok = t > 0
            c = curtains(t, ok) if self.stripes else torch.zeros_like(t)
            b = broad(t - c, ok, self.sigma) if self.sigma else torch.zeros_like(t)
        return t, c, b, ok

    def slice(self, z):
        got = self.parts(z)
        if got is None:
            return np.asarray(self.vol.read(z)).astype(self.dtype)
        t, c, b, ok = got
        a = t - c - b + (self.level if self.sigma else 0.0)
        if self.dtype.kind in "ui":
            i = np.iinfo(self.dtype)
            a = a.round().clamp(1 if self.dtype.kind == "u" else i.min, i.max)
        return torch.where(ok, a, torch.zeros_like(a)).cpu().numpy().astype(self.dtype)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="easyvem.even", description="Takes curtains and uneven brightness out of a volume.")
    ap.add_argument("folder", help="result folder of an alignment")
    ap.add_argument("--curtains", choices=("auto", "remove", "keep"), default="auto", help="stripes down the face (default: remove them if they are found)")
    ap.add_argument("--brightness", choices=("even", "keep"), default="keep",
                    help="broad brightness that follows no tissue, as charging makes it: even it out, or keep it (default). The program cannot tell it from tissue")
    ap.add_argument("--broad", type=float, default=0, help=f"nm; brightness that changes more slowly than this is evened out (default {BROAD_NM:g})")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="where to compute (default: GPU if there is one)")
    ap.add_argument("--workers", type=int, default=4, help="parallel threads for writing (default 4)")
    ap.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.workers < 1 or a.broad < 0:
        ap.error("--workers must be positive and --broad not negative")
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

    dev = a.device if a.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        sys.exit("No usable GPU was found. Choose CPU.")
    try:
        r, _, vol, name = load(a.folder)
    except ValueError as e:
        sys.exit(str(e))
    names, tag = list(r["volumes"]), "_aligned"
    for record, mark in STAGES:                              # the latest stage that was made
        try:
            with open(os.path.join(a.folder, record), encoding="utf-8") as fh:
                made = json.load(fh)["volumes"]
            first = next(f for f in made if os.path.exists(os.path.join(a.folder, f)))
            vol, name, names, tag = read(os.path.join(a.folder, first)), first, made, mark
            break
        except (OSError, ValueError, KeyError, StopIteration):
            continue
    n, skip = vol.shape[0], set(r["checks"]["blank"])
    px = vol.voxel_nm[0] if vol.voxel_nm and vol.voxel_nm[0] else 0
    sigma = (a.broad or BROAD_NM) / px if px else BROAD
    log(f"{name}: {n} slices, on the {'GPU' if dev == 'cuda' else 'CPU'}")

    # 1. what there is: curtains, and broad brightness against the detail in it
    use = [z for z in range(n) if z not in skip]
    if not use:
        sys.exit("This volume has no slices to work on. Nothing was written.")
    zs = [use[int(i)] for i in np.linspace(0, len(use) - 1, min(SAMPLE, len(use)))]
    both, rows = Evened(vol, skip, dev, True, sigma), []
    for i, z in enumerate(zs):
        got = both.parts(z)
        if got is not None:
            t, c, b, ok = got
            fine = t - c - b
            rows.append(dict(slice=z, curtains=float(c[ok].std()), broad=float(b[ok].std()), level=float(b[ok].median()), detail=float(fine[ok].std()),
                             striped=striped(t, ok), striped_after=striped(t - c, ok)))
        progress("measure", i + 1, len(zs))
    if not rows:
        sys.exit("The slices that were looked at are empty. Nothing was written.")
    mid = lambda k: float(np.nanmedian([q[k] for q in rows]))
    level = float(np.median([q["level"] for q in rows]))
    spread = float(np.sqrt(np.mean([q["broad"] ** 2 + (q["level"] - level) ** 2 for q in rows])))       # within slices and between them
    log(f"curtains: {mid('curtains'):.2f} gray values, against {mid('detail'):.2f} of detail; straight stripes are {mid('striped'):.1f} times as strong as leaning detail")
    log(f"brightness that changes over more than {sigma:.0f} px: {spread:.2f} gray values, {spread / max(mid('detail'), 1e-9):.1f} times the detail")
    stripes = a.curtains == "remove" or (a.curtains == "auto" and mid("curtains") > WORTH * mid("detail") and mid("striped") > STRAIGHT)
    flat = a.brightness == "even"
    if a.curtains == "auto" and not stripes:
        log("no curtains worth removing were found")
    log("it is evened out, as asked" if flat else "it is kept: that may be tissue or charging, which cannot be told apart here. Ask for it to be evened out if it is charging")
    if not stripes and not flat:
        sys.exit("No curtains were found, and the brightness was to be kept. Nothing was written.")
    if stripes:
        log(f"after their removal straight stripes are {mid('striped_after'):.1f} times as strong as leaning detail")

    stem, files = os.path.join(a.folder, STAGING), []
    shutil.rmtree(stem, ignore_errors=True)
    os.makedirs(stem)
    out = Evened(vol, skip, dev, stripes, sigma if flat else 0.0, level)
    for f in names:
        kind = next(k for k in KINDS if f.endswith(tag + k))
        files.append(f.replace(tag + kind, "_evened" + kind))
        log("writing " + files[-1])
        KINDS[kind](out, os.path.join(stem, files[-1]), vol.voxel_nm, a.workers, progress)
    num = lambda v: None if not np.isfinite(v) else round(float(v), 3)
    info = dict(easyvem=__version__, source=name, volumes=files, curtains_removed=bool(stripes), brightness_evened=bool(flat), broad_px=num(sigma), level=num(level),
                curtains=num(mid("curtains")), detail=num(mid("detail")), brightness=num(spread),
                striped=dict(before=num(mid("striped")), after=num(mid("striped_after")) if stripes else None),
                slices=[{k: (v if k == "slice" else num(v)) for k, v in q.items()} for q in rows])
    with open(os.path.join(stem, "even.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    from .__main__ import publish
    publish(stem, a.folder, files + ["even.json"])
    log("done")


if __name__ == "__main__":
    main()
