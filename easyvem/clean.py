"""Removes noise from a finished alignment: python -m easyvem.clean <result folder>

Starts from the repaired volume if there is one, else from the aligned one. Writes <name>_denoised.* and denoise.json, which
says how much noise went and how much detail stayed. The other volumes stay as they are."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import dataclasses
import json
import shutil
import sys
import threading
import time

import cv2
import numpy as np
import psutil
import torch

from . import CLEANING as STAGING
from . import __version__, denoise
from .motion import LineMotion
from .noise import APART, Noise, high, measure, resampled, tissue
from .readers import read
from .repair import KINDS, load

HOLD = 25                           # every so many slices one is never shown as an answer, to judge with
STEPS = 12000
SHARP = 0.2                         # most that the finest detail may differ from pure noise (noise.tails)
KNOWN = 0.03                        # how well the power of the noise is known; an error that is a smaller share of it cannot be told from none
WIDE = 3                            # px, lines drawn to see what happens to faint detail: as fine as real detail gets
BANDS = ((50, 12), (12, 8), (8, 6), (6, 5), (5, 4), (4, 3))          # px, periods of detail


class Memory:
    """Slices as float32. Keeps as much of the volume in memory as fits; the network learns from that part."""

    def __init__(self, vol, n, skip, share=0.35):
        self.vol, self.lock = vol, threading.Lock()
        size = int(np.prod(vol.shape[1:])) * vol.dtype.itemsize
        fit = max(64, int(share * psutil.virtual_memory().available / size))
        use = [z for z in range(n) if z not in skip]
        if fit < len(use):                                   # pieces of 32 slices, spread over the stack
            starts = np.linspace(0, len(use) - 32, fit // 32).astype(int)
            use = sorted({use[s + i] for s in starts for i in range(32)})
        self.kept, self.recent, self.use = {}, {}, use

    def load(self, progress=lambda *a: None):
        for i, z in enumerate(self.use):
            self.kept[z] = np.ascontiguousarray(self.vol.read(z)).astype(self.vol.dtype.newbyteorder("="))
            progress("load", i + 1, len(self.use))

    def __call__(self, z):
        a = self.kept.get(z)
        if a is None:
            with self.lock:
                a = self.recent.get(z)
                if a is None:
                    a = self.recent[z] = np.asarray(self.vol.read(z))
                    while len(self.recent) > 16:
                        self.recent.pop(next(iter(self.recent)))
        return np.nan_to_num(a.astype(np.float32))

    def part(self, z, box):
        """A part of slice z as float32. Learning asks for small parts of large slices, many thousand times."""
        a = self.kept.get(z)
        return self(z)[box] if a is None else np.nan_to_num(a[box].astype(np.float32))


def judge(net, src, zs, seed=1):
    """On slices the network never had as an answer: error before and after in gray values, and the share of the true detail
    that is kept, by its size. Needs no truth: both halves of a pair show the same tissue, with independent noise."""
    gen = torch.Generator(src.device).manual_seed(seed)
    err, had, K, T, A = [], [], 0, 0, 0
    f = None
    for z in zs:
        y1, s1, y2, s2, ok = src.pair(z, gen)
        h, w = (q // 8 * 8 for q in y2.shape[1:])
        with torch.no_grad():
            out = net(y1[..., :h, :w], s1[..., :h, :w])[0]
        y2, s2, ok, mid = y2[0, :h, :w], s2[0, :h, :w], ok[0, :h, :w], y1[0, denoise.SIDE, :h, :w]
        err.append(float((((out - y2) ** 2 - s2 ** 2) * ok).sum() / ok.sum()))
        _, size, _ = src.stack(z)
        had.append(float((size[0, denoise.SIDE, :h, :w] ** 2 * ok).sum() / ok.sum()))
        if f is None:
            f = torch.hypot(torch.fft.fftfreq(h, device=src.device)[:, None], torch.fft.rfftfreq(w, device=src.device)[None])
            win = torch.hann_window(h, device=src.device)[:, None] * torch.hann_window(w, device=src.device)[None]
        F = [torch.fft.rfft2((q - q[ok].mean()) * ok * win) for q in (out, y2, mid)]
        K, T, A = K + (F[0] * F[1].conj()).real, T + (F[2] * F[1].conj()).real, A + torch.sqrt(torch.abs(F[1]) ** 2 * torch.abs(F[2]) ** 2)
    u = src.unit
    # Without any model: detail finer than 3 px is noise only, so what is left of it is noise that came through.
    hp, B = high(src.device), 12
    r = hp.shape[-1] // 2
    lo, top = (float(q) for q in np.percentile(np.concatenate([src.get(z)[::4, ::4].ravel() for z in zs]), (1, 99.5)))
    P = np.zeros((2, B))
    for z in zs:
        y, _, ok = src.stack(z)
        with torch.no_grad():
            out = denoise.clean(net, src, z)
        g = tissue(y[:, [denoise.SIDE - APART, denoise.SIDE + APART]].mean(1, keepdim=True))[0, 0] * u + src.middle
        ok = (torch.nn.functional.max_pool2d((~ok).float()[None], 2 * r + 1, 1, r)[0, 0] == 0)
        ok[:r], ok[-r:], ok[:, :r], ok[:, -r:] = False, False, False, False
        k = ((g[ok] - lo) * (B / (top - lo))).long().clamp(0, B - 1)
        for i, q in enumerate((y[0, denoise.SIDE] * u, torch.nan_to_num(out))):
            fine = torch.nn.functional.conv2d(q[None, None], hp, padding=r)[0, 0]
            P[i] += torch.bincount(k, fine[ok].double() ** 2, minlength=B).cpu().numpy()
    left = dict(all=round(float(P[1].sum() / P[0].sum()), 4), by_gray=[dict(gray=round(lo + (i + 0.5) * (top - lo) / B, 1), left=round(float(P[1, i] / P[0, i]), 4)) for i in range(B) if P[0, i] > 0.005 * P[0].sum()])
    kept = []
    for lo, hi in BANDS:
        m = (f >= 1 / lo) & (f < 1 / hi)
        tissue_part = float(T[m].sum() / A[m].sum())         # of what the slices show at this size
        kept.append(dict(period_px=[hi, lo], kept=round(float(K[m].sum() / T[m].sum()), 3) if tissue_part > 0.6 else None))
    e, was = float(np.mean(err)), float(np.mean(had))       # the error is what is left after the noise is taken off: a small difference of large numbers
    return dict(noise_before=round(u * was ** 0.5, 3), error_after=round(u * e ** 0.5, 3) if e > KNOWN * was else None, error_below=round(u * (KNOWN * was) ** 0.5, 3),
                detail_kept=kept, fine_noise_left=left)


def lines(h, w, rng):
    """Straight lines WIDE px wide and 40 px long, bright and dark, apart from each other: -1 to 1."""
    a = np.zeros((h, w), np.float32)
    for cy in range(36, h - 36, 64):
        for cx in range(36, w - 36, 64):
            t, (jx, jy) = rng.uniform(0, np.pi), rng.uniform(-8, 8, 2)
            ends = [(int(round(16 * (cx + jx + s * 20 * np.cos(t)))), int(round(16 * (cy + jy + s * 20 * np.sin(t))))) for s in (-1, 1)]
            cv2.line(a, *ends, float(rng.choice((-1.0, 1.0))), 1, cv2.LINE_AA, 4)
    a = cv2.GaussianBlur(a, (0, 0), WIDE / 2.355)
    return a / np.abs(a).max()


def faint(net, src, zs, seed=2):
    """Draws faint lines into real slices and looks for them afterwards. No model of the noise is needed for this.
    alone: the line is in one slice only; three: also in the slice before and behind; ghost: what shows of a line that is in
    the next slice only. All three where there is tissue. empty: as three, but where there is none: there the network has
    learned to expect nothing, and gives up faint detail sooner."""
    rng, out = np.random.default_rng(seed), []
    mean = lambda a: torch.nn.functional.avg_pool2d(a[None, None], 33, 1, 16)[0, 0]
    for strength in (1, 3):                                  # times the noise
        got = dict(alone=[0, 0], three=[0, 0], ghost=[0, 0], empty=[0, 0])
        area = []
        for z in zs:
            y, size, ok = src.stack(z)
            h, w = (q // 8 * 8 for q in y.shape[2:])
            y, size, ok = y[..., :h, :w], size[..., :h, :w], ok[0, :h, :w]
            p = torch.as_tensor(lines(h, w, rng), device=src.device) * strength * size[0, denoise.SIDE] * ok
            with torch.no_grad():
                plain = net(y, size)[0]
                full = (mean(plain ** 2) - mean(plain) ** 2) > 1         # tissue: more than the noise in 33 x 33 px
                area.append(float(full[ok].float().mean()))
                for k, where in (("alone", [denoise.SIDE]), ("three", [denoise.SIDE - 1, denoise.SIDE, denoise.SIDE + 1]), ("ghost", [denoise.SIDE + 1])):
                    drawn = y.clone()
                    drawn[0, where] += p
                    found = (net(drawn, size)[0] - plain) * p
                    got[k][0] += float(found[full].sum())
                    got[k][1] += float((p * p)[full].sum())
                    if k == "three":
                        got["empty"][0] += float(found[~full].sum())
                        got["empty"][1] += float((p * p)[~full].sum())
        area = float(np.mean(area))
        out.append(dict(strength=strength, tissue_area=round(area, 3), **{k: round(a / b, 3) if b > 0 and (area < 0.97 if k == "empty" else area > 0.03) else None for k, (a, b) in got.items()}))
    return out


def network(folder, get, n, skip, device):
    """The network of a finished noise reduction, and the slices with their noise as it knew them (denoise.pt)."""
    ck = torch.load(os.path.join(folder, "denoise.pt"), map_location=device, weights_only=True)
    noise = Noise(**{k: v.cpu().numpy() if v.ndim else float(v) for k, v in ck["noise"].items()})     # an older file has no kx, ky
    src = denoise.Source(get, n, noise, skip, device)
    src.unit, src.middle = float(ck["unit"]), float(ck["middle"])
    net = denoise.Net().to(device)
    net.load_state_dict(ck["weights"])
    return net.eval(), src


def kept(r, h):
    """What the alignment's resampling kept of the noise of every slice, along X and along Y (noise.resampled); None if the
    result does not say how the slices were moved."""
    try:
        C = np.asarray(r["path"], float) - np.asarray(r["trend_path"], float)
        motion = LineMotion(h, h / (C.shape[1] - 2))
        if motion.size != C.shape[1]:
            return None
        s = motion.shifts(C, np.arange(0, h, 8))             # (slices, lines, x and y)
    except (KeyError, ValueError, TypeError, IndexError):
        return None
    return np.stack([resampled(q[:1, 0]) for q in s]), np.stack([resampled(q[:, 1]) for q in s])


class Cleaned:
    """The denoised volume, as the writers want it."""

    def __init__(self, vol, net, src, copies, skip):
        self.vol, self.net, self.src, self.copies, self.skip = vol, net, src, copies, skip
        self.shape, self.dtype, self.lock = vol.shape, vol.dtype.newbyteorder("="), threading.Lock()

    def slice(self, z):
        z = self.copies.get(z, z)
        if z in self.skip:
            return np.asarray(self.vol.read(z)).astype(self.dtype)
        with self.lock:
            a = denoise.clean(self.net, self.src, z).cpu().numpy()
        gone = ~np.isfinite(a)
        if self.dtype.kind in "ui":
            i = np.iinfo(self.dtype)
            a = np.clip(np.rint(np.nan_to_num(a)), 1 if self.dtype.kind == "u" else i.min, i.max)
        return np.where(gone, 0, a).astype(self.dtype)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="easyvem.clean", description="Removes noise from an aligned volume.")
    ap.add_argument("folder", help="result folder of an alignment")
    ap.add_argument("--steps", type=int, default=int(os.environ.get("EASYVEM_DENOISE_STEPS", STEPS)), help=f"how long to learn (default {STEPS})")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="where to compute (default: GPU if there is one)")
    ap.add_argument("--workers", type=int, default=4, help="parallel threads for writing (default 4)")
    ap.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.workers < 1 or a.steps < 1:
        ap.error("--workers and --steps must be positive")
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
        sys.exit("No usable GPU was found. Choose CPU; it takes many hours for a large volume.")
    try:
        r, _, al, name = load(a.folder)
        fixed = name.replace("_aligned", "_repaired")
        if os.path.exists(os.path.join(a.folder, "repair.json")) and os.path.exists(os.path.join(a.folder, fixed)):
            al, name = read(os.path.join(a.folder, fixed)), fixed
    except ValueError as e:
        sys.exit(str(e))
    copies, skip = {}, set(r["checks"]["blank"])
    for z in r["checks"]["repeated"]:
        copies[z] = copies.get(z - 1, z - 1)
    skip |= set(copies)
    n = al.shape[0]
    if n - len(skip) < 30 or min(al.shape[1:]) < denoise.PATCH:
        sys.exit("This volume is too small to learn from: it needs 30 slices of 128 x 128 pixels.")
    log(f"{name}: {n} slices, on the {'GPU' if dev == 'cuda' else 'CPU'}")
    get = Memory(al, n, skip)
    get.load(progress)
    noise = measure(get, n, skip, dev, progress, kept(r, al.shape[1]))
    log(f"noise: {np.median(noise.size):.2f} gray values in a typical slice, {np.percentile(noise.scale, 5):.2f} to {np.percentile(noise.scale, 95):.2f} times that in others")
    log(f"finest detail: tails {noise.tails:.2f} (0 for pure noise)")
    if noise.tails > SHARP:
        sys.exit("This volume has real detail as fine as single pixels. "
                 "The noise reduction needs that finest detail to be noise only, as it is where pixels are much smaller than the resolution. Nothing was written.")
    src = denoise.Source(get, n, noise, skip, dev)
    known = set(get.use)
    inside = [z for z in src.use if all(q in known for q in src.zs(z))]
    hold = inside[HOLD // 2::HOLD]
    net = denoise.train(src, a.steps, sorted(set(inside) - set(hold)), log=log, progress=progress)
    score = judge(net, src, hold[:: max(1, len(hold) // 24)])
    score["faint_lines"] = faint(net, src, hold[:: max(1, len(hold) // 8)])
    if score["error_after"] is None:
        log(f"noise {score['noise_before']:.2f} -> error below {score['error_below']:.2f} gray values, on slices that were held back: too small against this noise to be measured")
    else:
        log(f"noise {score['noise_before']:.2f} -> error {score['error_after']:.2f} gray values, on slices that were held back")
    left = score["fine_noise_left"]
    log(f"noise finer than 3 px that is left: {100 * left['all']:.1f}%; by gray value {100 * min(q['left'] for q in left['by_gray']):.1f} to {100 * max(q['left'] for q in left['by_gray']):.1f}%")
    seen = [f"{k['period_px'][0]}-{k['period_px'][1]} px {100 * k['kept']:.0f}%" for k in score["detail_kept"] if k["kept"] is not None]
    log("detail kept: " + ", ".join(seen) if seen else "detail kept: not measurable here, the noise outweighs the tissue at every size up to 50 px; see the lines below")
    for q in score["faint_lines"]:
        if q["three"] is not None:
            log(f"a line {WIDE} px wide, {q['strength']} times the noise, in tissue: {100 * q['three']:.0f}% kept if it is in three slices, {100 * q['alone']:.0f}% if in one only; "
                f"{100 * q['ghost']:.0f}% of a line in the next slice shows")
        if q["empty"] is not None:
            log(f"   the same line in three slices where there is no tissue: {100 * q['empty']:.0f}% kept")
    stem, files = os.path.join(a.folder, STAGING), []
    shutil.rmtree(stem, ignore_errors=True)
    os.makedirs(stem)
    out = Cleaned(al, net, src, copies, set(r["checks"]["blank"]))
    for f in r["volumes"]:
        kind = next(k for k in KINDS if f.endswith("_aligned" + k))
        files.append(f.replace("_aligned" + kind, "_denoised" + kind))
        log("writing " + files[-1])
        KINDS[kind](out, os.path.join(stem, files[-1]), al.voxel_nm, a.workers, progress)
    torch.save(dict(weights=net.state_dict(), noise={k: torch.as_tensor(v) for k, v in dataclasses.asdict(noise).items() if v is not None}, unit=src.unit, middle=src.middle),
               os.path.join(stem, "denoise.pt"))            # numbers only: the network and the noise it was made for
    info = dict(easyvem=__version__, source=name, volumes=files, network="denoise.pt", steps=a.steps, **score)
    with open(os.path.join(stem, "denoise.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    from .__main__ import publish
    publish(stem, a.folder, files + ["denoise.pt", "denoise.json"])
    log("done")


if __name__ == "__main__":
    main()
