"""Undoes blur that is stronger in one direction: python -m easyvem.sharpen <result folder>

In FIB-SEM the beam meets the block face at an angle, so its spot is longer in one direction of the image, and thin
membranes come out wider across that direction than across the other. How much wider is measured on the membranes
themselves, and that much blur is taken out of the denoised volume. Against a known truth (real tissue, blurred by as
much, with the measured noise) this brought the error down by a fifth; a network taught to sharpen did no better.
Writes <name>_sharpened.* and sharpen.json; the other volumes stay as they are.

Blur that is the same in all directions is not touched: nothing in the volume says how large it is."""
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
import torch.nn.functional as tf
from scipy.ndimage import distance_transform_edt
from scipy.stats import kendalltau, theilslopes

from . import SHARPENING as STAGING
from . import __version__, clean, denoise, noise
from .readers import read
from .repair import KINDS, load

FIND = 1.2                          # px, scale at which membranes are found
REACH, STEP = 9.0, 0.25             # px, the profile taken across a membrane
HALF = 5.545                        # width at half height, squared, of a Gaussian of variance 1
WORTH = 0.3                         # px^2 of blur (variance); a smaller difference between directions is left alone
LARGEST = 6.0                       # px^2; more than that is not undone
MOST = 2.5                          # largest gain at any frequency
FADE = (0.25, 0.35)                 # cycles per px: between these the gain goes back to 1; finer than that there is no tissue
SEEN = (6.0, (0.30, 0.40))          # limits while the blur is measured: wide enough to return a blur that was put in, to 2 px^2
FINE = 0.02                         # px^2, steps of the blur
PARTS, EACH = 8, 16                 # the stack is measured in so many parts, on so many slices each
BINS = 48                           # of the frequency maps, per 0.5 cycles per pixel
PAD = 32


def ridges(img, floor, device="cpu"):
    """Thin, clean lines in an image: (direction across the line in degrees from X towards Y, width at half height in
    px, lowest point beside it as a share of its height, y, x), one row per point. Lines must be at least ``floor`` high."""
    a = torch.as_tensor(img, dtype=torch.float32, device=device)[None, None]
    H, W = a.shape[2:]
    x = torch.arange(-5, 6.0, device=device)
    g0 = torch.exp(-x * x / 2 / FIND ** 2)
    g0 = g0 / g0.sum()
    g1, g2 = -x / FIND ** 2 * g0, (x * x / FIND ** 4 - 1 / FIND ** 2) * g0
    sep = lambda ky, kx: tf.conv2d(tf.conv2d(a, ky[None, None, :, None], padding=(5, 0)), kx[None, None, None], padding=(0, 5))[0, 0]
    hyy, hxx, hxy = sep(g2, g0), sep(g0, g2), sep(g1, g1)
    d, m = torch.sqrt((hyy - hxx) ** 2 / 4 + hxy ** 2), (hyy + hxx) / 2
    l1, l2 = torch.where(m >= 0, m + d, m - d), torch.where(m >= 0, m - d, m + d)      # curvature across and along
    th = 0.5 * torch.atan2(2 * hxy, hxx - hyy)
    nx, ny = torch.cos(th), torch.sin(th)
    v = hxx * nx * nx + 2 * hxy * nx * ny + hyy * ny * ny
    swap = (v - l1).abs() > (v - l2).abs()
    nx, ny = torch.where(swap, -ny, nx), torch.where(swap, nx, ny)
    s = l1.abs()
    ok = torch.zeros_like(s, dtype=torch.bool)
    edge = int(REACH) + 3
    ok[edge:-edge, edge:-edge] = True
    ok &= (tf.max_pool2d((a <= 0).float(), 2 * edge + 1, 1, edge)[0, 0] == 0) & (l2.abs() < 0.25 * s)
    if int(ok.sum()) < 1000:
        return np.zeros((0, 5))
    idx = (ok & (s > torch.quantile(s[ok][::17], 0.9))).nonzero()
    if len(idx) > 60000:
        idx = idx[torch.randperm(len(idx), device=device, generator=torch.Generator(device).manual_seed(0))[:60000]]
    off = torch.arange(-REACH, REACH + 1e-6, STEP, device=device)
    ux, uy = nx[idx[:, 0], idx[:, 1]], ny[idx[:, 0], idx[:, 1]]
    grid = torch.stack([2 * (idx[:, 1:2] + off[None] * ux[:, None]) / (W - 1) - 1, 2 * (idx[:, 0:1] + off[None] * uy[:, None]) / (H - 1) - 1], -1)[None]
    p = tf.grid_sample(a, grid, mode="bicubic", align_corners=True)[0, 0] * torch.sign(-l1[idx[:, 0], idx[:, 1]])[:, None]
    L = len(off)
    c, near, far = L // 2, int(1 / STEP), int(2 / STEP)
    k = p[:, c - near:c + near + 1].argmax(1) + c - near    # the top, within 1 px of the point
    left, right = p[:, :far].mean(1), p[:, -far:].mean(1)   # 7 to 9 px away
    base = (left + right) / 2
    height = p.gather(1, k[:, None])[:, 0] - base
    q = (p - base[:, None]) / height[:, None].clamp_min(1e-6)
    j = torch.arange(L, device=device)[None]
    after, before = (q < 0.5) & (j > k[:, None]), (q < 0.5) & (j < k[:, None])
    j1, j0 = after.float().argmax(1), L - 1 - before.flip(1).float().argmax(1)
    good = (height > floor) & ((left - right).abs() < 0.2 * height) & after.any(1) & before.any(1)
    take = lambda i: q.gather(1, i.clamp(0, L - 1)[:, None])[:, 0]
    e1 = off[(j1 - 1).clamp(0)] + (take(j1 - 1) - 0.5) / (take(j1 - 1) - take(j1)).clamp_min(1e-6) * STEP
    e0 = off[(j0 + 1).clamp(max=L - 1)] - (take(j0 + 1) - 0.5) / (take(j0 + 1) - take(j0)).clamp_min(1e-6) * STEP
    six = int(1.5 / STEP)
    outside = (j < (j0 - six)[:, None]) | (j >= (j1 + six)[:, None])
    good &= (torch.where(outside, q, torch.zeros_like(q)).max(1).values <= 0.5)        # no other line in the profile
    ang = torch.rad2deg(torch.atan2(uy, ux)) % 180
    return torch.stack([ang, e1 - e0, q.min(1).values, idx[:, 0].float(), idx[:, 1].float()], 1)[good].cpu().numpy()


def directions(R, parts=12):
    """Width of the thinner lines by direction: [(degrees, px, lowest point beside them)], nan where there are too few."""
    out = []
    for i in range(parts if len(R) else 0):
        a0 = i * 180 / parts
        near = np.minimum((R[:, 0] - a0) % 180, (a0 - R[:, 0]) % 180) < 90 / parts
        out.append((a0, float(np.percentile(R[near, 1], 25)), float(np.median(R[near, 2]))) if near.sum() >= 40 else (a0, np.nan, np.nan))
    return out


def spread(table):
    """(a, b, phi): width^2 = a + b cos^2(direction - phi), with b >= 0 and phi in degrees: where lines are widest."""
    t = np.array([(a, w) for a, w, _ in table if np.isfinite(w)])
    if len(t) < 6:
        return None
    th = np.deg2rad(t[:, 0])
    A, B, C = np.linalg.lstsq(np.stack([np.ones(len(t)), np.cos(2 * th), np.sin(2 * th)], 1), t[:, 1] ** 2, rcond=None)[0]
    b = 2 * float(np.hypot(B, C))
    return float(A - b / 2), b, float(np.rad2deg(0.5 * np.arctan2(C, B)) % 180)


def along(table, phi):
    """Width^2 across direction phi minus width^2 across the direction at right angles to it; None if too few lines."""
    t = np.array([(a, w) for a, w, _ in table if np.isfinite(w)])
    if len(t) < 6:
        return None
    th = np.deg2rad(t[:, 0])
    _, B, C = np.linalg.lstsq(np.stack([np.ones(len(t)), np.cos(2 * th), np.sin(2 * th)], 1), t[:, 1] ** 2, rcond=None)[0]
    return 2 * float(B * np.cos(2 * np.deg2rad(phi)) + C * np.sin(2 * np.deg2rad(phi)))


def trusted(net, src, zs, seed=3):
    """For every frequency of a slice, what the noise reduction gave: the share that is tissue (0 to 1), and the rest
    as variance per map cell (their sum is its variance in a slice, in units of the network). Maps of (2 BINS, BINS)
    over fy from -0.5 to 0.5 and fx from 0 to 0.5. Needs no truth: the two slices of a pair share the tissue only."""
    gen = torch.Generator(src.device).manual_seed(seed)
    acc = torch.zeros(6, 2 * BINS * BINS, dtype=torch.float64, device=src.device)
    scale = 0.0
    for z in zs:
        y1, s1, y2, _, ok = src.pair(z, gen)
        h, w = (q // 8 * 8 for q in y2.shape[1:])
        with torch.no_grad():
            out = net(y1[..., :h, :w], s1[..., :h, :w])[0]
        ok = ok[0, :h, :w]
        win = torch.hann_window(h, device=src.device)[:, None] * torch.hann_window(w, device=src.device)[None] * ok
        F = [torch.fft.rfft2((q - q[ok].mean()) * win) for q in (out, y2[0, :h, :w], y1[0, denoise.SIDE, :h, :w])]
        fy, fx = torch.fft.fftfreq(h, device=src.device)[:, None], torch.fft.rfftfreq(w, device=src.device)[None]
        i = (((fy + 0.5) * 2 * BINS).long().clamp(0, 2 * BINS - 1) * BINS + (fx * 2 * BINS).long().clamp(0, BINS - 1)).ravel()
        for k, v in enumerate(((F[0] * F[1].conj()).real, (F[2] * F[1].conj()).real, F[0].abs() ** 2, F[1].abs() ** 2, F[2].abs() ** 2, torch.ones_like(F[0].real))):
            acc[k] += torch.bincount(i, v.double().ravel(), minlength=2 * BINS * BINS)
        scale += float(h * w * (win ** 2).sum())
    around = lambda q: 25 * tf.avg_pool2d(tf.pad(q.reshape(1, 1, 2 * BINS, BINS).float(), (2, 2, 2, 2), mode="replicate"), 5, 1)[0, 0]
    kept, tissue, power, one, two, many = (around(q) for q in acc)
    sure = (kept > 0) & (tissue > 3 * torch.sqrt(one * two / many.clamp_min(1)))   # tissue that stands out of the noise of the two slices
    signal = torch.where(sure, kept ** 2 / tissue.clamp_min(1e-30), torch.zeros_like(kept)).clamp(max=power)
    share = (signal / power.clamp_min(1e-30)).clamp(0, 1)
    count = acc[5].reshape(2 * BINS, BINS).float()
    return share, (power - signal) / many.clamp_min(1) * 2 * count / scale         # 2: the other half of the frequencies


def gain(h, w, blur, phi, device, most=MOST, fade=FADE):
    """What every frequency of an (h, w) slice is multiplied by to undo a Gaussian blur of variance ``blur`` px^2 along
    direction ``phi``, as far as tissue goes. The limits are flat optima of the test against a known truth."""
    fy, fx = torch.fft.fftfreq(h, device=device)[:, None], torch.fft.rfftfreq(w, device=device)[None]
    s = fx * np.cos(np.deg2rad(phi)) + fy * np.sin(np.deg2rad(phi))
    t = ((fade[1] - torch.sqrt(fx ** 2 + fy ** 2)) / (fade[1] - fade[0])).clamp(0, 1)
    return 1 + (torch.exp(2 * np.pi ** 2 * blur * s ** 2).clamp(max=most) - 1) * t * t * (3 - 2 * t)


def filled(a):
    """A slice as float32 with what was not imaged filled from the nearest pixel that was, and where that was."""
    a = np.nan_to_num(np.asarray(a).astype(np.float32))
    empty = a <= 0
    if empty.any() and not empty.all():
        i = distance_transform_edt(empty, return_distances=False, return_indices=True)
        a = a[i[0], i[1]]
    return a, empty


class Undo:
    """Takes blur along ``phi`` out of slices of one size."""

    def __init__(self, shape, phi, device, most=MOST, fade=FADE):
        self.shape, self.phi, self.device, self.limits, self.made = shape, phi, device, (most, fade), {}

    def __call__(self, a, blur):
        """``a``: float32 without empty parts; ``blur`` in px^2."""
        key = round(float(blur) / FINE)
        if key not in self.made:
            if len(self.made) > 8:
                self.made.clear()
            self.made[key] = gain(self.shape[0] + 2 * PAD, self.shape[1] + 2 * PAD, key * FINE, self.phi, self.device, *self.limits)
        t = tf.pad(torch.as_tensor(a, device=self.device)[None, None], (PAD,) * 4, mode="reflect")[0, 0]
        return torch.fft.irfft2(torch.fft.rfft2(t) * self.made[key], s=t.shape)[PAD:-PAD, PAD:-PAD].cpu().numpy()


class Sharpened:
    """The sharpened volume, as the writers want it: every slice from the network again, so that it is rounded once only."""

    def __init__(self, vol, net, src, copies, blank, undo, blur):
        self.vol, self.net, self.src, self.copies, self.blank, self.undo, self.blur = vol, net, src, copies, blank, undo, blur
        self.shape, self.dtype, self.lock = vol.shape, vol.dtype.newbyteorder("="), threading.Lock()

    def slice(self, z):
        z = self.copies.get(z, z)
        if z in self.blank:
            return np.asarray(self.vol.read(z)).astype(self.dtype)
        with self.lock:
            a = denoise.clean(self.net, self.src, z).cpu().numpy()
            gone = ~np.isfinite(a)
            if gone.all():
                return np.zeros(a.shape, self.dtype)
            a = self.undo(filled(np.where(gone, 0, a))[0], self.blur[z])
        if self.dtype.kind in "ui":
            i = np.iinfo(self.dtype)
            a = np.clip(np.rint(a), 1 if self.dtype.kind == "u" else i.min, i.max)
        return np.where(gone, 0, a).astype(self.dtype)


def settle(slices, floor, phi, device, start):
    """The blur along ``phi`` whose removal makes thin lines as wide across ``phi`` as across the other direction:
    (px^2, what is left of the difference), or None if the slices show too few lines."""
    undo, blur, tried = Undo(slices[0].shape, phi, device, *SEEN), min(max(start, 0.0), LARGEST), []
    for _ in range(5):
        R = [ridges(undo(a, blur), floor, device) for a in slices]
        left = along(directions(np.concatenate(R)), phi)
        if left is None:
            return None
        tried.append((blur, left / HALF))
        if abs(left / HALF) < 0.03 or (blur == 0 and left < 0):
            break
        blur = min(max(blur + left / HALF, 0.0), LARGEST)
    return min(tried, key=lambda q: abs(q[1]))


def trend(z, b, n):
    """The blur of every slice from what parts of the stack gave: a line if they rise or fall together, else one value."""
    z, b = np.asarray(z, float), np.asarray(b, float)
    if len(b) >= 6 and kendalltau(z, b).pvalue < 0.05:
        slope, start = theilslopes(b, z)[:2]
        return np.clip(start + slope * np.arange(n), b.min(), b.max())
    return np.full(n, np.median(b))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="easyvem.sharpen", description="Undoes blur that is stronger in one direction, in a denoised volume.")
    ap.add_argument("folder", help="result folder of an alignment that was denoised")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="where to compute (default: GPU if there is one)")
    ap.add_argument("--workers", type=int, default=4, help="parallel threads for writing (default 4)")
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

    dev = a.device if a.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        sys.exit("No usable GPU was found. Choose CPU.")
    try:
        r = load(a.folder)[0]
        with open(os.path.join(a.folder, "denoise.json"), encoding="utf-8") as fh:
            made = json.load(fh)
        name = next(f for f in made["volumes"] if os.path.exists(os.path.join(a.folder, f)))
        den, before = read(os.path.join(a.folder, name)), read(os.path.join(a.folder, made["source"]))
        if not os.path.exists(os.path.join(a.folder, made["network"])):
            raise OSError("its network is missing")
    except ValueError as e:
        sys.exit(str(e))
    except (OSError, KeyError, StopIteration) as e:
        sys.exit(f"Sharpening works on the denoised volume, and none was found here. Reduce the noise first. ({type(e).__name__}: {e})")
    n, blank, copies = den.shape[0], set(r["checks"]["blank"]), {}
    for z in r["checks"]["repeated"]:                        # as in the noise reduction
        copies[z] = copies.get(z - 1, z - 1)
    skip = blank | set(copies)
    use = [z for z in range(n) if z not in skip]
    log(f"{name}: {n} slices, on the {'GPU' if dev == 'cuda' else 'CPU'}")

    # 1. how wide thin membranes are by direction, in parts of the stack
    parts = max(1, min(PARTS, len(use) // (2 * EACH)))
    cuts = np.linspace(0, len(use), parts + 1).astype(int)
    zs = [[use[int(i)] for i in np.linspace(c0 + 2, c1 - 3, min(EACH, c1 - c0))] for c0, c1 in zip(cuts[:-1], cuts[1:])]
    slices, step, steps = [], 0, 3 * parts
    for part in zs:
        slices.append([filled(den.read(z))[0] for z in part])
        step += 1
        progress("measure", step, steps)
    mid = slices[parts // 2][len(slices[parts // 2]) // 2]
    floor = 0.12 * float(np.percentile(mid, 99) - np.percentile(mid, 1))
    rows = [np.concatenate([ridges(q, floor, dev) for q in part]) for part in slices]
    was = directions(np.concatenate(rows))
    fit = spread(was)
    if fit is None:
        sys.exit("Too few thin membranes were found to measure the blur by direction. Nothing was written.")
    base, more, phi = fit
    log(f"thin membranes are {np.sqrt(base):.2f} px wide across {(phi + 90) % 180:.0f} degrees and {np.sqrt(base + more):.2f} px across {phi:.0f} degrees "
        f"(0 = X, 90 = Y): {more / HALF:.2f} px^2 more blur")
    if more / HALF < WORTH:
        sys.exit(f"The blur is nearly the same in all directions (difference {more / HALF:.2f} px^2). There is nothing to undo, and nothing was written.")

    # 2. the blur that makes them equally wide, in every part
    found = []
    for k, part in enumerate(slices):
        first = along(directions(rows[k]), phi)
        got = settle(part, floor, phi, dev, first / HALF) if first is not None else None
        if got:
            found.append((float(np.mean(zs[k])), got[0], got[1]))
            log(f"slices {zs[k][0]}-{zs[k][-1]}: {got[0]:.2f} px^2")
        step += 2
        progress("measure", step, steps)
    if not found:
        sys.exit("Too few thin membranes were found to measure the blur by direction. Nothing was written.")
    blur = trend([q[0] for q in found], [q[1] for q in found], n)
    if blur.max() < WORTH:
        sys.exit(f"The blur is nearly the same in all directions (difference {blur.max():.2f} px^2). There is nothing to undo, and nothing was written.")
    log(f"blur to undo: {blur[0]:.2f} px^2 in the first slice, {blur[-1]:.2f} in the last" if blur[0] != blur[-1] else f"blur to undo: {blur[0]:.2f} px^2 in every slice")

    # 3. what that does to the membranes, and to what the noise reduction left behind
    h, w = den.shape[1:]
    undo = Undo((h, w), phi, dev)
    now = directions(np.concatenate([ridges(undo(q, blur[z]), floor, dev) for part, zp in zip(slices, zs) for q, z in zip(part, zp)]))
    del slices
    get = clean.Memory(before, n, skip)
    get.load(lambda stage, done, total: progress("load", done, total))
    net, src = clean.network(a.folder, get, n, skip, dev)
    inside = use[denoise.SIDE + noise.APART:len(use) - denoise.SIDE - noise.APART]
    rest = trusted(net, src, [inside[int(i)] for i in np.linspace(0, len(inside) - 1, min(12, len(inside)))])[1]
    g = torch.fft.fftshift(gain(2 * BINS, 2 * BINS, float(np.median(blur)), phi, dev), 0)[:, :BINS]      # one value per cell of the map
    noise_was, noise_now = (src.unit * float(q.sum()) ** 0.5 for q in (rest, rest * g ** 2))

    def across(t, d, k):
        """Column k of a table by direction, at direction d."""
        t = [q for q in t if np.isfinite(q[k])]
        return float(np.interp(d % 180, [q[0] for q in t] + [t[0][0] + 180], [q[k] for q in t] + [t[0][k]]))

    log(f"membranes across {phi:.0f} degrees: {across(was, phi, 1):.2f} -> {across(now, phi, 1):.2f} px; "
        f"across {(phi + 90) % 180:.0f} degrees: {across(was, phi + 90, 1):.2f} -> {across(now, phi + 90, 1):.2f} px")
    log(f"what the noise reduction left: {noise_was:.2f} -> {noise_now:.2f} gray values")

    stem, files = os.path.join(a.folder, STAGING), []
    shutil.rmtree(stem, ignore_errors=True)
    os.makedirs(stem)
    out = Sharpened(den, net, src, copies, blank, undo, blur)
    for f in made["volumes"]:
        kind = next(k for k in KINDS if f.endswith("_denoised" + k))
        files.append(f.replace("_denoised" + kind, "_sharpened" + kind))
        log("writing " + files[-1])
        KINDS[kind](out, os.path.join(stem, files[-1]), den.voxel_nm, a.workers, progress)
    num = lambda v: None if not np.isfinite(v) else round(float(v), 3)
    table = lambda t: [dict(direction_deg=q[0], width_px=num(q[1]), rim=num(q[2])) for q in t]
    info = dict(easyvem=__version__, source=name, volumes=files, axis_deg=round(phi, 1),
                blur_px2=dict(first=num(blur[0]), last=num(blur[-1]), middle=num(np.median(blur))),
                parts=[dict(slice=round(z), blur_px2=num(b), left_px2=num(e)) for z, b, e in found],
                width_before=table(was), width_after=table(now),
                wide=dict(before=num(across(was, phi, 1)), after=num(across(now, phi, 1))),
                narrow=dict(before=num(across(was, phi + 90, 1)), after=num(across(now, phi + 90, 1))),
                rim=dict(before=num(across(was, phi, 2)), after=num(across(now, phi, 2)), other=num(across(now, phi + 90, 2))),
                noise_before=num(noise_was), noise_after=num(noise_now))
    with open(os.path.join(stem, "sharpen.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    from .__main__ import publish
    publish(stem, a.folder, files + ["sharpen.json"])
    log("done")


if __name__ == "__main__":
    main()
