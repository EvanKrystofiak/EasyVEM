"""Planes through a volume in all three directions, for the viewer.

A side view needs a little of every slice, so the volume is loaded into memory, as 8-bit. One that does not fit is
loaded at a half, a quarter, ... of its resolution; XY planes are then read from the file, in full.
"""
from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np
import psutil

from ..readers import read

TILE = 2048
SHARE, MOST = 0.35, 24e9            # of the free memory, and bytes, that one volume may take


def stamp(path):
    """Changes when the file does."""
    p = os.path.join(path, ".zattrs") if os.path.isdir(path) and os.path.exists(os.path.join(path, ".zattrs")) else path
    return str(os.stat(p).st_mtime_ns)


def gray_range(vol):
    """(black, white) of the 8-bit copy and (low, high) for a good first contrast, in stored gray values."""
    n = vol.shape[0]
    step = max(1, max(vol.shape[1:]) // 512)
    a = np.concatenate([np.asarray(vol.read(z))[::step, ::step].ravel() for z in np.unique(np.linspace(0.02 * n, 0.98 * n - 1, 12).astype(int))])
    a = a[np.isfinite(a) & (a != 0)].astype(float) if vol.dtype.kind == "f" else a[a != 0].astype(float)
    if not a.size:
        a = np.array([0.0, 1.0])
    low, high = np.percentile(a, (0.3, 99.7))
    if vol.dtype == np.uint8:
        return (0.0, 255.0), (float(low), float(max(high, low + 1)))
    black, white = np.percentile(a, (0.01, 99.99))
    room = 0.1 * (white - black) or 1.0
    return (float(black - room), float(white + room)), (float(low), float(high if high > low else low + 1))


def matched(vol, limits, contrast):
    """Limits for a volume whose brightness was changed, under which its own good first contrast falls on the 8-bit values
    that ``contrast`` has under ``limits``: both volumes then look right at one setting of the contrast."""
    low, high = gray_range(vol)[1]
    (l0, l1), (a, b) = limits, contrast
    scale = (b - a) / (l1 - l0) / (high - low)
    lo = low - (a - l0) / (l1 - l0) / scale
    return lo, lo + 1 / scale


class Plane8:
    """Turns stored gray values into 1 to 255; 0 is kept for "not imaged"."""

    def __init__(self, dtype, limits):
        self.plain, self.limits = dtype == np.uint8, limits

    def __call__(self, a):
        a = np.asarray(a)
        if self.plain:
            return a
        lo, hi = self.limits
        f = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=hi, neginf=lo)
        return np.where(f == 0, 0, np.clip(np.rint((f - lo) * (254 / (hi - lo))) + 1, 1, 255)).astype(np.uint8)


def shrink(a, f):
    """Average of f x f pixels; a partial last row or column is filled up with its edge."""
    if f == 1:
        return a
    h, w = a.shape
    ph, pw = -h % f, -w % f
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)), mode="edge")
    return cv2.resize(np.ascontiguousarray(a), (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA)


class Planes:
    def plane(self, axis, i, level, tx, ty):
        """Part (tx, ty) of a plane, each pixel covering bin * 2^level voxels; with that number of voxels."""
        f, t = 1 << level, TILE << level
        a, b = self.whole(axis, int(np.clip(i, 0, self.vol.shape["zyx".index(axis)] - 1)))
        a = a[ty * t:(ty + 1) * t, tx * t:(tx + 1) * t]
        return (shrink(a, f) if a.size else None), b * f


class Loaded(Planes):
    """One volume file, loaded by a thread of its own."""

    def __init__(self, path, limits=None, wait=None, room=None):
        self.path, self.stamp = path, stamp(path)
        self.vol = read(path)
        self.limits, self.contrast = gray_range(self.vol)
        if limits:                                   # the same scale as the volume it is compared with
            self.limits = limits
        self.to8 = Plane8(self.vol.dtype, self.limits)
        n = float(np.prod(self.vol.shape))
        room = min(MOST, SHARE * psutil.virtual_memory().available) if room is None else room
        self.bin = 1
        while n / self.bin ** 3 > room:
            self.bin *= 2
        b = self.bin
        self.data = np.zeros([-(-s // b) for s in self.vol.shape], np.uint8)
        self.done, self.error, self.stop, self.ready = 0, None, False, threading.Event()
        threading.Thread(target=self._load, args=(wait,), daemon=True).start()

    def _load(self, wait):
        try:
            if wait:
                wait.wait()                          # one file after the other: a hard disk is slow at two
            for i in range(len(self.data)):
                if self.stop:
                    return
                self.data[i] = self.layer(self.vol, i)
                self.done = i + 1
        except Exception as e:
            self.error = str(e) or type(e).__name__
        finally:
            self.ready.set()

    def layer(self, vol, j):
        """Layer j of the copy in memory, from ``vol``."""
        if self.bin == 1:
            return self.to8(vol.read(j))
        zs = range(j * self.bin, min((j + 1) * self.bin, vol.shape[0]))
        return np.rint(np.mean([shrink(self.to8(vol.read(z)), self.bin) for z in zs], axis=0, dtype=np.float32)).astype(np.uint8)

    def whole(self, axis, i):
        b, j = self.bin, i // self.bin
        if axis == "z":
            return (self.to8(self.vol.read(i)), 1) if b > 1 or j >= self.done else (self.data[j], 1)
        return (self.data[:, j] if axis == "y" else self.data[:, :, j]), b

    def info(self):
        return dict(stamp=self.stamp, loaded=self.done / len(self.data), bin=self.bin, error=self.error, limits=self.limits)


class Patched(Planes):
    """A volume that differs from a loaded one in a few slices: only those take memory."""

    def __init__(self, base, path, slices):
        self.base, self.path, self.stamp, self.slices = base, path, stamp(path), tuple(slices)
        self.vol, self.layers, self.error = read(path), {}, None
        self.need = sorted({z // base.bin for z in self.slices})
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            for j in self.need:
                self.layers[j] = self.base.layer(self.vol, j)
        except Exception as e:
            self.error = str(e) or type(e).__name__

    def whole(self, axis, i):
        if axis == "z":
            return (self.base.to8(self.vol.read(i)), 1) if i in self.slices else self.base.whole(axis, i)
        a, b = self.base.whole(axis, i)
        a = a.copy()
        for j, p in list(self.layers.items()):
            a[j] = p[i // b] if axis == "y" else p[:, i // b]
        return a, b

    def info(self):
        f = self.base.info()
        return dict(stamp=self.stamp, bin=f["bin"], error=f["error"] or self.error, limits=f["limits"], loaded=min(f["loaded"], len(self.layers) / max(len(self.need), 1) if self.need else 1))


class Viewing:
    """The source and what was made from it, on screen. Only the volumes of one source are in memory at a time."""

    def __init__(self):
        self.files, self.patch, self.lock = {}, None, threading.Lock()

    def open(self, src, out=None, rep=None, slices=(), den=None, sha=None, eve=None, own=False):
        """{"src": Loaded, "out": Loaded or None, "rep": the aligned volume with ``slices`` repaired, or None, "den": the denoised one,
        "sha": the sharpened one, "eve": the one without curtains and charging}; files already open are kept unless they changed.
        ``own``: the brightness of ``eve`` was changed, so it gets a gray scale of its own."""
        with self.lock:
            want = {p: stamp(p) for p in (eve, sha, den, out, src) if p}
            for p, f in list(self.files.items()):
                if want.get(p) != f.stamp:
                    f.stop = True
                    del self.files[p]
            first = self.files.get(src)
            if first is None:
                limits = gray_range(read(src))[0]
            else:
                limits = first.limits
            before = None
            for p in (eve, sha, den, out, src):      # in the order in which they are shown
                if p and p not in self.files:
                    vol = read(p) if p == eve and own else None
                    if vol is not None and vol.dtype != np.uint8:
                        self.files[p] = Loaded(p, matched(vol, limits, first.contrast if first else gray_range(read(src))[1]), before)
                    else:
                        self.files[p] = Loaded(p, limits, before)
                if p:
                    before = self.files[p].ready
            base, p = self.files.get(out), self.patch
            if not base or not rep:
                self.patch = None
            elif not p or p.base is not base or p.path != rep or p.stamp != stamp(rep):
                self.patch = Patched(base, rep, slices)
            return dict(src=self.files[src], out=base, rep=self.patch, den=self.files.get(den), sha=self.files.get(sha), eve=self.files.get(eve))

    def close(self):
        with self.lock:
            for f in self.files.values():
                f.stop = True
            self.files.clear()
            self.patch = None


def middle(path, limits=None, size=900):
    """Small JPEG of the middle slice."""
    vol = read(path)
    lim, (lo, hi) = gray_range(vol)
    a = np.asarray(vol.read(vol.shape[0] // 2)).astype(np.float32)
    f = max(1, max(a.shape) // size)
    a = shrink(np.clip((a - lo) * 255 / (hi - lo), 0, 255), f)
    return cv2.imencode(".jpg", a.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
