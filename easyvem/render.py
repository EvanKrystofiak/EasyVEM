"""Writes the corrected volume. Every pixel is interpolated once, from the source."""
from __future__ import annotations

import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TAPS = 8


def _lanczos(frac, a=TAPS // 2):
    """Weights of the 8 neighbors for positions ``frac`` (0 to 1) past the fourth of them."""
    t = np.asarray(frac, float)[..., None] - np.arange(1 - a, a + 1)
    w = np.sinc(t) * np.sinc(t / a)
    return (w / w.sum(-1, keepdims=True)).astype(np.float32)


def resample(a, shift, fill=0.0):
    """``a`` at (x + shift[y, 0], y + shift[y, 1]). ``fill=None`` repeats the edge where the source has no data."""
    h, w = a.shape
    a = a.astype(np.float32)
    at = np.arange(h) + shift[:, 1]
    i = np.floor(at).astype(int)
    rows = np.clip(i[:, None] + np.arange(1 - TAPS // 2, TAPS // 2 + 1), 0, h - 1)
    k = _lanczos(at - i)
    out = np.zeros_like(a)
    for t in range(TAPS):
        out += a[rows[:, t]] * k[:, t, None]
    sx = shift[:, 0]
    j = np.floor(sx).astype(int)
    if np.ptp(sx) < 1e-9:                                    # the whole frame moves alike
        kx, pad = _lanczos(sx[0] - j[0]), TAPS + abs(int(j[0]))
        p = np.pad(out, ((0, 0), (pad, pad)), mode="edge")
        out = sum(p[:, pad + j[0] + t + 1 - TAPS // 2:][:, :w] * kx[t] for t in range(TAPS))
    else:
        cols = np.clip(np.arange(w)[None, :, None] + j[:, None, None] + np.arange(1 - TAPS // 2, TAPS // 2 + 1), 0, w - 1)
        out = (np.take_along_axis(out[:, :, None], cols.reshape(h, -1)[:, :, None], 1).reshape(h, w, TAPS) * _lanczos(sx - j)[:, None]).sum(-1)
    if fill is not None:
        xs = np.arange(w)[None] + sx[:, None]
        out[(at < -0.5) | (at > h - 0.5)] = fill
        out[(xs < -0.5) | (xs > w - 0.5)] = fill
    return out


class Renderer:
    """Corrected slices. Value 0 means not imaged; real pixels of unsigned images are kept at 1 or more."""

    def __init__(self, vol, motion, correction, face=None, empty=()):
        """``face``: where the cut face is in every slice (face.py); the rest of a frame is not part of the volume.
        ``empty``: slices that are no part of it at all."""
        self.vol, self.lines = vol, np.arange(vol.shape[1])
        self.motion, self.C, self.face, self.empty = motion, correction, face, set(empty)
        self.shape, self.dtype = vol.shape, vol.dtype.newbyteorder("=")

    def slice(self, z):
        if z in self.empty:
            return np.zeros(self.shape[1:], self.dtype)
        a = np.asarray(self.vol.read(z))
        s = self.motion.shifts(self.C[z], self.lines)
        out = resample(a, s, fill=np.nan)
        gone = np.isnan(out)
        if self.face is not None:
            gone |= ~self.face.full(z, a.shape, (float(s[:, 0].mean()), float(s[:, 1].mean())))
        if self.dtype.kind in "ui":
            lo, hi = np.iinfo(self.dtype).min, np.iinfo(self.dtype).max
            out = np.clip(np.rint(np.where(gone, 0, out)), max(lo, 1) if self.dtype.kind == "u" else lo, hi)
        return np.where(gone, 0, out).astype(self.dtype)


def _stream(rend, workers, progress, stage):
    """Slices in order, computed by several threads, only a few held at a time."""
    n, step = rend.shape[0], 4 * workers
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, n, step):
            for z, a in zip(range(i, min(i + step, n)), ex.map(rend.slice, range(i, min(i + step, n)))):
                yield z, a
                progress(stage, z + 1, n)


def write_mrc(rend, path, voxel_nm, workers=4, progress=lambda *a: None):
    nz, ny, nx = rend.shape
    mode = {("u", 1): 0, ("i", 1): 0, ("i", 2): 1, ("u", 2): 6, ("f", 4): 2}.get((rend.dtype.kind, rend.dtype.itemsize))
    if mode is None:
        raise ValueError(f"MRC cannot hold pixels of type {rend.dtype}; use --format zarr or tiff")
    lo, hi, total = np.inf, -np.inf, 0.0
    tmp = path + ".partial"
    with open(tmp, "wb") as fh:
        fh.write(bytes(1024))
        for _, a in _stream(rend, workers, progress, "write"):
            lo, hi, total = min(lo, a.min()), max(hi, a.max()), total + float(a.mean(dtype=float))
            fh.write(np.ascontiguousarray(a).astype(rend.dtype.newbyteorder("<")).tobytes())
        h = bytearray(1024)
        struct.pack_into("<10i", h, 0, nx, ny, nz, mode, 0, 0, 0, nx, ny, nz)
        struct.pack_into("<6f", h, 40, *(n * v * 10 for n, v in zip((nx, ny, nz), voxel_nm)), 90, 90, 90)      # 0 where the size is not known
        struct.pack_into("<3i", h, 64, 1, 2, 3)
        struct.pack_into("<3f", h, 76, lo, hi, total / nz)
        h[152:156] = b"IMOD"                                 # so that the sign flag that follows is understood
        struct.pack_into("<i", h, 156, 1 if rend.dtype.kind == "i" and rend.dtype.itemsize == 1 else 0)
        h[208:212], h[212:216] = b"MAP ", bytes((68, 68, 0, 0))
        text = b"easyvem: aligned, interpolated once from the source"
        struct.pack_into("<i", h, 220, 1)
        h[224:224 + len(text)] = text
        fh.seek(0)
        fh.write(h)
    os.replace(tmp, path)


def write_tiff(rend, path, voxel_nm, workers=4, progress=lambda *a: None):
    import tifffile
    tmp, um = path + ".partial", [v / 1000 for v in voxel_nm]
    meta = dict(axes="ZYX")
    for k, v in zip("XYZ", um):
        if v:
            meta.update({f"PhysicalSize{k}": v, f"PhysicalSize{k}Unit": "µm"})
    res = dict(resolution=(1e4 / um[0], 1e4 / um[1]), resolutionunit="CENTIMETER") if um[0] and um[1] else {}
    with tifffile.TiffWriter(tmp, bigtiff=True, ome=True) as tw:
        tw.write((a for _, a in _stream(rend, workers, progress, "write")), shape=rend.shape, dtype=rend.dtype,
                 photometric="minisblack", metadata=meta, **res)
    os.replace(tmp, path)


def write_zarr(rend, path, voxel_nm, workers=4, progress=lambda *a: None, chunk=128):
    """OME-Zarr 0.4 with zoom levels, each half the size of the one before."""
    import zarr
    from numcodecs import Blosc
    tmp = path + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    root = zarr.open_group(zarr.DirectoryStore(tmp, dimension_separator="/"), mode="w")
    kw = dict(chunks=(chunk,) * 3, dtype=rend.dtype, compressor=Blosc("zstd", clevel=3, shuffle=Blosc.BITSHUFFLE), fill_value=0,
              dimension_separator="/")
    base, buf = root.create_dataset("0", shape=rend.shape, **kw), []
    for z, a in _stream(rend, workers, progress, "write"):
        buf.append(a)
        if len(buf) == chunk or z == rend.shape[0] - 1:
            base[z + 1 - len(buf):z + 1] = np.stack(buf)
            buf = []
    levels = [base]
    while max(levels[-1].shape) > 256:
        src = levels[-1]
        dst = root.create_dataset(str(len(levels)), shape=tuple((s + 1) // 2 for s in src.shape), **kw)
        for z in range(0, dst.shape[0], chunk):
            a = src[2 * z:2 * (z + chunk)].astype(np.float32)
            a = np.pad(a, [(0, s % 2) for s in a.shape], mode="edge")
            a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2] // 2, 2).mean((1, 3, 5))
            dst[z:z + len(a)] = np.rint(a).astype(rend.dtype) if rend.dtype.kind in "ui" else a
        levels.append(dst)
    s = [v / 1000 or 1.0 for v in voxel_nm[::-1]]          # an axis of unknown size gets no unit
    root.attrs["multiscales"] = [dict(version="0.4", name=rend.vol.name, axes=[dict(name=a, type="space", **(dict(unit="micrometer") if v else {})) for a, v in zip("zyx", voxel_nm[::-1])],
        datasets=[dict(path=str(k), coordinateTransformations=[
            dict(type="scale", scale=[v * 2 ** k for v in s]),
            dict(type="translation", translation=[v * (2 ** k - 1) / 2 for v in s])]) for k in range(len(levels))])]
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)
