"""Measures how far each band of scan lines is displaced between slices.

For slices z and z + k, both already corrected with the present estimate, every band of lines gives a 2 x 2 matrix G
and a vector b: the remaining displacement d minimises d'Gd - 2 d'b. Empty resin gives G = 0, and an edge gives
weight only across its own direction, so neither can pretend to know more than it does.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

BAND = 24


def pick_device(want="auto"):
    if want == "cpu" or not torch.cuda.is_available():
        if want == "cuda":
            raise ValueError("No usable GPU was found. Use --device cpu.")
        return torch.device("cpu")
    return torch.device("cuda")


def _blur(a, s):
    r = max(1, int(3.5 * s + 0.5))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=a.device)
    k = torch.exp(-x * x / 2 / s / s)
    k = k / k.sum()
    b = F.conv2d(F.pad(a[:, None], (r, r, 0, 0), mode="replicate"), k[None, None, None])
    return F.conv2d(F.pad(b, (0, 0, r, r), mode="replicate"), k[None, None, :, None])[:, 0]


class Measurer:
    def __init__(self, vol, slices, motion, device="auto", sigma=1.5, cache=None, progress=lambda *a: None, mask=None):
        """``mask``: (slices, any height, any width), True where a slice counts; for frames that show more than the cut face."""
        self.vol, self.slices, self.motion, self.sigma = vol, np.asarray(slices), motion, sigma
        self.dev = pick_device(device)
        _, self.h, self.w = vol.shape
        self.mask, self._off, self._full = None if mask is None else torch.from_numpy(np.ascontiguousarray(mask)), 0, self.w
        self.n = len(self.slices)
        self.bands = self.h // BAND
        self.lines = (np.arange(self.bands) + 0.5) * BAND - 0.5
        self.P = motion.design(self.lines)
        self._hats = torch.tensor(motion.hats(np.arange(self.h)), dtype=torch.float32, device=self.dev)
        self._grid()
        k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=self.dev)[None, None] / 8
        self._kx, self._ky = k, k.transpose(2, 3)
        self._load(cache, progress)

    def _grid(self):
        self._y, self._x = torch.meshgrid(torch.arange(self.h, dtype=torch.float32, device=self.dev),
                                          torch.arange(self.w, dtype=torch.float32, device=self.dev), indexing="ij")
        room = torch.cuda.mem_get_info()[0] if self.dev.type == "cuda" else 4e9
        self.batch = int(np.clip(0.4 * room / (self.h * self.w * 4 * 38), 1, 8))

    def side(self, which):
        """The same slices seen through the left (0) or right (1) part of the frame only. A gap keeps the two apart, so
        they share scan lines but no tissue."""
        m = copy.copy(self)
        mid, gap = self.w // 2, max(8, self.w // 64)
        m.data = self.data[:, :, :mid - gap] if which == 0 else self.data[:, :, mid + gap:]
        m.w = m.data.shape[2]
        m._off = self._off + (0 if which == 0 else mid + gap)
        m._grid()
        return m

    def _load(self, cache, progress):
        """Band-passed copies of all slices, in memory or, for large volumes, in a working file."""
        shape, size = (self.n, self.h, self.w), 2 * self.n * self.h * self.w
        try:
            import psutil
            room = psutil.virtual_memory().available
        except ImportError:
            room = 8e9
        if size > 0.4 * room:
            if not cache:
                raise MemoryError("The volume does not fit in memory and no working folder was given.")
            os.makedirs(cache, exist_ok=True)
            self.data = np.memmap(os.path.join(cache, "filtered.dat"), np.float16, "w+", shape=shape)
        else:
            self.data = np.empty(shape, np.float16)
        scale, step = None, min(self.batch, 4)
        for i in range(0, self.n, step):
            a = torch.from_numpy(np.stack([self.vol.float(z) for z in self.slices[i:i + step]])).to(self.dev)
            if scale is None:                       # keeps 16 bit data inside the range of half precision
                scale = 30.0 / max(float(a[0].std()), 1e-6)
            small = F.avg_pool2d(a[:, None], 4, ceil_mode=True, count_include_pad=False)[:, 0]
            low = F.interpolate(_blur(small, 25 / 4)[:, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[:, 0]
            self.data[i:i + len(a)] = ((_blur(a, self.sigma) - low) * scale).half().cpu().numpy()
            progress("filter", min(i + step, self.n), self.n)

    def close(self):
        self.data = None

    def _get(self, idx, U):
        a = torch.from_numpy(np.asarray(self.data[idx[0]:idx[-1] + 1])).to(self.dev).float()
        u = torch.tensor(U[idx], dtype=torch.float32, device=self.dev)
        dy = torch.einsum("yk,zk->zy", self._hats, u[:, 1:])
        g = torch.stack([(self._x + u[:, 0, None, None]) * 2 / (self.w - 1) - 1,
                         (self._y + dy[:, :, None]) * 2 / (self.h - 1) - 1], -1)
        inside = (g.abs() <= 1).all(-1)
        if self.mask is not None:
            gm = torch.stack([(self._x + u[:, 0, None, None] + self._off) * 2 / (self._full - 1) - 1, g[..., 1]], -1)
            m = self.mask[idx[0]:idx[-1] + 1].to(self.dev).float()[:, None]
            inside = inside & (F.grid_sample(m, gm, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0] > 0.5)
        return F.grid_sample(a[:, None], g, mode="bicubic", padding_mode="border", align_corners=True)[:, 0], inside

    def _pair(self, idx, k, U, coarse=1):
        A, ia = self._get(idx, U)
        B, ib = self._get(idx + k, U)
        f, w0 = coarse, self.w // coarse
        if f > 1:                                   # smaller images reach further and see a double image as one
            A, B, inside = (F.avg_pool2d(v[:, None], f)[:, 0] for v in (A, B, (ia & ib).float()))
            ia, ib = inside > 0.999, True
        (ax, ay), (bx, by) = self._slope(A), self._slope(B)
        gx, gy = (ax + bx) / 2, (ay + by) / 2
        r = A - B
        t = max(1, 4 // f)
        s = 1.4826 * r[:, ::t, ::t].abs().flatten(1).median(1).values[:, None, None] + 1e-3
        w = (ia & ib) / (1 + (r / (3 * s)) ** 2) / s ** 2
        e = max(1, 4 // f)
        w[:, :e], w[:, -e:], w[:, :, :2 * e], w[:, :, -2 * e:] = 0, 0, 0, 0
        q = torch.stack([w * gx * gx, w * gx * gy, w * gy * gy, w * gx * r, w * gy * r, w * (ax * bx + ay * by)], 1)
        q = q[:, :, :self.bands * BAND // f].reshape(len(idx), 6, self.bands, BAND // f, w0).sum((3, 4))
        # Noise adds to the slopes in G but not to b, so that displacements come out too small. Slopes found in both
        # images alike are free of it; their share of G says by how much.
        real = (q[:, 5] / (q[:, 0] + q[:, 2]).clamp(min=1e-9)).clamp(0.3, 1)
        q[:, 3:5] *= f / real[:, None]              # and f: back to full pixels
        return q[:, :5].cpu().numpy().astype(float)

    def _slope(self, a):
        p = F.pad(a[:, None], (1, 1, 1, 1), mode="replicate")
        return F.conv2d(p, self._kx)[:, 0], F.conv2d(p, self._ky)[:, 0]

    def __call__(self, U, spacings, progress=None, coarse=1):
        """{k: array (pairs, 5, bands)}: Gxx, Gxy, Gyy, bx, by."""
        out, done, total = {}, 0, sum(max(self.n - k, 0) for k in spacings)
        for k in spacings:
            got = []
            for i in range(0, self.n - k, self.batch):
                idx = np.arange(i, min(i + self.batch, self.n - k))
                got.append(self._pair(idx, k, U, coarse))
                done += len(idx)
                if progress:
                    progress(done, total)
            if got:
                out[k] = np.concatenate(got)
        return out

    def rough(self, reach=0.25):
        """Whole-frame jumps between neighbors too large for the fine measurement, from phase correlation of
        frames reduced 4 times. A jump counts only if it makes the two frames clearly more alike."""
        U, f = np.zeros((self.n, self.motion.size)), 4
        def one(i):
            a = torch.from_numpy(np.asarray(self.data[i])).to(self.dev).float()[None, None]
            if self.mask is not None:
                m = F.interpolate(self.mask[i].to(self.dev).float()[None, None], size=(self.h, self._full), mode="nearest")
                a = a * m[..., self._off:self._off + self.w]
            return F.avg_pool2d(a, f)[0, 0].cpu().numpy()
        small = np.stack([one(i) for i in range(self.n)])
        h, w = small.shape[1:]
        win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        step = np.zeros((self.n, 2))

        def alike(a, b, dx, dy):
            y0, y1, x0, x1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
            p, q = a[y0:y1, x0:x1], b[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            return float((p * q).sum() / np.sqrt((p * p).sum() * (q * q).sum() + 1e-9))

        prev = np.fft.rfft2(small[0] * win)
        for i in range(1, self.n):
            cur = np.fft.rfft2(small[i] * win)
            c = cur * np.conj(prev)
            c = np.fft.irfft2(c / (np.abs(c) + 1e-3 * np.abs(c).max()), s=(h, w))
            dy, dx = np.unravel_index(int(np.argmax(c)), c.shape)
            dy, dx = int(dy - h * (dy > h / 2)), int(dx - w * (dx > w / 2))
            if max(abs(dx) / w, abs(dy) / h) < reach and (dx or dy) \
                    and alike(small[i - 1], small[i], dx, dy) > alike(small[i - 1], small[i], 0, 0) + 0.05:
                step[i] = dx * f, dy * f
            prev = cur
        t = np.cumsum(step, 0)
        U[:, 0], U[:, 1:] = t[:, 0], t[:, 1:2]
        return U
