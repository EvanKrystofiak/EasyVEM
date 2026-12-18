"""The noise of a volume: how large it is for every gray value and slice, and what neighboring voxels share of it.

In FIB-SEM data with voxels this small, detail finer than about 3 pixels is noise only, so every slice shows its own noise
there. From that the rest follows. Pixel noise is white; interpolation between pixels (in the export and in the alignment)
weakens it at a frequency f by 1 - p sin^2(pi f), with one p along X and one along Y. Atlas 3D also mixes neighboring
frames, so a slice shares noise with the next one, by an amount that changes from pair to pair.

The alignment's own resampling is another matter: it keeps everything up to about 0.33 cycles per pixel and then cuts
steeply, by an amount that depends on how far between two pixels a slice was moved. No p describes that. Fitted to the
finest detail alone, the model misjudged the noise of an aligned cryo stack by 20 to 28% at 0.3 to 0.4 cycles per pixel, and
noise of that size came through the noise reduction. Since the moves are known, that loss is computed (``resampled``), and
with it the model fits the aligned slices as well as the source: within 6% at all frequencies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

FINE = 0.36                         # cycles per pixel; above it there is noise only
APART = 2                           # slices; noise this far apart is independent, and the tissue is nearly the same


def tissue(a):
    """Gray value of the tissue in a slice, from the mean ``a`` of the slices APART before and behind it (..., h, w): free of
    the noise of the slice itself, and sharp. A size of the noise that is read from it tells nothing about that noise."""
    return torch.nn.functional.avg_pool2d(a, 3, 1, 1, count_include_pad=False)
T = 64                              # px; size of the pieces whose spectra are averaged
KEPT = 33                           # frequencies from 0 to 0.5 cycles per px at which the loss by resampling is kept


def resampled(frac):
    """Share of the power that the alignment's resampling keeps at KEPT frequencies from 0 to 0.5 cycles per pixel, for
    pixels that were read ``frac`` px past a pixel of the source (any number of them: their mean)."""
    from .render import TAPS, _lanczos
    w = _lanczos(np.asarray(frac, float).ravel() % 1)
    k = np.arange(1 - TAPS // 2, TAPS // 2 + 1)
    H = (w[:, :, None] * np.exp(-2j * np.pi * k[None, :, None] * np.linspace(0, 0.5, KEPT))).sum(1)
    return (np.abs(H) ** 2).mean(0)


def _at(kept, f):
    """``kept`` (..., KEPT) at the frequencies ``f`` (m,): (..., m)."""
    t = np.abs(f) * (2 * (KEPT - 1))
    i = np.minimum(t.astype(int), KEPT - 2)
    return kept[..., i] * (1 - (t - i)) + kept[..., i + 1] * (t - i)


def high(device="cpu", r=8):
    """Filter (1, 1, size, size) for detail finer than 1 / FINE pixels. Compact, so that it does not ring at sharp edges."""
    n = 256
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None])
    k = np.fft.fftshift(np.fft.ifft2((f >= FINE).astype(float)).real)[n // 2 - r:n // 2 + r + 1, n // 2 - r:n // 2 + r + 1]
    w = np.hanning(2 * r + 3)[1:-1]
    k = k * np.outer(w, w)
    k -= np.outer(w, w) * k.sum() / w.sum() ** 2
    return torch.as_tensor(k, dtype=torch.float32, device=device)[None, None]


def shape(px, py, h, w=None, kx=None, ky=None):
    """Power spectrum (h, w) of the noise, for numbers or arrays (n,) of p; mean 1.
    ``kx``, ``ky``: what a resampling kept along X and Y (``resampled``), (KEPT,) or (n, KEPT)."""
    w = h if w is None else w
    sx, sy = np.sin(np.pi * np.fft.fftfreq(w)) ** 2, np.sin(np.pi * np.fft.fftfreq(h)) ** 2
    px, py = np.asarray(px, float)[..., None, None], np.asarray(py, float)[..., None, None]
    out = (1 - px * sx) * (1 - py * sy[:, None]) / ((1 - px / 2) * (1 - py / 2))
    if kx is not None:
        out = out * _at(np.asarray(kx, float), np.fft.fftfreq(w))[..., None, :] * _at(np.asarray(ky, float), np.fft.fftfreq(h))[..., :, None]
        out = out / out.mean((-2, -1), keepdims=True)
    return out


@dataclass
class Noise:
    gray: np.ndarray                # gray values, and the size of the noise there in a typical slice
    size: np.ndarray
    scale: np.ndarray               # every slice: factor for that size
    px: np.ndarray                  # every slice: loss of fine noise by interpolation along X and Y
    py: np.ndarray
    share: np.ndarray               # every slice: correlation of its noise with that of the next one ...
    dx: np.ndarray                  # ... which shows it moved by (dx, dy) px
    dy: np.ndarray
    tails: float = 0.0              # of the finest detail: 0 for pure noise, more where rare strong values (edges) are in it
    kx: np.ndarray = None           # every slice: what the alignment's resampling kept of the noise along X and Y, (n, KEPT) ...
    ky: np.ndarray = None           # ... or None for slices that were not resampled

    def spectrum(self, zs, h, w):
        """Power spectrum of the noise of slices ``zs``, (len(zs), h, w), each with mean 1."""
        return shape(self.px[zs], self.py[zs], h, w, None if self.kx is None else self.kx[zs], None if self.ky is None else self.ky[zs])

    def sd(self, smooth, z):
        """Size of the noise in slice z where the tissue has the gray values ``smooth`` (tensor, from ``tissue``)."""
        g, s = (torch.as_tensor(q, device=smooth.device, dtype=torch.float32) for q in (self.gray, self.size))
        i = torch.searchsorted(g, smooth.contiguous()).clamp(1, len(g) - 1)
        t = ((smooth - g[i - 1]) / (g[i] - g[i - 1])).clamp(0, 1)
        return (s[i - 1] * (1 - t) + s[i] * t) * float(self.scale[z])

    def white(self, zs, h, w, gen, n=1, device="cpu"):
        """New noise of size 1, (n, len(zs), h, w), like that of the consecutive slices ``zs``. It wraps around at the edges."""
        E = torch.fft.fft2(torch.randn((n, len(zs) + 1, h, w), device=device, generator=gen))
        S = torch.as_tensor(np.sqrt(self.spectrum(zs, h, w)), dtype=torch.float32, device=device)
        fx, fy = torch.fft.fftfreq(w, device=device), torch.fft.fftfreq(h, device=device)[:, None]
        out, a0, common = [], 1.0, None
        for i, z in enumerate(zs):                       # n[i] = a e[i] + b (what is new in n[i - 1], moved)
            b = 0.0 if i == 0 else float(np.clip(self.share[zs[i - 1]] / a0, 0, 0.95))
            a = float(np.sqrt(1 - b * b))
            F = a * E[:, i + 1]
            if b:
                y = zs[i - 1]
                F = F + b * E[:, i] * torch.exp(-2j * np.pi * (fx * float(self.dx[y]) + fy * float(self.dy[y])))
            out.append(F * S[i])
            a0 = a
        return torch.fft.ifft2(torch.stack(out, 1)).real


def _moved(C, W, f):
    """Largest real part of the cross spectrum ``C`` over all small shifts, and the shift. ``W``: its greatest possible size."""
    d = torch.arange(-1.5, 1.51, 0.25, device=C.device)
    use = f > FINE
    k = torch.fft.fftfreq(T, device=C.device)
    e = torch.exp(2j * np.pi * k[None] * d[:, None])
    r = torch.einsum("yv,xu,vu->yx", e, e, torch.where(use, C, 0)).real / W[use].sum()
    i = int(r.argmax())
    return float(r.max()), float(d[i % len(d)]), float(d[i // len(d)])


def measure(get, n, skip=(), device="cpu", progress=lambda *a: None, kept=None):
    """``get(z)``: slice as float32, 0 where not imaged. ``skip``: slices without data of their own.
    ``kept``: what the alignment's resampling kept of the noise of every slice along X and along Y, two arrays (n, KEPT)."""
    use = [z for z in range(n) if z not in skip]
    hp = high(device)
    r = hp.shape[-1] // 2
    conv = torch.nn.functional.conv2d
    held = {}

    def load(i):
        z = use[min(max(i, 0), len(use) - 1)]
        if z not in held:
            held[z] = torch.as_tensor(get(z), device=device)[None, None]
        return held[z]
    top, B = max(float(np.percentile(get(z), 99.9)) for z in use[:: max(1, len(use) // 8)]), 64
    win = torch.as_tensor(np.outer(np.hanning(T + 2)[1:-1], np.hanning(T + 2)[1:-1]), dtype=torch.float32, device=device)
    f = torch.hypot(torch.fft.fftfreq(T, device=device)[:, None], torch.fft.fftfreq(T, device=device)[None])
    ps = np.linspace(0, 0.98, 50)
    sel = (f > FINE).cpu().numpy()
    S = torch.as_tensor(shape(*(q.ravel() for q in np.meshgrid(ps, ps)), T)[:, sel], dtype=torch.float32, device=device)
    H = np.abs(np.fft.fft2(hp[0, 0].cpu().numpy(), (T, T))) ** 2
    C, Q = np.zeros((len(use), B)), np.zeros((len(use), B))
    px, py, share, dx, dy, part = (np.zeros(n) for _ in range(6))
    before = None
    for i, z in enumerate(use):
        a, lo, hi = load(i), load(i - APART if i >= APART else i + APART), load(i + APART if i + APART < len(use) else i - APART)
        for k in [k for k in held if k < use[max(i - APART, 0)]]:
            del held[k]
        ok = torch.nn.functional.max_pool2d(((a <= 0) | (lo <= 0) | (hi <= 0)).float(), 2 * r + 1, 1, r) == 0
        ok[..., :r, :] = ok[..., -r:, :] = ok[..., :r] = ok[..., -r:] = False
        q, s = conv(a, hp, padding=r), tissue((lo + hi) / 2)
        k = (s[ok] * (B / top)).long().clamp(0, B - 1)
        C[i] = torch.bincount(k, minlength=B).double().cpu().numpy()
        Q[i] = torch.bincount(k, q[ok].double() ** 2, minlength=B).cpu().numpy()
        t = a[0, 0].unfold(0, T, T).unfold(1, T, T).reshape(-1, T, T)
        here = (t > 0).all(-1).all(-1)
        F = torch.fft.fft2((t - t.mean((1, 2), keepdim=True)) * win)
        P = (torch.abs(F[here]) ** 2).mean(0)
        Sz = S if kept is None else S * torch.as_tensor(shape(0, 0, T, T, kept[0][z], kept[1][z])[sel], dtype=torch.float32, device=device)
        A = (P[f > FINE] / Sz).mean(1)                       # likelihood of every pair of p, with the best size
        j = int(((A[:, None] * Sz).log() + P[f > FINE] / (A[:, None] * Sz)).sum(1).argmin())
        py[z], px[z] = ps[j // len(ps)], ps[j % len(ps)]
        part[z] = (shape(px[z], py[z], T, T, *((None, None) if kept is None else (kept[0][z], kept[1][z]))) * H).mean()
        if before is not None and before[0] == z - 1:
            both = here & before[2]
            U, V = before[1][both], F[both]
            X, W = (U.conj() * V).mean(0), torch.sqrt((torch.abs(U) ** 2).mean(0) * (torch.abs(V) ** 2).mean(0))
            share[z - 1], dx[z - 1], dy[z - 1] = _moved(X, W, f)
        before = (z, F, here)
        progress("noise", i + 1, len(use))
    share[share < 0.03] = 0                                  # the best of many shifts is never quite zero
    # variance of the fine detail = curve of the gray value x factor of the slice, found in turn
    Q = Q / part[use][:, None]
    v = np.ones(len(use))
    for _ in range(20):
        curve = Q.sum(0) / np.maximum((C * v[:, None]).sum(0), 1)
        v = Q.sum(1) / np.maximum((C * curve).sum(1), 1e-9)
        v /= np.median(v)
    good = C.sum(0) > 1e-4 * C.sum()
    scale = np.ones(n)
    scale[use] = np.sqrt(v)
    out = Noise((np.flatnonzero(good) + 0.5) * top / B, np.sqrt(np.maximum(curve[good], 1e-6)), scale, px, py, share, dx, dy)
    if kept is not None:
        out.kx, out.ky = np.asarray(kept[0], float), np.asarray(kept[1], float)
    # Noise is spread like a bell curve. Edges in the finest detail show as rare strong values: excess kurtosis.
    tails = []
    for i in range(APART, len(use) - APART, max(1, len(use) // 24)):
        a, lo, hi = (load(j) for j in (i, i - APART, i + APART))
        ok = torch.nn.functional.max_pool2d(((a <= 0) | (lo <= 0) | (hi <= 0)).float(), 2 * r + 1, 1, r) == 0
        ok[..., :r, :] = ok[..., -r:, :] = ok[..., :r] = ok[..., -r:] = False
        q = (conv(a, hp, padding=r) / out.sd(tissue((lo + hi) / 2), use[i]))[ok]
        held.clear()
        if len(q) > 1000:
            tails.append(float((q ** 4).mean() / (q ** 2).mean() ** 2) - 3)
    out.tails = float(np.median(tails)) if tails else 0.0
    return out
