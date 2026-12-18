"""Noise reduction that learns from the volume itself, without clean examples.

The noise n of the volume is known (noise.py). With new noise m of the same kind,

    y1 = y + c m     and     y2 = y - m / c

have independent noise and show the same tissue. A small network that sees y1 of a slice and its neighbors and is asked
for y2 cannot learn noise: the best it can do is the most probable tissue. The same pair tells how good any method is
on real data, where the truth is unknown:  mean (f(y1) - y2)^2 - noise in y2  is its squared error.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .noise import APART, tissue

SIDE = 3                            # neighbors used on either side
PATCH, BATCH = 128, 8
C = 0.5


class Net(nn.Module):
    """Small U-Net working on 2 x 2 pixel blocks. Without offsets, so it treats any contrast alike."""

    def __init__(self, side=SIDE, wide=(64, 96, 128)):
        super().__init__()
        a, b, c = wide
        n = 2 * side + 1
        conv = lambda i, o: nn.Conv2d(i, o, 3, padding=1, bias=False, padding_mode="replicate")
        two = lambda i, o: nn.Sequential(conv(i, o), nn.ReLU(True), conv(o, o), nn.ReLU(True))
        self.first, self.d1, self.d2 = two(8 * n, a), two(a, b), two(b, c)
        self.u2, self.u1 = two(c + b, b), two(b + a, a)
        self.last = nn.Sequential(conv(a, a), nn.ReLU(True), conv(a, 4))
        self.down, self.up = nn.AvgPool2d(2), nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.apart, self.side = nn.PixelUnshuffle(2), side
        nn.init.zeros_(self.last[-1].weight)

    def forward(self, y, size):
        """y: (n, slices, h, w) with the slice to clean in the middle; size: its noise, same shape. h and w divisible by 8."""
        x = self.first(self.apart(torch.cat([y, size], 1)))
        p = self.d1(self.down(x))
        q = self.d2(self.down(p))
        p = self.u2(torch.cat([self.up(q), p], 1))
        x = self.u1(torch.cat([self.up(p), x], 1))
        return y[:, self.side] + nn.functional.pixel_shuffle(self.last(x), 2)[:, 0]


class Source:
    """Slices with their noise, in units of the typical noise. ``get(z)`` gives float32, 0 where not imaged."""

    def __init__(self, get, n, noise, skip=(), device="cpu"):
        self.get, self.noise, self.device = get, noise, device
        self.use = [z for z in range(n) if z not in skip]
        self.at = {z: i for i, z in enumerate(self.use)}
        self.unit = float(np.median(noise.size))
        a = np.concatenate([get(z)[::8, ::8].ravel() for z in self.use[:: max(1, len(self.use) // 20)]])
        self.middle = float(np.median(a[a > 0]))

    def zs(self, z, side=SIDE):
        """The slices around z, turned back at the ends of the stack."""
        i, n = self.at[z], len(self.use)
        turn = lambda j: -j if j < 0 else 2 * (n - 1) - j if j >= n else j
        return [self.use[turn(i + d)] for d in range(-side, side + 1)]

    def stack(self, z, boxes=((slice(None), slice(None)),), side=SIDE):
        """(parts, slices, h, w) around slice z, their noise size, and where the middle one was imaged (parts, h, w)."""
        zs = self.zs(z, side)
        part = getattr(self.get, "part", None)
        if part is None or len(boxes) == 1:
            of = {q: self.get(q) for q in set(zs)}
            part = lambda q, b: of[q][b]
        a = torch.as_tensor(np.stack([[part(q, b) for q in zs] for b in boxes]), device=self.device)
        mid, empty = a[:, side].clone(), a <= 0
        y = (torch.where(empty, mid[:, None], a) - self.middle) / self.unit
        return y, self.size(y, zs), mid > 0

    def size(self, y, zs):
        """Size of the noise expected in every slice of ``y``, from the brightness of the slices APART from it."""
        n = y.shape[1]
        near = lambda i: [j for j in (i - APART, i + APART) if 0 <= j < n]
        g = tissue(torch.stack([y[:, near(i)].mean(1) for i in range(n)], 1)) * self.unit + self.middle
        return torch.stack([self.noise.sd(g[:, i], q) for i, q in enumerate(zs)], 1) / self.unit

    def new(self, z, h, w, n, gen):
        """New noise of size 1 for the slices around z, (n, slices, h, w)."""
        zs = self.zs(z)
        if all(b - a == 1 for a, b in zip(zs, zs[1:])):
            return self.noise.white(zs, h, w, gen, n, self.device)
        w1 = {q: self.noise.white([q], h, w, gen, n, self.device)[:, 0] for q in sorted(set(zs))}     # slices repeat or do not touch
        return torch.stack([w1[q] for q in zs], 1)

    def pair(self, z, gen, boxes=((slice(None), slice(None)),), c=C):
        """y1 of all slices and the size of its noise, y2 of the middle slice and the size of its noise, where it was imaged."""
        y, size, ok = self.stack(z, boxes)
        m = self.new(z, *y.shape[2:], len(y), gen) * size
        y1 = y + c * m
        # what the network is told about the noise must come from y1: anything found from y could give the noise of y away
        return y1, self.size(y1, self.zs(z)) * (1 + c * c) ** 0.5, y[:, SIDE] - m[:, SIDE] / c, size[:, SIDE] * (1 + 1 / c / c) ** 0.5, ok


def train(src, steps=12000, zs=None, seed=0, rate=2e-3, log=lambda s: None, progress=lambda *a: None):
    """``zs``: the slices that may be used as answers."""
    zs = src.use if zs is None else zs
    torch.manual_seed(seed)
    gen = torch.Generator(src.device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net().to(src.device)
    mean = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.Adam(net.parameters(), rate, betas=(0.9, 0.99))
    h, w = src.get(src.use[0]).shape
    t0, run = time.time(), 0.0
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = rate * min(1, (i + 1) / 200) * 0.5 * (1 + np.cos(np.pi * i / steps)) + 1e-6
        parts = []
        while len(parts) < 2:                                # two places in the stack, four patches from each
            b = [(slice(y, y + PATCH), slice(x, x + PATCH)) for y, x in zip(rng.integers(0, h - PATCH + 1, BATCH // 2), rng.integers(0, w - PATCH + 1, BATCH // 2))]
            p = src.pair(zs[rng.integers(len(zs))], gen, b)
            if p[4].float().mean() < 0.5:
                continue
            for d in (-1, -2):
                if rng.random() < 0.5:
                    p = [q.flip(d) for q in p]
            if rng.random() < 0.5:
                p = [p[0].flip(1), p[1].flip(1), *p[2:]]
            parts.append(p)
        y1, s1, y2, s2, ok = (torch.cat(q) for q in zip(*parts))
        loss = (((net(y1, s1) - y2) / s2) ** 2 * ok).sum() / ok.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        e = min(0.999, (i + 1) / (i + 10))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                mean[k].lerp_(v, 1 - e)
        if i % 50 == 49:
            run = float(loss) if not run else 0.9 * run + 0.1 * float(loss)
            progress("learn", i + 1, steps)
        if i % 1000 == 999:
            log(f"learned {i + 1} of {steps} steps, {time.time() - t0:.0f} s, misfit {run:.4f}")
    net.load_state_dict(mean)
    return net.eval()


@torch.no_grad()
def clean(net, src, z):
    """Slice z without most of its noise, gray values as in the source, nan where not imaged."""
    y, size, ok = src.stack(z)
    h, w = y.shape[2:]
    grow = lambda a: nn.functional.pad(a, (8, 8 + -w % 8, 8, 8 + -h % 8), mode="replicate")
    f = net(grow(y), grow(size))[0, 8:8 + h, 8:8 + w]
    # Noise does not change the mean of a slice, so it is kept exactly. Judged away from the edge of what was imaged,
    # where the last line is darker than the tissue.
    inner = nn.functional.max_pool2d((~ok).float()[None], 17, 1, 8)[0, 0] == 0
    inner[:8], inner[-8:], inner[:, :8], inner[:, -8:] = False, False, False, False
    if inner.sum() > 1000:
        f = f + (y[0, SIDE] - f)[inner].mean()
    return torch.where(ok[0], f * src.unit + src.middle, torch.nan)
