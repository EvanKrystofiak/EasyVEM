"""Volumes with known faults, to measure how well they are undone."""
import numpy as np


class Array:
    """A Volume made from an array."""
    def __new__(cls, a, voxel=(10, 10, 10), name="test"):
        from easyvem.model import Volume
        return Volume(name, "", a.shape, a.dtype, voxel, a.__getitem__)


def cells(n=48, h=288, w=352, seed=0):
    """Blobs with bright rims in a noise-free block: round things of many sizes, and empty space between."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[0:n, 0:h, 0:w].astype(np.float32)
    v = np.full((n, h, w), 100, np.float32)
    for _ in range(90):
        c, r = rng.uniform((-10, 0, 0), (n + 10, h, w)), rng.uniform(8, 34)
        s = rng.uniform(0.7, 1.4, 3)
        d = np.sqrt(((z - c[0]) / s[0]) ** 2 + ((y - c[1]) / s[1]) ** 2 + ((x - c[2]) / s[2]) ** 2)
        v = np.where(d < r, rng.uniform(60, 130), v) + 45 * np.exp(-((d - r) / 1.6) ** 2)
    return v


def motion_faults(n, motion, rng, jitter=(0.22, 0.75), stretch=0.19, jumps=0.1, burst=True):
    """Sizes as measured in the first FIB-SEM volume. Returns the motion and the slices with a jump inside the frame."""
    K = motion.knots
    E = np.zeros((n, motion.size))
    E[:, 0] = rng.normal(0, jitter[0], n)
    E[:, 1:] = rng.normal(0, jitter[1], n)[:, None] + rng.normal(0, stretch, n)[:, None] * np.linspace(-1, 1, K)
    bad = rng.random(n) < jumps
    for z in np.flatnonzero(bad):
        a = rng.integers(1, K - 2)
        E[z, 1 + a:1 + a + rng.integers(2, K)] += rng.choice([-1, 1]) * rng.uniform(0.8, 2)
    if burst and n > 40:                    # as at slice 375 of the liver volume
        a = n // 2
        E[a:a + 8, 1:] += 7 * np.exp(-np.arange(8) / 5)[:, None]
    return E, bad


def warp(a, shift):
    """Sample frame ``a`` at (x + shift[:, 0], y + shift[:, 1]), one shift per line, with the program's own interpolation."""
    from easyvem.render import resample
    return resample(a, shift, fill=None)


def atlas_like(v, E, motion, rng, noise=3.0, step=1.12):
    """Frames with motion ``E`` and fresh noise, then blended along z the way Atlas 3D exports them.

    Returns the 8 bit volume and the motion of each exported slice (the blend of its two sources)."""
    n, h, _ = v.shape
    lines = np.arange(h)
    s = np.stack([warp(v[z], motion.shifts(E[z], lines)) for z in range(n)]) + rng.normal(0, noise, v.shape)
    x = np.arange(0, n - 1 - 1e-6, step)
    i = x.astype(int)
    f = (x - i)[:, None]
    blend = (1 - f[..., None]) * s[i] + f[..., None] * s[i + 1]
    return np.clip(np.rint(blend), 0, 255).astype(np.uint8), (1 - f) * E[i] + f * E[i + 1]


def error(motion, U, E, keep=6, width=10):
    """What is left of the faults after correcting with ``U``: px per slice and line, x and y, fast part only."""
    from scipy.ndimage import gaussian_filter1d
    y = motion.at
    u, e = motion.shifts(U, y), motion.shifts(E, y)
    left = np.empty_like(u)
    for z in range(len(u)):
        at = y + u[z, :, 1]
        left[z] = u[z] + np.stack([np.interp(at, y, e[z, :, c]) for c in (0, 1)], -1)
    left -= gaussian_filter1d(left, width, axis=0)
    return left[keep:-keep]


def curtains(h, w, rng, amp):
    """Stripes that begin somewhere, run down the frame and change slowly on the way, as an ion beam leaves them."""
    s = np.zeros((h, w), np.float32)
    x, y = np.arange(w)[None], np.arange(h)[:, None]
    for _ in range(w // 6):
        c, wide = rng.uniform(0, w), rng.choice([1.2, 2, 3, 5, 8, 14], p=[.25, .25, .2, .15, .1, .05])
        y0 = rng.uniform(-h, h * 0.8) if rng.random() < 0.6 else -1e9
        on = 1 / (1 + np.exp(-(y - y0) / rng.uniform(5, 40) * 4))
        change = 1 + 0.4 * np.cumsum(rng.normal(0, 1, h)).astype(np.float32)[:, None] / np.sqrt(h)
        lean = rng.normal(0, 0.3) * (y / h)                  # a stripe may lean by a fraction of a pixel
        s += rng.standard_t(3) * amp * on * change * np.exp(-0.5 * ((x - c - lean) / wide) ** 2)
    return s


def clouds(n, h, w, rng, amp, size=90):
    """Broad bright and dark areas that follow no tissue, as charging makes them; (n, h, w) with standard deviation ``amp``."""
    from scipy.ndimage import gaussian_filter
    c = gaussian_filter(rng.normal(0, 1, (n, h + 4 * size, w + 4 * size)).astype(np.float32), (2, size, size))[:, 2 * size:-2 * size, 2 * size:-2 * size]
    return c * (amp / c.std())
