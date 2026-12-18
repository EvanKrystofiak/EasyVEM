"""Curtains and uneven brightness: both are taken out, tissue stays, and what was not imaged stays empty."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faults
from easyvem import even, render
from easyvem.motion import LineMotion
from easyvem.readers import read

DEV = "cuda" if torch.cuda.is_available() else "cpu"
T = lambda a: torch.as_tensor(np.ascontiguousarray(a, np.float32), device=DEV)
N = lambda t: t.cpu().numpy()
rms = lambda a: float(np.sqrt((a ** 2).mean()))


def folder(root, name, a, voxel=(10, 10, 10)):
    """A result folder that holds ``a`` as an aligned volume."""
    class Same:
        shape, dtype, vol = a.shape, a.dtype, None
        slice = staticmethod(lambda z: a[z])
    out = os.path.join(root, name)
    os.makedirs(out)
    src = os.path.join(root, name + ".mrc")
    render.write_mrc(Same, src, voxel)
    render.write_mrc(Same, os.path.join(out, "s_aligned.mrc"), voxel)
    still = np.zeros((len(a), LineMotion(a.shape[1]).size)).tolist()
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(dict(source=src, volumes=["s_aligned.mrc"], shape=list(a.shape), path=still, trend_path=still, checks=dict(blank=[5], repeated=[])), fh)
    return out


class Even(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.v = v = gaussian_filter(faults.cells(16, 384, 448), (0, 1.3, 1.3)).astype(np.float32)
        n, h, w = v.shape
        rng = np.random.default_rng(5)
        s = np.stack([faults.curtains(h, w, rng, 6.0) for _ in range(n)])
        cls.stripes = s - gaussian_filter1d(s, 48, axis=2)       # curtains proper; what is wider is a matter of brightness
        cls.clouds = faults.clouds(n, h, w, rng, 60.0, 140)
        cls.ok = torch.ones((h, w), dtype=torch.bool, device=DEV)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_curtains_are_found_and_tissue_is_left(self):
        inner = (slice(16, -16), slice(16, -16))
        for z in (2, 9, 14):
            a, s = self.v[z], self.stripes[z]
            got, none = N(even.curtains(T(a + s), self.ok)), N(even.curtains(T(a), self.ok))
            self.assertLess(rms((got - s)[inner]), 0.6 * rms(s[inner]), "most of the curtains is found")
            self.assertLess(rms(none), 0.2 * rms(s), "and little is taken from a slice that has none")
            before, after = even.striped(T(a + s), self.ok), even.striped(T(a + s - got), self.ok)
            self.assertGreater(before, 3)
            self.assertLess(after, 0.4 * before)
            self.assertLess(even.striped(T(a), self.ok), 2.5, "tissue alone is not striped")

    def test_weak_curtains_are_not_made_worse(self):
        a, s = self.v[9], self.stripes[9] / 4
        got = N(even.curtains(T(a + s), self.ok))
        self.assertLess(rms(got - s), rms(s))

    def test_what_was_not_imaged(self):
        a, s = self.v[9], self.stripes[9]
        ok = self.ok.clone()
        ok[:30], ok[:, :40] = False, False
        full, part = N(even.curtains(T(a + s), self.ok)), N(even.curtains(T(a + s) * ok, ok))
        self.assertTrue((part[~N(ok)] == 0).all())
        self.assertLess(rms((part - full)[40:, 60:]), 0.25 * rms(s))
        b = N(even.broad(T(a + self.clouds[9]) * ok, ok, 50.0))
        self.assertTrue((b[~N(ok)] == 0).all())

    def test_broad_brightness_is_followed_to_the_edge(self):
        edge = np.ones(self.v.shape[1:], bool)
        edge[60:-60, 60:-60] = False
        for z in (2, 9, 14):
            a, c = self.v[z], self.clouds[z]
            got = N(even.broad(T(a + c), self.ok, 50.0)) - N(even.broad(T(a), self.ok, 50.0))
            self.assertLess(rms((got - c)[~edge]), 0.2 * rms(c))
            self.assertLess(rms((got - c)[edge]), 0.25 * rms(c), "a cloud does not end at the edge of the frame")

    def test_small_strong_things_do_not_pull_the_brightness_along(self):
        a = np.full((384, 448), 100, np.float32)
        y, x = np.mgrid[0:384, 0:448]
        a[np.hypot(y - 200, x - 220) < 9] = 20                # a droplet
        b = N(even.broad(T(a), self.ok, 50.0))
        self.assertLess(abs(b - 100).max(), 1.0, "no halo around it afterwards")

    def test_the_volume(self):
        n, h, w = self.v.shape
        a = self.v + self.stripes + self.clouds + 60
        a = np.clip(np.rint(a), 1, 255).astype(np.uint8)
        a[:, :, :8] = 0                                       # an edge that was never imaged
        a[5] = 0                                              # a blank slice
        out = folder(self.tmp.name, "both", a)
        before = {f: os.path.getmtime(os.path.join(out, f)) for f in os.listdir(out)}
        even.main([out, "--device", DEV, "--brightness", "even"])
        with open(os.path.join(out, "even.json"), encoding="utf-8") as fh:
            q = json.load(fh)
        self.assertEqual((q["source"], q["volumes"]), ("s_aligned.mrc", ["s_evened.mrc"]))
        self.assertTrue(q["curtains_removed"] and q["brightness_evened"])
        self.assertAlmostEqual(q["broad_px"], even.BROAD_NM / 10, 1)
        self.assertLess(q["striped"]["after"], 0.5 * q["striped"]["before"])
        got = np.stack([read(os.path.join(out, "s_evened.mrc")).read(z) for z in range(n)])
        self.assertTrue((got[:, :, :8] == 0).all() and (got[5] == 0).all(), "what was not imaged stays empty")
        self.assertTrue((got[[z for z in range(n) if z != 5]][:, :, 8:] > 0).all(), "and the rest is never 0")
        flat = self.v - np.stack([N(even.broad(T(self.v[z]), self.ok, 50.0)) for z in range(n)])        # the tissue with its own broad brightness evened
        zs = [z for z in range(n) if z != 5]
        inner = (zs, slice(40, -40), slice(40, -40))
        was, now = a.astype(np.float32)[inner] - self.v[inner], got.astype(np.float32)[inner] - flat[inner]
        was, now = was - was.mean(), now - now.mean()
        print(f"\nwhat is not tissue: {rms(was):.2f} -> {rms(now):.2f} gray values")
        self.assertLess(rms(now), 0.25 * rms(was))
        self.assertLess(abs(float(np.median(got[got > 0])) - q["level"]), 5, "the volume keeps its typical brightness")
        for f, t in before.items():
            self.assertEqual(os.path.getmtime(os.path.join(out, f)), t, f + " stays as it was")
        self.assertFalse(os.path.exists(os.path.join(out, even.STAGING)))

    def test_it_decides_by_what_it_finds(self):
        n = len(self.v)
        tissue = np.clip(np.rint(self.v), 1, 255).astype(np.uint8)
        out = folder(self.tmp.name, "clean", tissue)
        with self.assertRaises(SystemExit) as x:
            even.main([out, "--device", DEV])
        self.assertIn("No curtains were found", str(x.exception))
        self.assertFalse([f for f in os.listdir(out) if "even" in f])
        cloudy = np.clip(np.rint(self.v + self.clouds + 60), 1, 255).astype(np.uint8)
        out = folder(self.tmp.name, "cloudy", cloudy)
        with self.assertRaises(SystemExit):
            even.main([out, "--device", DEV])                # clouds may be tissue: they are evened out on request only
        striped = np.clip(np.rint(self.v + self.stripes), 1, 255).astype(np.uint8)
        out = folder(self.tmp.name, "striped", striped)
        even.main([out, "--device", DEV])
        with open(os.path.join(out, "even.json"), encoding="utf-8") as fh:
            q = json.load(fh)
        self.assertTrue(q["curtains_removed"])
        self.assertFalse(q["brightness_evened"])
        got = np.stack([read(os.path.join(out, "s_evened.mrc")).read(z) for z in range(n)]).astype(np.float32)
        zs = [z for z in range(n) if z != 5]
        self.assertLess(abs(float(got[zs].mean() - striped[zs].mean())), 0.5, "and its brightness is not touched")
        even.main([out, "--device", DEV, "--curtains", "keep", "--brightness", "even"])               # and it does as it is told
        with open(os.path.join(out, "even.json"), encoding="utf-8") as fh:
            q = json.load(fh)
        self.assertEqual((q["curtains_removed"], q["brightness_evened"]), (False, True))

    def test_the_latest_volume_is_used(self):
        a = np.clip(np.rint(self.v + self.stripes), 1, 255).astype(np.uint8)
        out = folder(self.tmp.name, "later", a)
        os.replace(os.path.join(out, "s_aligned.mrc"), os.path.join(out, "s_denoised.mrc"))

        class Same:
            shape, dtype, vol = a.shape, a.dtype, None
            slice = staticmethod(lambda z: np.full(a.shape[1:], 7, np.uint8))
        render.write_mrc(Same, os.path.join(out, "s_aligned.mrc"), (10, 10, 10))
        with open(os.path.join(out, "denoise.json"), "w") as fh:
            json.dump(dict(source="s_aligned.mrc", volumes=["s_denoised.mrc"]), fh)
        even.main([out, "--device", DEV])
        with open(os.path.join(out, "even.json"), encoding="utf-8") as fh:
            q = json.load(fh)
        self.assertEqual((q["source"], q["volumes"]), ("s_denoised.mrc", ["s_evened.mrc"]))


if __name__ == "__main__":
    unittest.main()
