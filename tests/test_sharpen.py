"""Sharpening: blur along one direction is found on the membranes and undone. Needs a few minutes without a GPU."""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faults
from easyvem import clean, render, sharpen
from easyvem.motion import LineMotion
from easyvem.readers import read
from test_clean import known

GPU = torch.cuda.is_available()
DEV = "cuda" if GPU else "cpu"
BLUR = 1.5                          # px^2 along Y: what the microscope adds in this test


def blurred(a, blur, phi):
    """Slice ``a`` with a Gaussian blur of variance ``blur`` along direction ``phi`` (degrees from X towards Y)."""
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None]
    s = fx * np.cos(np.deg2rad(phi)) + fy * np.sin(np.deg2rad(phi))
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * np.pi ** 2 * blur * s ** 2), s=a.shape).astype(np.float32)


def found(slices):
    """(blur, direction) as the program finds them."""
    floor = 0.12 * float(np.percentile(slices[0], 99) - np.percentile(slices[0], 1))
    base, more, phi = sharpen.spread(sharpen.directions(np.concatenate([sharpen.ridges(a, floor, DEV) for a in slices])))
    return sharpen.settle(slices, floor, phi, DEV, more / sharpen.HALF)[0], phi, more / sharpen.HALF


class Sharpen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.dir = cls.tmp.name
        cls.truth = v = gaussian_filter(faults.cells(), (0, 1.3, 1.3))         # as sharp in Y as in X
        cls.soft = soft = gaussian_filter1d(v, BLUR ** 0.5, axis=1)            # what the microscope shows
        n, h, w = v.shape
        model = known(n, np.random.default_rng(2))
        e = model.white(list(range(n)), h, w, torch.Generator().manual_seed(3))[0]
        t = torch.as_tensor(soft)
        a = torch.stack([t[z] + e[z] * model.sd(t[z], z) for z in range(n)]).numpy()
        a = np.clip(np.rint(a), 1, 255).astype(np.uint8)
        a[:, :6] = 0                                         # an edge that was never imaged
        a[30] = a[29]                                        # a repeated slice

        class Same:
            shape, dtype, vol = a.shape, a.dtype, None
            slice = staticmethod(lambda z: a[z])
        src, cls.out = os.path.join(cls.dir, "s.mrc"), os.path.join(cls.dir, "out")
        os.makedirs(cls.out)
        render.write_mrc(Same, src, (10, 10, 10))
        render.write_mrc(Same, os.path.join(cls.out, "s_aligned.mrc"), (10, 10, 10))
        still = np.zeros((n, LineMotion(h).size)).tolist()
        with open(os.path.join(cls.out, "result.json"), "w") as fh:
            json.dump(dict(source=src, volumes=["s_aligned.mrc"], shape=[n, h, w], path=still, trend_path=still, checks=dict(blank=[], repeated=[30])), fh)
        clean.main([cls.out, "--steps", "600" if GPU else "120"])
        cls.den = np.stack([read(os.path.join(cls.out, "s_denoised.mrc")).read(z) for z in range(n)])
        cls.before = {f: os.path.getmtime(os.path.join(cls.out, f)) for f in os.listdir(cls.out)}
        sharpen.main([cls.out])
        with open(os.path.join(cls.out, "sharpen.json"), encoding="utf-8") as fh:
            cls.info = json.load(fh)
        cls.sharp = np.stack([read(os.path.join(cls.out, "s_sharpened.mrc")).read(z) for z in range(n)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_blur_is_found(self):
        some = [self.soft[z] for z in range(4, 44, 5)]
        blur, phi, first = found(some)
        self.assertLess(abs(phi - 90), 8)
        self.assertLess(abs(blur - BLUR), 0.3, "the blur whose removal makes membranes equally wide is the blur that was put in")
        self.assertLess(abs(first - BLUR), 0.6, "and the first guess from their widths is near it")
        self.assertLess(found([self.truth[z] for z in range(4, 44, 5)])[2], sharpen.WORTH, "nothing is found where nothing is")

    def test_any_direction(self):
        for blur, phi in ((1.0, 30), (2.0, 140)):
            got = found([blurred(self.truth[z], blur, phi) for z in range(4, 44, 5)])
            self.assertLess(abs(got[1] - phi), 10, (blur, phi, got))
            self.assertLess(abs(got[0] - blur), 0.35, (blur, phi, got))

    def test_undoing_it_gives_the_truth_back(self):
        undo = sharpen.Undo(self.soft.shape[1:], 90, DEV)
        err = lambda a, z: float(np.sqrt(((a - self.truth[z])[20:-20, 20:-20] ** 2).mean()))
        for z in (10, 25, 40):
            b = undo(self.soft[z], BLUR)
            self.assertLess(err(b, z), 0.4 * err(self.soft[z], z))
            self.assertLess(abs(float(b.mean() - self.soft[z].mean())), 0.02, "the mean of a slice stays")
            worse = undo(self.soft[z], 2 * BLUR)
            self.assertGreater(err(worse, z), 2 * err(b, z), "too much is worse: the right amount matters")

    def test_it_follows_the_stack_only_if_the_parts_agree(self):
        z = np.linspace(50, 950, 8)
        self.assertEqual(len(set(sharpen.trend(z, [1.5, 1.3, 1.7, 1.4, 1.6, 1.3, 1.6, 1.5], 1000).round(3))), 1)
        t = sharpen.trend(z, [1.0, 1.15, 1.1, 1.3, 1.4, 1.45, 1.6, 1.7], 1000)
        self.assertLess(abs(t[50] - 1.0), 0.1)
        self.assertLess(abs(t[950] - 1.7), 0.1)
        self.assertTrue(np.all(np.diff(t) >= 0))

    def test_the_volume(self):
        q = self.info
        self.assertEqual((q["source"], q["volumes"]), ("s_denoised.mrc", ["s_sharpened.mrc"]))
        self.assertLess(abs(q["axis_deg"] - 90), 10)
        self.assertLess(abs(q["blur_px2"]["middle"] - BLUR), 0.5)
        self.assertLess(q["wide"]["after"], q["wide"]["before"] - 0.3)
        self.assertLess(abs(q["wide"]["after"] - q["narrow"]["after"]), 0.5 * abs(q["wide"]["before"] - q["narrow"]["before"]))
        self.assertGreater(q["noise_after"], q["noise_before"], "what is not tissue grows, and that is said")
        self.assertLess(q["noise_after"], 2 * q["noise_before"])
        inner = (slice(None), slice(20, -20), slice(20, -20))
        zs = [z for z in range(4, 44) if z not in (29, 30)]
        err = lambda v: float(np.sqrt(((v[zs].astype(np.float32) - self.truth[zs])[inner] ** 2).mean()))
        self.assertLess(err(self.sharp), 0.9 * err(self.den), "nearer to the tissue as it is than the denoised volume")
        self.assertTrue((self.sharp[:, :6] == 0).all() and (self.sharp[:, 6:] > 0).all(), "what was not imaged stays empty, the rest is never 0")
        np.testing.assert_array_equal(self.sharp[30], self.sharp[29])
        self.assertLess(abs(float(self.sharp[10, 6:].mean()) - float(self.den[10, 6:].mean())), 0.05)
        for f, t in self.before.items():
            self.assertEqual(os.path.getmtime(os.path.join(self.out, f)), t, f + " stays as it was")
        self.assertFalse(os.path.exists(os.path.join(self.out, sharpen.STAGING)))

    def test_nothing_to_undo_and_nothing_to_work_on(self):
        again = os.path.join(self.dir, "again")
        shutil.copytree(self.out, again, ignore=shutil.ignore_patterns("*_sharpened.*", "sharpen.json"))
        t = np.clip(np.rint(self.truth), 1, 255).astype(np.uint8)

        class Even:                                          # a denoised volume that is as sharp in Y as in X
            shape, dtype, vol = t.shape, t.dtype, None
            slice = staticmethod(lambda z: t[z])
        render.write_mrc(Even, os.path.join(again, "s_denoised.mrc"), (10, 10, 10))
        with self.assertRaises(SystemExit) as x:
            sharpen.main([again])
        self.assertIn("nothing to undo", str(x.exception))
        self.assertFalse([f for f in os.listdir(again) if "sharpen" in f])
        os.remove(os.path.join(again, "denoise.json"))
        with self.assertRaises(SystemExit) as x:
            sharpen.main([again])
        self.assertIn("Reduce the noise first", str(x.exception))


if __name__ == "__main__":
    unittest.main()
