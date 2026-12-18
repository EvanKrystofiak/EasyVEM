import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faults
from easyvem import render
from easyvem.align import align
from easyvem.checks import check
from easyvem.motion import LineMotion
from easyvem.readers import read
from easyvem.trend import agreed, slow


def rms(e):
    return np.sqrt((e ** 2).mean((0, 1)))


class Alignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        v = faults.cells()
        cls.motion = LineMotion(v.shape[1])
        cls.E, cls.bad = faults.motion_faults(len(v), cls.motion, rng)
        cls.still, _ = faults.atlas_like(v, 0 * cls.E, cls.motion, np.random.default_rng(4))
        cls.vol, cls.Eb = faults.atlas_like(v, cls.E, cls.motion, rng)

    def left(self, vol, device):
        r = align(vol, check(vol), device)
        return rms(faults.error(self.motion, r.path, self.Eb)), r

    def test_known_faults_are_undone(self):
        """Tissue that changes shape looks like motion too, and in a test volume this small that is most of the error.
        It is measured without any faults and taken off."""
        before = rms(faults.error(self.motion, np.zeros_like(self.Eb), self.Eb))
        _, r = self.left(faults.Array(self.vol), "cpu")
        _, r0 = self.left(faults.Array(self.still), "cpu")
        e = faults.error(self.motion, r.path, self.Eb) - faults.error(self.motion, r0.path, 0 * self.Eb)
        # Around the 7 px jump one exported slice is a double image of two places, so the typical slice is judged as well
        print("\nbefore", before.round(3), "after", rms(e).round(3), "typical", np.median(np.abs(e), (0, 1)).round(3))
        self.assertLess(rms(e)[1], 0.25 * before[1])
        self.assertLess(np.median(np.abs(e[..., 1])), 0.15)
        self.assertLess(rms(e)[0], 0.1)

    def test_contrast_does_not_matter(self):
        a, _ = self.left(faults.Array(self.vol), "cpu")
        b, _ = self.left(faults.Array(255 - self.vol), "cpu")
        np.testing.assert_allclose(a, b, atol=0.01)

    def test_gpu_equals_cpu(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("no GPU")
        _, a = self.left(faults.Array(self.vol), "cpu")
        _, b = self.left(faults.Array(self.vol), "cuda")
        self.assertLess(np.abs(np.diff(a.path - b.path, axis=0)).max(), 0.02)

    def test_repeated_slices_follow_their_original(self):
        v = np.concatenate([self.vol, self.vol[-1:], self.vol[-1:]])
        f = check(faults.Array(v))
        self.assertEqual(f["repeated"].tolist(), [len(v) - 2, len(v) - 1])
        r = align(faults.Array(v), f, "cpu")
        np.testing.assert_allclose(r.correction[-1], r.correction[-3])


class Parts(unittest.TestCase):
    def test_resampling_is_exact_for_whole_pixels_and_smooth_images(self):
        y, x = np.mgrid[0:90, 0:120].astype(np.float32)
        f = lambda x, y: 100 + 40 * np.sin(x / 7) * np.cos(y / 6)
        s = np.tile([2.0, -3.0], (90, 1))
        np.testing.assert_allclose(render.resample(f(x, y), s)[10:-10, 10:-10], f(x + 2, y - 3)[10:-10, 10:-10], atol=1e-3)
        s = np.stack([np.full(90, 0.37), np.linspace(-2, 2, 90)], -1)
        np.testing.assert_allclose(render.resample(f(x, y), s)[10:-10, 10:-10], f(x + 0.37, y + s[:, 1:])[10:-10, 10:-10], atol=0.1)     # 0.25 % of the contrast
        s[:, 0] = np.linspace(-1, 1, 90)
        np.testing.assert_allclose(render.resample(f(x, y), s)[10:-10, 10:-10], f(x + s[:, :1], y + s[:, 1:])[10:-10, 10:-10], atol=0.1)

    def test_nothing_is_invented_outside_the_source(self):
        v = np.full((3, 40, 50), 0, np.uint8)
        m = LineMotion(40)
        C = np.zeros((3, m.size)); C[1, 1:] = 5
        a = render.Renderer(faults.Array(v), m, C).slice(1)
        self.assertTrue((a[-5:] == 0).all() and (a[:35] == 1).all())     # black tissue stays apart from "not imaged"

    def test_slow_part_ignores_bursts_and_keeps_slopes(self):
        z = np.arange(300.0)
        path = 0.15 * z + 5 * np.sin(z / 90)
        u = path.copy(); u[150:160] += 8; u[-3:] += (4, 9, 20)
        self.assertLess(np.abs(slow(u[:, None])[:, 0] - path).max(), 0.5)

    def test_only_motion_seen_by_both_halves_is_corrected(self):
        rng, n = np.random.default_rng(0), 300
        m = LineMotion(480)
        real, z = np.zeros((n, m.size)), np.arange(n)
        real[:, 1:] = rng.normal(0, 0.7, n)[:, None]
        real[150:156, 1:] += 6
        real[80, 6:] += 2                                           # a jump in the middle of one scan
        tissue = [a * np.sin(z / 12 + p)[:, None] * np.r_[1, np.ones(m.knots)] for a, p in ((1.5, 0), (1.5, 2))]
        noise = lambda: rng.normal(0, 0.1, real.shape)
        a, b = real + tissue[0] + noise(), real + tissue[1] + noise()
        C, _ = agreed((a + b) / 2, a, b)
        e = C - real
        self.assertLess(np.sqrt((e ** 2).mean()), 0.45)
        self.assertLess(np.abs(e[80]).max(), 1.0)                   # the jump is put right, not smoothed over
        nothing, _ = agreed((tissue[0] + tissue[1]) / 2 + noise(), tissue[0] + noise(), -tissue[0] + noise())
        self.assertLess(np.sqrt((nothing ** 2).mean()), 0.1)

    def test_mrc_round_trip(self):
        rng = np.random.default_rng(0)
        for dt in (np.uint8, np.int8, np.int16, np.uint16, np.float32):
            v = (rng.random((5, 30, 41)) * 100 + 1).astype(dt)
            m = LineMotion(30)
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "a.mrc")
                render.write_mrc(render.Renderer(faults.Array(v), m, np.zeros((5, m.size))), p, (10, 10, 9.96))
                r = read(p)
                self.assertEqual(r.shape, v.shape)
                np.testing.assert_allclose(r.voxel_nm, (10, 10, 9.96), rtol=1e-5)
                np.testing.assert_allclose(np.stack([r.read(z) for z in range(5)]), v, atol=1e-4)
                del r


if __name__ == "__main__":
    unittest.main()
