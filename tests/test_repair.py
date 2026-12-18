"""Taking double slices apart, judged against the known truth."""
import json
import os
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faults
from easyvem import deblend, render, repair
from easyvem.motion import LineMotion
from easyvem.readers import read
from easyvem.ui.volumes import Loaded, Patched

DOUBLE = {12: (0.5, 7.0), 24: (0.3, -5.0), 35: (0.75, 4.5)}      # slice: share of the second image, distance in px


def detail_error(a, b):
    c = (slice(30, -30), slice(30, -30))
    return float(np.sqrt(((deblend.band(np.nan_to_num(a).astype(np.float32)) - deblend.band(b.astype(np.float32)))[c] ** 2).mean()))


class Repair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.dir = cls.tmp.name
        rng = np.random.default_rng(5)
        cls.truth = v = faults.cells()
        n, h, w = v.shape
        a = v.copy()
        for z, (q, d) in DOUBLE.items():                     # centered, as the alignment leaves them
            flat = lambda s: np.stack([np.zeros(h), np.full(h, s)], 1)
            a[z] = (1 - q) * faults.warp(v[z], flat(-q * d)) + q * faults.warp(v[z], flat((1 - q) * d))
        a = np.clip(np.rint(a + rng.normal(0, 3, a.shape)), 1, 255).astype(np.uint8)
        a[40] = a[39]                                        # a repeated slice
        cls.a, m = a, LineMotion(h)

        class Same:
            shape, dtype, vol = a.shape, a.dtype, None
            slice = staticmethod(lambda z: a[z])
        src = os.path.join(cls.dir, "s.mrc")
        render.write_mrc(Same, src, (10, 10, 10))
        cls.out = os.path.join(cls.dir, "out")
        os.makedirs(cls.out)
        render.write_mrc(Same, os.path.join(cls.out, "s_aligned.mrc"), (10, 10, 10))
        render.write_tiff(Same, os.path.join(cls.out, "s_aligned.ome.tif"), (10, 10, 10))
        still = np.zeros((n, m.size)).tolist()
        with open(os.path.join(cls.out, "result.json"), "w") as fh:
            json.dump(dict(source=src, volumes=["s_aligned.mrc", "s_aligned.ome.tif"], shape=[n, h, w], path=still, trend_path=still, checks=dict(blank=[], repeated=[40])), fh)
        repair.main([cls.out])
        with open(os.path.join(cls.out, "repair.json"), encoding="utf-8") as fh:
            cls.info = json.load(fh)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_finds_the_double_slices_and_no_others(self):
        self.assertEqual([s["slice"] for s in self.info["slices"]], list(DOUBLE))
        for s in self.info["slices"]:
            q, d = DOUBLE[s["slice"]]
            same = s["step_px"] * d > 0                      # either image may be called the first
            self.assertAlmostEqual(s["share"] if same else 1 - s["share"], q, delta=0.08)
            self.assertAlmostEqual(abs(s["step_px"]), abs(d), delta=0.6)

    def test_result_is_nearer_the_truth_than_before_and_than_the_neighbors(self):
        r = read(os.path.join(self.out, "s_repaired.mrc"))
        usual = np.mean([detail_error(self.a[z], self.truth[z]) for z in (8, 18, 30)])
        for z in DOUBLE:
            before, after = (detail_error(q, self.truth[z]) for q in (self.a[z], r.read(z)))
            copy = detail_error((self.a[z - 1].astype(float) + self.a[z + 1]) / 2, self.truth[z])
            q, d = DOUBLE[z]                                 # with the exact mix, not the one that was found: no method can do much better
            P, line = (self.a[z - 1].astype(np.float32) + self.a[z + 1]) / 2, np.ones(len(self.a[z]))
            best = detail_error(deblend.solve(self.a[z].astype(np.float32), P, deblend.Mix(q, -q * d * line, (1 - q) * d * line, 0.0, 0, 0), repair.TRUST)[0], self.truth[z])
            print(f"\nslice {z}: {before:.2f} -> {after:.2f}; neighbors {copy:.2f}; exact mix {best:.2f}; a good slice {usual:.2f}", end="")
            self.assertLess(after, 0.6 * before)
            self.assertLess(after, copy)
            self.assertLess(after, 1.1 * best)

    def test_everything_else_is_untouched(self):
        three = [read(os.path.join(self.out, f)) for f in ("s_repaired.mrc", "s_repaired.ome.tif")]
        for z in range(len(self.a)):
            np.testing.assert_array_equal(three[0].read(z), three[1].read(z))
            if z not in DOUBLE:
                np.testing.assert_array_equal(three[0].read(z), self.a[z])
        self.assertEqual(self.info["changed"], list(DOUBLE))
        self.assertFalse(os.path.exists(os.path.join(self.out, repair.STAGING)))

    def test_viewer_shows_the_repaired_slices_in_all_directions(self):
        p = os.path.join(self.out, "s_repaired.mrc")
        want = np.stack([read(p).read(z) for z in range(len(self.a))])
        base = Loaded(os.path.join(self.out, "s_aligned.mrc"))
        base.ready.wait(20)
        f = Patched(base, p, self.info["changed"])
        for _ in range(200):
            if f.info()["loaded"] == 1:
                break
            base.ready.wait()
            time.sleep(0.02)
        for axis, i, w in (("z", 12, want[12]), ("z", 13, want[13]), ("y", 100, want[:, 100]), ("x", 90, want[:, :, 90])):
            np.testing.assert_array_equal(f.plane(axis, i, 0, 0, 0)[0], w)
        np.testing.assert_array_equal(base.plane("y", 100, 0, 0, 0)[0], self.a[:, 100], "the aligned volume is not changed by it")

    def test_refuses_a_folder_without_an_alignment(self):
        with self.assertRaises(SystemExit):
            repair.main([self.dir])


if __name__ == "__main__":
    unittest.main()
