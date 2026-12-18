"""Noise: measured rightly, removed without harm, and judged rightly without the truth. Needs a few minutes without a GPU."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faults
from easyvem import clean, denoise, noise, render
from easyvem.motion import LineMotion
from easyvem.readers import read

GPU = torch.cuda.is_available()
DEV = "cuda" if GPU else "cpu"


def known(n, rng):
    """Noise as Atlas 3D and the alignment leave it: another size, sharing and interpolation in every slice."""
    return noise.Noise(np.array([40.0, 150.0]), np.array([3.0, 5.0]), rng.uniform(0.8, 1.3, n), rng.uniform(0.2, 0.9, n), rng.uniform(0.2, 0.9, n),
                       rng.uniform(0.0, 0.45, n), np.zeros(n), np.zeros(n))


class Clean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.dir = cls.tmp.name
        cls.truth = v = gaussian_filter(faults.cells(), (0, 1.3, 1.3))         # a microscope shows no edges sharper than this
        n, h, w = v.shape
        cls.n = n
        cls.model = known(n, np.random.default_rng(2))
        e = cls.model.white(list(range(n)), h, w, torch.Generator().manual_seed(3))[0]
        t = torch.as_tensor(v)
        a = torch.stack([t[z] + e[z] * cls.model.sd(t[z], z) for z in range(n)]).numpy()
        a = np.clip(np.rint(a), 1, 255).astype(np.uint8)
        a[:, :6] = 0                                         # an edge that was never imaged
        a[30] = a[29]                                        # a repeated slice
        cls.a = a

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
        with open(os.path.join(cls.out, "denoise.json"), encoding="utf-8") as fh:
            cls.info = json.load(fh)
        cls.clean = np.stack([read(os.path.join(cls.out, "s_denoised.mrc")).read(z) for z in range(n)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_noise_is_measured(self):
        m = noise.measure(lambda z: self.a[z].astype(np.float32), self.n, {30}, DEV)
        z = [q for q in range(self.n) if q not in (29, 30)]
        for g in (70.0, 100.0, 130.0):
            got, want = (np.array([float(q.sd(torch.tensor([g]), k)) for k in z]) for q in (m, self.model))
            self.assertLess(abs(np.mean(got / want) - 1), 0.08, g)
            self.assertLess(np.std(got / want), 0.08, g)
        self.assertLess(np.abs(m.px - self.model.px)[z].mean(), 0.12)
        self.assertLess(np.abs(m.py - self.model.py)[z].mean(), 0.12)
        self.assertLess(np.abs(m.share - self.model.share)[[q for q in z if q + 1 in z]].mean(), 0.08)

    def test_detail_as_fine_as_pixels_is_noticed(self):
        """Then noise cannot be told from tissue this way, and nothing is written."""
        sharp = np.clip(faults.cells(24) + np.random.default_rng(0).normal(0, 3, (24, 288, 352)), 1, 255).astype(np.float32)
        a, b = noise.measure(lambda z: sharp[z], 24, (), DEV).tails, noise.measure(lambda z: self.a[z].astype(np.float32), self.n, {30}, DEV).tails
        print(f"\ntails of the finest detail: {a:.2f} with sharp edges, {b:.2f} without")
        self.assertGreater(a, 2 * clean.SHARP)
        self.assertLess(abs(b), 0.4 * clean.SHARP)

    def test_new_noise_is_as_asked(self):
        zs = [5, 6, 7]
        e = self.model.white(zs, 128, 128, torch.Generator().manual_seed(0), 40)
        self.assertLess(float(abs(e.std((0, 2, 3)) - 1).max()), 0.02)
        for i in (0, 1):
            f = torch.fft.fft2(e)
            both = float((f[:, i] * f[:, i + 1].conj()).real.sum() / torch.sqrt((abs(f[:, i]) ** 2).sum() * (abs(f[:, i + 1]) ** 2).sum()))
            self.assertAlmostEqual(both, self.model.share[zs[i]], delta=0.04)
        self.assertLess(abs(float((e[:, 0] * e[:, 2]).mean())), 0.02)

    def test_nearer_to_the_truth_and_detail_stays(self):
        c = (slice(16, -8), slice(8, -8))
        zs = [z for z in range(3, self.n - 3) if z != 30]
        rms = lambda a: float(np.sqrt(np.mean([((a[z].astype(float) - self.truth[z])[c] ** 2).mean() for z in zs])))
        before, after = rms(self.a), rms(self.clean)
        print(f"\nerror {before:.2f} -> {after:.2f} gray; judged without the truth: {self.info['error_after']:.2f}; detail kept {[k['kept'] for k in self.info['detail_kept']]}; fine noise left {self.info['fine_noise_left']['all']}")
        self.assertLess(after, (0.4 if GPU else 0.6) * before)
        self.assertAlmostEqual(self.info["noise_before"], before, delta=0.1 * before)
        # the judge looks at slightly noisier images than the ones that are cleaned in the end
        self.assertLess(abs(self.info["error_after"] - after), 0.35 * after)
        kept = [k["kept"] for k in self.info["detail_kept"] if k["kept"] is not None]
        self.assertGreater(kept[0], 0.95)
        self.assertLess(max(kept), 1.05, "more than all: noise would be passing as detail")
        # the same from the truth
        h, w = self.truth.shape[1:]
        win, f = np.outer(np.hanning(h), np.hanning(w)), np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None])
        K = T = 0
        for z in zs:
            A, B = (np.fft.fft2((q[z] - self.truth[z].mean()) * win) for q in (self.clean.astype(float), self.truth))
            K, T = K + (A * B.conj()).real, T + abs(B) ** 2
        for k in self.info["detail_kept"]:
            if k["kept"] is not None:
                m = (f >= 1 / k["period_px"][1]) & (f < 1 / k["period_px"][0])
                self.assertAlmostEqual(k["kept"], K[m].sum() / T[m].sum(), delta=0.05, msg=str(k))
        self.assertLess(max(q["left"] for q in self.info["fine_noise_left"]["by_gray"]), 0.1)

    def test_faint_lines(self):
        """Lines drawn into the slices: the more there is of one, the more of it stays, and little shows in the slice next to it."""
        one, three = self.info["faint_lines"]
        print(f"\nfaint lines {one} {three}")
        self.assertEqual((one["strength"], three["strength"]), (1, 3))
        self.assertGreater(one["tissue_area"], 0.5)
        for q in (one, three):
            self.assertGreater(q["three"], q["alone"])
            self.assertLess(abs(q["ghost"]), 0.5 * q["alone"])
        self.assertGreater(three["three"], 0.6)              # the network has had a short lesson only, on tissue without lines
        self.assertGreater(three["alone"], one["alone"] - 0.05)
        self.assertTrue(os.path.exists(os.path.join(self.out, "denoise.pt")))

    def test_edges_and_repeats(self):
        for z in (0, 20, self.n - 1):                        # the mean of a slice stays; whole gray values cost a little
            self.assertAlmostEqual(self.clean[z, 8:-8, 14:-8].mean(), self.a[z, 8:-8, 14:-8].mean(), delta=0.03)
        self.assertTrue((self.clean[:, :6] == 0).all())
        self.assertTrue((self.clean[:, 6:] > 0).all())
        np.testing.assert_array_equal(self.clean[30], self.clean[29])
        self.assertFalse(os.path.exists(os.path.join(self.out, clean.STAGING)))

    def test_parts_of_a_large_volume(self):
        """What does not fit in memory is read when needed, with the same values."""
        v = read(os.path.join(self.out, "s_aligned.mrc"))
        m = clean.Memory(v, self.n, {30}, share=1e-9)
        m.load()
        for z in (0, 17, self.n - 1):
            np.testing.assert_array_equal(m(z), self.a[z])


class Moved(unittest.TestCase):
    def test_noise_of_slices_that_the_alignment_moved(self):
        """Resampling keeps the noise up to about 0.33 cycles per pixel and cuts it steeply beyond, by an amount that depends
        on the move. Fitted to the finest detail alone, the model then misjudges the noise of all coarser detail."""
        n, h, w, rng = 10, 256, 256, np.random.default_rng(7)
        z = list(range(n))
        model = noise.Noise(np.array([40.0, 150.0]), np.array([4.0, 4.0]), np.ones(n), np.full(n, 0.5), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
        e = model.white(z, h, w, torch.Generator().manual_seed(5))[0].numpy()
        move = rng.uniform(0.25, 0.75, (n, 2))                  # px in x and y, far from whole pixels
        a = np.stack([render.resample(100 + 4 * e[k], np.tile(move[k], (h, 1)), fill=None) for k in z])
        kept = np.stack([noise.resampled(m[0]) for m in move]), np.stack([noise.resampled(m[1]) for m in move])
        self.assertLess(abs(kept[0][:, :20] - 1).max(), 0.06, "hardly anything is lost up to 0.3 cycles per pixel")
        np.testing.assert_allclose(kept[0][:, -1], np.cos(np.pi * move[:, 0]) ** 2, atol=0.02, err_msg="and at the finest detail what a move by that much must lose")
        f = np.fft.fftfreq(64)
        mid = (np.abs(f)[:, None] < 0.3) & (np.abs(f)[None] < 0.3) & (np.hypot(f[:, None], f[None]) > 0.05)
        t = a[:, 32:224, 32:224].reshape(n, 3, 64, 3, 64).transpose(0, 1, 3, 2, 4).reshape(n, 9, 64, 64)
        P = (np.abs(np.fft.fft2(t - t.mean((2, 3), keepdims=True))) ** 2).mean(1) / 64 ** 2      # what the slices really hold
        off = {}
        for name, k in (("blind", None), ("told", kept)):
            m = noise.measure(lambda q: a[q].astype(np.float32), n, (), DEV, kept=k)
            S = m.spectrum(z, 64, 64) * np.array([float(m.sd(torch.tensor([100.0]), q)) ** 2 for q in z])[:, None, None]
            off[name] = np.array([P[q][mid].mean() / S[q][mid].mean() for q in z])
            if k is not None:
                self.assertLess(np.abs(m.px - 0.5).mean(), 0.12)
                self.assertLess(m.py.mean(), 0.12)
        print("\nnoise of coarser detail, real / model: blind", off["blind"].round(2), "told", off["told"].round(2))
        self.assertLess(np.abs(off["told"] - 1).max(), 0.08)
        self.assertGreater(np.abs(off["blind"] - 1).mean(), 2 * np.abs(off["told"] - 1).mean(), "without the moves the model is off")


if __name__ == "__main__":
    unittest.main()
