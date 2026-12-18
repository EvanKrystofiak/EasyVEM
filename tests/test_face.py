"""A stack that shows more than the cut face: trench walls and the surface above it slide through the frame."""
import os
import sys
import unittest

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faults
from easyvem import face, render
from easyvem.align import align
from easyvem.checks import check
from easyvem.readers import tiffs
from easyvem.validate import fast

RATE = 1.8                          # px per slice down the frame: how fast everything but the face slides
LEFT, RIGHT, TOP = 72, 440, 64      # the face
UNCUT = 6                           # frames at the start that were taken before the first slice was cut


def moved(a, dx, dy):
    """``a`` with its content moved by (dx, dy)."""
    return cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def trench(n=46, h=384, w=512, seed=0, shadow=10):
    """(frames, jitter): tissue on a face that holds still, walls and surface that slide, and a beam that jitters.
    ``shadow``: px of dark trench at both sides of the face, as a face that stands free has them."""
    rng = np.random.default_rng(seed)
    tissue = gaussian_filter(faults.cells(n, h, w, seed), (0, 1.3, 1.3)).astype(np.float32)
    tall = int(h + RATE * n + 40)
    wall = (150 + 900 * gaussian_filter(rng.normal(0, 1, (tall, w)), 2.5)).astype(np.float32)        # strong contrast, as walls have
    jitter = rng.normal(0, 0.6, (n, 2))
    jitter[:UNCUT] = 0
    frames = np.empty((n, h, w), np.float32)
    for z in range(n):
        slid = moved(wall, 0, RATE * z)[-h:]
        t = tissue[max(z, UNCUT)]
        if z < UNCUT:                                        # the face as it was before the first cut, sliding with the rest
            t = moved(t, 0, -RATE * (UNCUT - z))
        slid[TOP:, LEFT - shadow:RIGHT + shadow] = 12
        slid[TOP:, LEFT:RIGHT] = t[TOP:, LEFT:RIGHT]
        frames[z] = moved(slid, *jitter[z]) + rng.normal(0, 4, (h, w))
    return np.clip(np.rint(frames), 1, 255).astype(np.uint8), jitter


class CutFace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.jitter = trench()
        cls.vol = faults.Array(cls.frames)
        cls.truth = np.zeros(cls.frames.shape[1:], bool)
        cls.truth[TOP:, LEFT:RIGHT] = True
        cls.res = align(cls.vol, check(cls.vol), "cpu")

    def test_the_face_is_found(self):
        f = face.find(self.vol, np.arange(len(self.frames)))
        self.assertIsNotNone(f)
        self.assertLess(abs(abs(f.rate[1]) - RATE), 0.2, "a first estimate, good enough to tell what slides")
        self.assertLess(abs(f.rate[0]), 0.1)
        for z in (UNCUT + 2, 20, 40):
            m = f.full(z, self.truth.shape)
            both, either = (m & self.truth).sum(), (m | self.truth).sum()
            self.assertGreater(both / either, 0.93, f"slice {z}")
            self.assertLess((m & ~self.truth).sum() / self.truth.sum(), 0.02, "hardly anything outside the face is taken for face")
        self.assertGreater((f.mask[2] & f.mask[UNCUT + 2]).sum() / (f.mask[2] | f.mask[UNCUT + 2]).sum(), 0.97, "frames that say nothing take the outline of those that do")

    def test_without_a_dark_trench_the_slide_alone_draws_the_sides(self):
        frames, _ = trench(shadow=0)
        f = face.find(faults.Array(frames), np.arange(len(frames)))
        for z in (UNCUT + 2, 20, 40):
            m = f.full(z, self.truth.shape)
            self.assertGreater((m & self.truth).sum() / (m | self.truth).sum(), 0.75, f"slice {z}")
            self.assertLess((m & ~self.truth).sum() / self.truth.sum(), 0.03)

    def test_a_volume_that_is_all_face_has_none(self):
        v = gaussian_filter(faults.cells(40), (0, 1.3, 1.3))
        v = np.clip(v + np.random.default_rng(1).normal(0, 4, v.shape), 1, 255).astype(np.uint8)
        self.assertIsNone(face.find(faults.Array(v), np.arange(len(v))))

    def test_jitter_is_taken_from_the_face(self):
        r = self.res
        self.assertIsNotNone(r.face)
        z = slice(UNCUT + 1, None)
        got = np.stack([r.correction[z, 0], r.correction[z, 1:].mean(1)], 1)
        want = self.jitter[z]
        e = fast(got) - fast(want)
        print("\njitter", np.sqrt((fast(want) ** 2).mean(0)).round(3), "left", np.sqrt((e ** 2).mean(0)).round(3))
        self.assertLess(np.sqrt((e ** 2).mean(0)).max(), 0.15)
        slow = got - fast(got)
        self.assertLess(np.ptp(slow, 0).max(), 1.0, "the slide of the walls does not leak into the path of the face")

    def test_frames_before_the_first_cut_are_left_out(self):
        self.assertEqual(self.res.uncut, UNCUT)
        self.assertEqual(face.uncut(np.array([0, 1.8, 3.7, 5.4, 7.3, 7.2, 7.4, 7.1]), 1.8), 4)
        self.assertEqual(face.uncut(np.array([0, 0.2, -0.1, 0.3, 0.1]), 1.8), 0)
        self.assertEqual(face.uncut(np.array([0, 1.8, 1.9, 2.0, 1.8]), 1.8), 0, "one step is a jump, not a slide")

    def test_only_the_face_is_written(self):
        r = self.res
        out = render.Renderer(self.vol, r.motion, r.correction, r.face, range(r.uncut))
        self.assertFalse(out.slice(2).any())
        a = out.slice(20)
        self.assertTrue((a[:TOP - 8] == 0).all() and (a[:, :LEFT - 8] == 0).all() and (a[:, RIGHT + 8:] == 0).all())
        self.assertGreater((a[TOP + 8:, LEFT + 8:RIGHT - 8] > 0).mean(), 0.99)


class ZeissHeader(unittest.TestCase):
    def test_voxels_of_a_cross_section_that_the_beam_followed(self):
        head = lambda y: dict(ap_image_pixel_size=("Image Pixel Size", 8.141, "nm"), ap_fib_sem_angle=("FIB-SEM Angle", 54.0, "°"),
                              ap_beam_offset_y=("Beam Offset Y", y, "nm"), dp_tilt_correction=("Tilt Corrn.", False))
        (x, y, z), note = tiffs._zeiss(head(0.0), head(14.7 * 247), 248)
        self.assertAlmostEqual(x, 8.141)
        self.assertAlmostEqual(y, 8.141 / np.sin(np.radians(54)), 3)
        self.assertAlmostEqual(z, 25.0, 1)
        self.assertIn("54", note)
        (x, y, z), _ = tiffs._zeiss(dict(head(0.0), dp_tilt_correction=("Tilt Corrn.", True)), head(14.7 * 247), 248)
        self.assertAlmostEqual(y, 8.141)
        (x, y, z), _ = tiffs._zeiss(head(3.0), head(3.0), 248)             # a beam that did not follow anything
        self.assertEqual((y, z), (8.141, 0.0))
        self.assertIsNone(tiffs._zeiss(None, None, 10))
        self.assertAlmostEqual(tiffs._number(dict(k=("K", 2.5, "µm")), "k"), 2500.0)


if __name__ == "__main__":
    unittest.main()
