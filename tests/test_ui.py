"""The EasyVEM window's server: opening folders, planes in all directions, aligning, and refusing strangers."""
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import faults
from easyvem import STAGING, render
from easyvem.motion import LineMotion
from easyvem.readers import discover, read
from easyvem.ui.server import App, serve
from easyvem.ui.volumes import Loaded, Viewing, gray_range


class Stack:
    """Anything with slices, as the writers want it."""

    def __init__(self, a, name="stack"):
        self.a, self.shape, self.dtype, self.vol = a, a.shape, a.dtype, faults.Array(a, name=name)

    def slice(self, z):
        return self.a[z]


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = self.tmp.name
        self.a = np.random.default_rng(0).integers(1, 4000, (13, 40, 57), np.uint16)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_output_type_reads_back_and_can_be_replaced_while_open(self):
        for write, name in ((render.write_mrc, "a.mrc"), (render.write_tiff, "b.ome.tif"), (render.write_zarr, "c.ome.zarr")):
            p = os.path.join(self.dir, name)
            write(Stack(self.a), p, (8.0, 8.0, 25.0))
            v = read(p)
            self.assertEqual((v.shape, v.name), (self.a.shape, name[0]))
            np.testing.assert_allclose(v.voxel_nm, (8, 8, 25), rtol=1e-4, err_msg=name)
            for z in (0, 7, 12, -1):
                np.testing.assert_array_equal(v.read(z), self.a[z], err_msg=name)
            os.replace(p, p + ".old")                        # Windows refuses this while a file is held open
            write(Stack(self.a), p, (0.0, 0.0, 0.0))
            self.assertEqual(tuple(read(p).voxel_nm), (0, 0, 0), "a size that is not known stays so: " + name)

    def test_search_finds_volumes_only(self):
        render.write_mrc(Stack(self.a), os.path.join(self.dir, "volume.mrc"), (8, 8, 8))
        os.makedirs(os.path.join(self.dir, "slices"))
        for z in range(12):
            tifffile.imwrite(os.path.join(self.dir, "slices", f"s_{z}.tif"), self.a[z])
        render.write_mrc(Stack(self.a), os.path.join(self.dir, "tilts.mrc"), (8, 8, 8))
        open(os.path.join(self.dir, "tilts.mrc.mdoc"), "w").close()
        tifffile.imwrite(os.path.join(self.dir, "picture.tif"), self.a[0])
        os.makedirs(os.path.join(self.dir, "done"))
        render.write_mrc(Stack(self.a), os.path.join(self.dir, "done", "x_aligned.mrc"), (8, 8, 8))
        open(os.path.join(self.dir, "done", "result.json"), "w").close()
        found, cut = discover(self.dir)
        self.assertEqual(([os.path.basename(p) for p in found], cut), (["slices", "volume.mrc"], False))

    def test_planes_in_every_direction(self):
        a = np.random.default_rng(1).integers(1, 255, (30, 41, 52), np.uint8)
        p = os.path.join(self.dir, "v.mrc")
        render.write_mrc(Stack(a), p, (8, 8, 8))
        f = Loaded(p)
        f.ready.wait(20)
        for axis, i, want in (("z", 11, a[11]), ("y", 7, a[:, 7]), ("x", 50, a[:, :, 50])):
            got, per = f.plane(axis, i, 0, 0, 0)
            self.assertEqual(per, 1)
            np.testing.assert_array_equal(got, want)
        got, per = f.plane("y", 7, 1, 0, 0)
        self.assertEqual((got.shape, per), ((15, 26), 2))
        self.assertAlmostEqual(float(got[3, 4]), a[6:8, 7, 8:10].mean(), delta=0.6)
        self.assertIsNone(f.plane("z", 0, 0, 5, 0)[0])
        # too large for memory: side views at lower resolution, XY still in full
        g = Loaded(p, room=a.size / 4)
        g.ready.wait(20)
        self.assertEqual((g.bin, g.data.shape), (2, (15, 21, 26)))
        np.testing.assert_array_equal(g.plane("z", 11, 0, 0, 0)[0], a[11])
        got, per = g.plane("x", 50, 0, 0, 0)
        self.assertEqual((got.shape, per), ((15, 21), 2))
        self.assertAlmostEqual(float(got[2, 3]), a[4:6, 6:8, 50:52].mean(), delta=1.1)

    def test_16_bit_is_shown_on_one_scale_and_zero_stays_empty(self):
        a = self.a.copy()
        a[:, :5] = 0
        p = os.path.join(self.dir, "v.mrc")
        render.write_mrc(Stack(a), p, (8, 8, 8))
        f = Loaded(p)
        f.ready.wait(20)
        self.assertTrue((f.data[:, :5] == 0).all() and (f.data[:, 5:] > 0).all())
        lo, hi = f.limits
        back = lo + (f.data[:, 5:].astype(float) - 1) * (hi - lo) / 254
        self.assertLess(np.abs(back - a[:, 5:]).max(), 0.51 * (hi - lo) / 254 + 1e-6)


    def test_a_volume_whose_brightness_was_evened_gets_a_scale_of_its_own(self):
        """Charging spreads the gray values of a source far wider than the tissue. Without the clouds the tissue would fill a
        few of the 255 steps on the source's scale; on its own scale it fills them as the source fills its own."""
        rng = np.random.default_rng(1)
        clouds = 30000 + 9000 * gaussian_filter(rng.normal(0, 1, (13, 40, 57)), 4) / gaussian_filter(rng.normal(0, 1, (13, 40, 57)), 4).std()
        tissue = rng.normal(0, 300, (13, 40, 57))
        src, eve = (os.path.join(self.dir, f) for f in ("s.mrc", "e.mrc"))
        render.write_mrc(Stack(np.clip(clouds + tissue, 1, 65535).astype(np.uint16)), src, (8, 8, 8))
        render.write_mrc(Stack(np.clip(30000 + tissue, 1, 65535).astype(np.uint16)), eve, (8, 8, 8))
        v = Viewing()
        try:
            f = v.open(src, eve=eve, own=True)
            for k in ("src", "eve"):
                f[k].ready.wait(20)
            a, b = f["src"], f["eve"]
            self.assertNotEqual(a.limits, b.limits)
            to8 = lambda q, x: (x - q.limits[0]) * 254 / (q.limits[1] - q.limits[0]) + 1
            want, got = [to8(a, x) for x in a.contrast], [to8(b, x) for x in gray_range(read(eve))[1]]
            np.testing.assert_allclose(got, want, atol=0.5, err_msg="one setting of the contrast suits both")
            self.assertGreater(b.data.std(), 10 * np.rint(to8(a, 30000 + tissue)).std(), "and the tissue fills many more gray steps")
        finally:
            v.close()
        v = Viewing()
        try:
            same = v.open(src, eve=eve, own=False)
            self.assertEqual(same["eve"].limits, same["src"].limits, "a volume whose brightness was kept shares the source's scale")
        finally:
            v.close()


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = cls.tmp.name
        rng = np.random.default_rng(3)
        v = gaussian_filter(faults.cells(), (0, 1.8, 1.3))   # no edges sharper than a microscope shows, and softer along Y
        os.environ["EASYVEM_DENOISE_STEPS"] = "150"          # the window asks for the full length
        m = LineMotion(v.shape[1])
        E, _ = faults.motion_faults(len(v), m, rng)
        cls.a = np.clip(np.stack([faults.warp(s, m.shifts(e, np.arange(v.shape[1]))) for s, e in zip(v, E)]) + rng.normal(0, 3, v.shape), 1, 255).astype(np.uint8)
        os.makedirs(os.path.join(cls.root, "data"))
        render.write_mrc(Stack(cls.a), os.path.join(cls.root, "data", "block.mrc"), (10, 10, 10))
        cls.app = App(os.path.join(cls.root, "config", "settings.json"))
        cls.app.settings["output"] = os.path.join(cls.root, "out")
        cls.server = serve(cls.app, 0)
        cls.port = cls.server.server_port
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.app.viewing.close()
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def ask(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        h = {"X-EasyVEM": "1"} if method == "POST" else {}
        h.update(headers or {})
        c.request(method, path, None if body is None else json.dumps(body), h)
        r = c.getresponse()
        data = r.read()
        self.size = r.getheader("X-Size")
        c.close()
        return r.status, json.loads(data) if r.getheader("Content-Type") == "application/json" else data

    def wait(self, volume, *states):
        for _ in range(6000):
            j = next(j for j in self.ask("GET", "/api/state")[1]["jobs"] if j["volume"] == volume)
            if j["state"] in states:
                return j
            self.assertIn(j["state"], ("waiting", "running"), j["log"])
            time.sleep(0.1)
        self.fail("timed out")

    def planes(self, i):
        for _ in range(300):
            code, p = self.ask("GET", "/api/planes?id=" + i)
            self.assertEqual(code, 200, p)
            if all(f is None or f["loaded"] == 1 for f in (p["src"], p["out"], p["den"])):
                return p
            time.sleep(0.05)
        self.fail("not loaded")

    def plane(self, i, v, stamp, axis, at):
        code, b = self.ask("GET", f"/api/plane?id={i}&v={v}&stamp={stamp}&axis={axis}&i={at}&k=0&tx=0&ty=0")
        self.assertEqual(code, 200)
        w, h, _ = map(int, self.size.split(","))
        return np.frombuffer(b, np.uint8).reshape(h, w)

    def test_1_refuses_strangers(self):
        self.assertEqual(self.ask("GET", "/api/state", headers={"Host": "example.com"})[0], 403)
        self.assertEqual(self.ask("GET", "/api/state", headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.ask("POST", "/api/cancel", {}, {"X-EasyVEM": "0"})[0], 403)
        for p in ("/../server.py", "/..%5cserver.py", "//server.py", "/C:/Windows/win.ini"):
            self.assertEqual(self.ask("GET", p)[0], 404, p)

    def test_2_open_look_and_mistakes(self):
        self.assertEqual(self.ask("POST", "/api/open", {"folder": os.path.join(self.root, "nowhere")})[0], 400)
        code, s = self.ask("POST", "/api/open", {"folder": os.path.join(self.root, "data")})
        self.assertEqual((code, len(s["volumes"]), s["volumes"][0]["done"]), (200, 1, False))
        i = s["volumes"][0]["id"]
        p = self.planes(i)                                   # the viewer also works before anything is aligned
        self.assertIsNone(p["out"])
        np.testing.assert_array_equal(self.plane(i, "src", p["src"]["stamp"], "x", 100), self.a[:, :, 100])
        self.assertEqual(self.ask("GET", f"/api/plane?id={i}&v=src&stamp=old&axis=x&i=0&k=0&tx=0&ty=0")[0], 404)
        self.assertEqual(self.ask("GET", "/api/preview?id=" + i)[1][:2], b"\xff\xd8")
        for bad in (dict(ids=[], output=self.root), dict(ids=[i], output="relative"), dict(ids=[i], output=self.root, options=dict(formats=[])),
                    dict(ids=[i], output=self.root, options=dict(formats=["exe"])), dict(ids=[i], output=self.root, options=dict(voxel=["8", "", ""])),
                    dict(ids=[i], output=self.root, options=dict(workers=0))):
            code, r = self.ask("POST", "/api/align", bad)
            self.assertEqual(code, 400, bad)
            self.assertTrue(r["error"])

    def test_3_cancel_align_and_align_again_while_looking(self):
        _, s = self.ask("POST", "/api/open", {"folder": os.path.join(self.root, "data")})
        i, out = s["volumes"][0]["id"], os.path.join(self.root, "out")
        go = dict(ids=[i], output=out)
        self.assertEqual(self.ask("POST", "/api/align", go)[0], 200)
        j = self.wait(i, "running")
        self.ask("POST", "/api/cancel", {"job": j["id"]})
        self.wait(i, "cancelled")
        for _ in range(100):
            if not os.path.exists(os.path.join(out, "block")):
                break
            time.sleep(0.1)
        self.assertFalse(os.path.exists(os.path.join(out, "block")), "a cancelled job leaves nothing behind")

        self.ask("POST", "/api/align", dict(go, options=dict(formats=["mrc", "tiff", "zarr"], voxel=["8", "8", "20"])))
        j = self.wait(i, "done")
        self.assertEqual(j["percent"], 100)
        _, d = self.ask("GET", "/api/volume?id=" + i)
        r = d["result"]
        self.assertEqual((d["aligned"], len(r["shift_y"]), len(r["within"])), ("block_aligned.mrc", len(self.a), len(self.a)))
        self.assertLess(r["left_out"]["2"]["lines"]["frame_y"], 0.5 * r["left_out"]["2"]["source"]["frame_y"])
        self.assertTrue(all(0 <= a <= b < len(self.a) for p in r["places"] for a, b in p["slices"]))
        self.assertEqual(self.ask("GET", "/report?id=" + i)[0], 200)
        base = os.path.join(out, "block", "block_aligned")
        three = [read(base + e) for e in (".mrc", ".ome.tif", ".ome.zarr")]
        for v in three:
            np.testing.assert_array_equal(v.read(20), three[0].read(20))
            np.testing.assert_allclose(v.voxel_nm, (8, 8, 20), rtol=1e-4)

        first = self.planes(i)
        want = np.stack([three[0].read(z)[:, 100] for z in range(len(self.a))])
        np.testing.assert_array_equal(self.plane(i, "out", first["out"]["stamp"], "x", 100), want)

        # double slices: a job of its own, and a third volume to look at
        self.assertIsNone(d["repair"])
        self.assertIsNone(first["rep"])
        self.assertEqual(self.ask("POST", "/api/repair", {"id": "nothing"})[0], 400)
        self.assertEqual(self.ask("POST", "/api/repair", {"id": i})[0], 200)
        j = self.wait(i, "done")
        self.assertEqual((j["kind"], j["percent"]), ("repair", 100))
        _, d = self.ask("GET", "/api/volume?id=" + i)
        p = self.planes(i)
        self.assertEqual(p["out"]["stamp"], first["out"]["stamp"], "the aligned volume stays")
        rep = [read(os.path.join(out, "block", f)) for f in d["repair"]["volumes"]]
        self.assertEqual(len(rep), 3)
        want = np.stack([rep[0].read(z)[:, 100] for z in range(len(self.a))])
        np.testing.assert_array_equal(self.plane(i, "rep", p["rep"]["stamp"], "x", 100), want)

        # noise: one more job and one more volume, made from the repaired one
        self.assertIsNone(d["denoise"])
        self.assertIsNone(p["den"])
        self.assertEqual(self.ask("POST", "/api/denoise", {"id": "nothing"})[0], 400)
        self.assertEqual(self.ask("POST", "/api/sharpen", {"id": i})[0], 400, "sharpening works on the denoised volume")
        self.assertEqual(self.ask("POST", "/api/denoise", {"id": i})[0], 200)
        j = self.wait(i, "done")
        self.assertEqual((j["kind"], j["percent"]), ("denoise", 100))
        _, d = self.ask("GET", "/api/volume?id=" + i)
        q = d["denoise"]
        self.assertEqual((q["source"].split(".")[0], q["old"], len(q["volumes"])), ("block_repaired", False, 3))
        self.assertLess(q["error_after"], 0.8 * q["noise_before"])           # a short lesson; test_clean looks closer
        self.assertTrue(all(f in [o["name"] for o in d["outputs"]] for f in q["volumes"]))
        p2 = self.planes(i)
        self.assertEqual((p2["out"]["stamp"], p2["rep"]["stamp"]), (p["out"]["stamp"], p["rep"]["stamp"]), "the other volumes stay")
        den = read(os.path.join(out, "block", "block_denoised.mrc"))
        want = np.stack([den.read(z)[:, 100] for z in range(len(self.a))])
        np.testing.assert_array_equal(self.plane(i, "den", p2["den"]["stamp"], "x", 100), want)

        # sharpness: one more job and one more volume, made from the denoised one
        self.assertIsNone(d["sharpen"])
        self.assertIsNone(p2["sha"])
        self.assertEqual(self.ask("POST", "/api/sharpen", {"id": i})[0], 200)
        j = self.wait(i, "done")
        self.assertEqual((j["kind"], j["percent"]), ("sharpen", 100))
        _, d = self.ask("GET", "/api/volume?id=" + i)
        q = d["sharpen"]
        self.assertEqual((q["source"].split(".")[0], q["old"], len(q["volumes"])), ("block_denoised", False, 3))
        self.assertLess(abs(q["axis_deg"] - 90), 15)
        self.assertLess(q["wide"]["after"], q["wide"]["before"] - 0.2)         # test_sharpen looks closer
        self.assertTrue(all(f in [o["name"] for o in d["outputs"]] for f in q["volumes"]))
        p3 = self.planes(i)
        self.assertEqual(p3["den"]["stamp"], p2["den"]["stamp"], "the other volumes stay")
        sha = read(os.path.join(out, "block", "block_sharpened.mrc"))
        want = np.stack([sha.read(z)[:, 100] for z in range(len(self.a))])
        np.testing.assert_array_equal(self.plane(i, "sha", p3["sha"]["stamp"], "x", 100), want)
        self.assertFalse(np.array_equal(want, np.stack([den.read(z)[:, 100] for z in range(len(self.a))])))

        # curtains and charging: one more job and one more volume, made from the latest one
        self.assertIsNone(d["even"])
        self.assertIsNone(p3["eve"])
        self.assertEqual(self.ask("POST", "/api/even", {"id": i, "curtains": "sideways"})[0], 400)
        self.assertEqual(self.ask("POST", "/api/even", {"id": i, "brightness": "auto"})[0], 400, "the program cannot tell charging from tissue, and does not offer to")
        self.assertEqual(self.ask("POST", "/api/even", {"id": i})[0], 200)
        j = self.wait(i, "failed")                           # this block has neither, and the program says so
        self.assertIn("No curtains were found", j["error"])
        self.assertIsNone(self.ask("GET", "/api/volume?id=" + i)[1]["even"])
        self.assertEqual(self.ask("POST", "/api/even", {"id": i, "curtains": "remove", "brightness": "even"})[0], 200)
        j = self.wait(i, "done")
        self.assertEqual((j["kind"], j["percent"]), ("even", 100))
        _, d = self.ask("GET", "/api/volume?id=" + i)
        q = d["even"]
        self.assertEqual((q["source"].split(".")[0], q["old"], len(q["volumes"])), ("block_sharpened", False, 3))
        self.assertTrue(q["curtains_removed"] and q["brightness_evened"])
        self.assertTrue(all(f in [o["name"] for o in d["outputs"]] for f in q["volumes"]))
        p4 = self.planes(i)
        self.assertEqual(p4["sha"]["stamp"], p3["sha"]["stamp"], "the other volumes stay")
        eve = read(os.path.join(out, "block", "block_evened.mrc"))
        want = np.stack([eve.read(z)[:, 100] for z in range(len(self.a))])
        np.testing.assert_array_equal(self.plane(i, "eve", p4["eve"]["stamp"], "x", 100), want)
        time.sleep(1.1)                                      # file times count whole seconds
        self.ask("POST", "/api/repair", {"id": i})
        self.wait(i, "done")
        self.assertTrue(self.ask("GET", "/api/volume?id=" + i)[1]["denoise"]["old"], "a newer repair is not in the denoised volume")

        self.ask("POST", "/api/align", go)                   # again, with the earlier result still on screen
        while self.ask("GET", "/api/state")[1]["jobs"][0]["state"] in ("waiting", "running"):
            self.ask("GET", "/api/planes?id=" + i)
            time.sleep(0.2)
        j = self.wait(i, "done")
        self.assertFalse(os.path.exists(os.path.join(out, "block", STAGING)))
        self.assertNotEqual(self.planes(i)["out"]["stamp"], first["out"]["stamp"])
        self.assertIsNone(self.planes(i)["rep"], "a repair goes with the alignment it was made from")
        self.assertIsNone(self.planes(i)["den"])
        self.assertIsNone(self.planes(i)["sha"])
        self.assertIsNone(self.planes(i)["eve"])
        self.assertFalse([f for f in os.listdir(os.path.join(out, "block")) if "repair" in f or "denois" in f or "sharpen" in f or "even" in f])


if __name__ == "__main__":
    unittest.main()
