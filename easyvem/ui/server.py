"""Local web server behind the EasyVEM window. Listens on this computer only (127.0.0.1). Adapted from EasyStitch."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import string
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .. import __version__
from ..readers import discover, read
from .jobs import ROOT, Queue
from .volumes import TILE, Viewing, middle, stamp

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CONFIG = os.path.join(ROOT, "config", "settings.json")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg"}
DEFAULTS = dict(folder=None, output=os.path.join(os.path.dirname(ROOT), "output"),
                options=dict(formats=["mrc"], trend="keep", device="auto", workers=4))
KINDS = {"mrc": "_aligned.mrc", "tiff": "_aligned.ome.tif", "zarr": "_aligned.ome.zarr"}
IDLE_SECONDS = 300


class UserError(Exception):
    """A problem to show to the person as it is."""


def clean_options(o):
    o = dict(DEFAULTS["options"], **(o or {}))
    try:
        out = dict(formats=[k for k in KINDS if k in list(o["formats"])], trend=o["trend"], device=o["device"], workers=int(o["workers"]))
        voxel = o.get("voxel")
        if voxel and any(v not in (None, "") for v in voxel):
            voxel = [float(v) for v in voxel]
            if len(voxel) != 3 or not all(0 < v < 1e6 for v in voxel):
                raise ValueError
            out["voxel"] = voxel
    except (TypeError, ValueError):
        raise UserError("Threads must be a number, and the voxel size three numbers above 0, or all three empty.")
    if not out["formats"]:
        raise UserError("Choose at least one file type.")
    if out["trend"] not in ("keep", "remove") or out["device"] not in ("auto", "cuda", "cpu"):
        raise UserError("Unknown option.")
    if not 1 <= out["workers"] <= (os.cpu_count() or 4):
        raise UserError(f"Threads must be between 1 and {os.cpu_count() or 4}.")
    return out


def full_path(text, what):
    p = str(text or "").strip().strip('"')
    if not os.path.isabs(p):
        raise UserError(f"Choose a full path for the {what}, such as E:\\Results.")
    return os.path.normpath(p)


class App:
    def __init__(self, config=CONFIG):
        self.config, self.lock = config, threading.RLock()
        self.settings = json.loads(json.dumps(DEFAULTS))
        try:
            with open(config, encoding="utf-8") as fh:
                saved = json.load(fh)
            self.settings.update({k: saved[k] for k in DEFAULTS if k in saved})
            self.settings["options"] = clean_options(self.settings["options"])
        except (OSError, ValueError, UserError):
            pass
        self.queue, self.viewing = Queue(), Viewing()
        self.entries, self.cut, self.quiet, self._results = {}, False, 0, {}
        if self.settings["folder"] and os.path.isdir(self.settings["folder"]):
            self.scan(self.settings["folder"])

    def save(self):
        os.makedirs(os.path.dirname(self.config), exist_ok=True)
        with open(self.config + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(self.settings, fh, indent=1)
        os.replace(self.config + ".tmp", self.config)

    # ---------------------------------------------------------------- volumes
    def scan(self, folder):
        paths, cut = discover(folder)
        entries = {}
        for p in paths:
            e = dict(path=p, volume=None, error=None, name=os.path.splitext(os.path.basename(p))[0])
            try:
                e["volume"] = read(p)
                e["name"] = e["volume"].name
            except Exception as x:
                e["error"] = str(x) or type(x).__name__
            entries[hashlib.sha1(os.path.normcase(p).encode()).hexdigest()[:12]] = e
        with self.lock:
            self.entries, self.cut = entries, cut

    def open(self, body):
        folder = str(body.get("folder") or "").strip().strip('"')
        if os.path.isfile(folder):
            folder = os.path.dirname(folder)
        if not os.path.isabs(folder) or not os.path.isdir(folder):
            raise UserError(f"This folder was not found: {folder}")
        folder = os.path.normpath(folder)
        self.scan(folder)
        with self.lock:
            self.settings["folder"] = folder
            self.save()
        return self.state({})

    def entry(self, q):
        e = self.entries.get(q.get("id"))
        if e is None:
            raise UserError("That volume is no longer open.")
        return e

    def out(self, e):
        return os.path.join(self.settings["output"], e["name"])

    def result(self, e):
        """(numbers of the finished alignment, path of the aligned volume); None where there is none for this source."""
        folder = self.out(e)
        path = os.path.join(folder, "result.json")
        if e["volume"] is None:
            return None, None
        try:
            key = stamp(path)
            if self._results.get(path, (None,))[0] != key:
                with open(path, encoding="utf-8") as fh:
                    self._results[path] = key, json.load(fh)
            r = self._results[path][1]
            if os.path.normcase(r["source"]) != os.path.normcase(os.path.abspath(e["path"])) or list(r["shape"]) != list(e["volume"].shape):
                return None, None
        except (OSError, ValueError, KeyError):
            return None, None
        files = [f for f in (e["name"] + k for k in KINDS.values()) if f in r.get("volumes", [f])]     # fastest to read first; not those of an earlier run
        return r, next((p for p in (os.path.join(folder, f) for f in files) if os.path.exists(p)), None)

    def repaired(self, e):
        """(what was repaired, path of the repaired volume) or (None, None)."""
        folder = self.out(e)
        if not self.result(e)[1]:
            return None, None
        try:
            with open(os.path.join(folder, "repair.json"), encoding="utf-8") as fh:
                r = json.load(fh)
            files = [p for p in (os.path.join(folder, e["name"] + k.replace("_aligned", "_repaired")) for k in KINDS.values()) if os.path.basename(p) in r["volumes"] and os.path.exists(p)]
            return (r, files[0]) if files and isinstance(r["changed"], list) else (None, None)
        except (OSError, ValueError, KeyError):
            return None, None

    def cleaned(self, e):
        """(numbers of the noise reduction, path of the denoised volume) or (None, None)."""
        folder = self.out(e)
        if not self.result(e)[1]:
            return None, None
        try:
            with open(os.path.join(folder, "denoise.json"), encoding="utf-8") as fh:
                r = json.load(fh)
            p = next(p for p in (os.path.join(folder, e["name"] + k.replace("_aligned", "_denoised")) for k in KINDS.values()) if os.path.basename(p) in r["volumes"] and os.path.exists(p))
            now = self.repaired(e)[1] or self.result(e)[1]
            return dict(r, old=int(stamp(now)) > int(stamp(p))), p
        except (OSError, ValueError, KeyError, StopIteration):
            return None, None

    def sharpened(self, e):
        """(numbers of the sharpening, path of the sharpened volume) or (None, None)."""
        folder, den = self.out(e), self.cleaned(e)[1]
        if not den:
            return None, None
        try:
            with open(os.path.join(folder, "sharpen.json"), encoding="utf-8") as fh:
                r = json.load(fh)
            p = next(p for p in (os.path.join(folder, e["name"] + k.replace("_aligned", "_sharpened")) for k in KINDS.values()) if os.path.basename(p) in r["volumes"] and os.path.exists(p))
            return dict(r, old=int(stamp(den)) > int(stamp(p))), p
        except (OSError, ValueError, KeyError, StopIteration):
            return None, None

    def evened(self, e):
        """(numbers of the removal of curtains and charging, path of that volume) or (None, None)."""
        folder = self.out(e)
        if not self.result(e)[1]:
            return None, None
        try:
            with open(os.path.join(folder, "even.json"), encoding="utf-8") as fh:
                r = json.load(fh)
            p = next(p for p in (os.path.join(folder, e["name"] + k.replace("_aligned", "_evened")) for k in KINDS.values()) if os.path.basename(p) in r["volumes"] and os.path.exists(p))
            now = self.sharpened(e)[1] or self.cleaned(e)[1] or self.repaired(e)[1] or self.result(e)[1]       # what it would be made from today
            stage = lambda f: os.path.basename(f)[len(e["name"]):].split(".")[0]                  # _denoised, whatever the file type
            return dict(r, old=stage(now) != stage(r["source"]) or int(stamp(now)) > int(stamp(p))), p
        except (OSError, ValueError, KeyError, StopIteration):
            return None, None

    def state(self, q):
        def when(p):
            try:
                return stamp(p)
            except OSError:                                  # a job is replacing the file just now
                return ""
        items = []
        for i, e in list(self.entries.items()):
            v, (r, img), rep = e["volume"], self.result(e), [p for p in (self.repaired(e)[1], self.cleaned(e)[1], self.sharpened(e)[1], self.evened(e)[1]) if p]
            items.append(dict(id=i, name=e["name"], error=e["error"], path=e["path"], shape=v.shape if v else None, done=bool(r), viewable=bool(img),
                              stamp=when(img) + "".join(map(when, rep)) if img else when(os.path.join(self.out(e), "result.json")) if r else None,
                              raw=int(v.shape[0] * v.shape[1] * v.shape[2] * v.dtype.itemsize) if v else 0,
                              voxel=v.voxel_nm if v else None))
        out = self.settings["output"]
        probe = out
        while probe and not os.path.isdir(probe) and os.path.dirname(probe) != probe:
            probe = os.path.dirname(probe)
        try:
            free = shutil.disk_usage(probe).free
        except OSError:
            free = None
        return dict(version=__version__, folder=self.settings["folder"], output=out, options=self.settings["options"], cut=self.cut,
                    volumes=items, jobs=self.queue.to_list(), free=free, cores=os.cpu_count() or 4)

    def volume(self, q):
        e = self.entry(q)
        v, out = e["volume"], self.out(e)
        if v is None:
            raise UserError(e["error"])
        r, img = self.result(e)
        fixed, quiet, sharp, even = self.repaired(e)[0], self.cleaned(e)[0], self.sharpened(e)[0], self.evened(e)[0]
        d = dict(id=q["id"], name=v.name, path=e["path"], source=v.source, shape=v.shape, voxel_nm=v.voxel_nm, dtype=str(v.dtype.newbyteorder("=")),
                 output=out, result=None, aligned=os.path.basename(img) if img else None, outputs=[], repair=fixed, denoise=quiet, sharpen=sharp, even=even)
        if r:
            full, slow = r["path"], r["trend_path"]
            y = [[b - c for b, c in zip(p[1:], s[1:])] for p, s in zip(full, slow)]
            d["result"] = {k: r.get(k) for k in ("left_out", "agreement", "flags", "trend", "places", "checks", "face")}
            d["result"]["shift_x"] = [round(p[0] - s[0], 3) for p, s in zip(full, slow)]
            d["result"]["shift_y"] = [round(sum(v) / len(v), 3) for v in y]
            d["result"]["within"] = [round(max(v) - min(v), 3) for v in y]
            d["result"]["largest"] = round(max(max(max(abs(u) for u in v) for v in y), max(abs(u) for u in d["result"]["shift_x"])), 2)
            d["outputs"] = [dict(name=f, bytes=_size(os.path.join(out, f))) for f in
                            [v.name + k for k in KINDS.values()] + (fixed["volumes"] if fixed else []) + (quiet["volumes"] if quiet else []) + (sharp["volumes"] if sharp else []) + (even["volumes"] if even else []) + ["report.html", "motion.csv", "result.json"] if os.path.exists(os.path.join(out, f))]
            d["report"] = os.path.exists(os.path.join(out, "report.html"))
        return d

    # ---------------------------------------------------------------- planes
    def pair(self, q):
        e = self.entry(q)
        if e["volume"] is None:
            raise UserError(e["error"])
        try:
            fixed, rep = self.repaired(e)
            even, eve = self.evened(e)
            return self.viewing.open(e["path"], self.result(e)[1], rep, fixed["changed"] if fixed else (), self.cleaned(e)[1], self.sharpened(e)[1], eve, bool(even and even["brightness_evened"]))
        except OSError as x:
            raise UserError(f"The volume could not be opened: {x}")

    def planes(self, q):
        p = self.pair(q)
        s = p["src"]
        return dict(shape=s.vol.shape, voxel_nm=s.vol.voxel_nm, tile=TILE, limits=s.limits, plain=s.to8.plain, contrast=s.contrast,
                    src=s.info(), **{k: p[k].info() if p[k] else None for k in ("out", "rep", "den", "sha", "eve")})

    def plane(self, q):
        """(pixels, voxels per pixel) of one part of one plane."""
        f = self.pair(q).get(q["v"])
        if f is None or f.stamp != q["stamp"] or q["axis"] not in ("x", "y", "z"):
            return None, 0
        level, tx, ty = int(q["k"]), int(q["tx"]), int(q["ty"])
        if not 0 <= level <= 8 or min(tx, ty) < 0:
            return None, 0
        return f.plane(q["axis"], int(q["i"]), level, tx, ty)

    # ---------------------------------------------------------------- actions
    def browse(self, q):
        path = q.get("path")
        drives = [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")] if os.name == "nt" else ["/"]
        if not path:
            return dict(path=None, parent=None, drives=drives, folders=[], files=0)
        path = os.path.normpath(path)
        if not os.path.isabs(path) or not os.path.isdir(path):
            raise UserError(f"This folder was not found: {path}")
        dirs, files = [], 0
        try:
            with os.scandir(path) as it:
                for d in it:
                    try:
                        if d.is_dir():
                            dirs.append(d.name)
                        elif d.name.lower().endswith((".mrc", ".rec", ".st", ".map", ".tif", ".tiff")):
                            files += 1
                    except OSError:
                        pass
        except OSError:
            raise UserError("Windows does not allow reading this folder.")
        dirs = sorted((d for d in dirs if not d.startswith(("$", ".")) and d != "System Volume Information"), key=str.lower)
        up = os.path.dirname(path)
        return dict(path=path, parent=up if up != path else None, drives=drives, folders=dirs[:2000], files=files)

    def align(self, body):
        opt = clean_options(body.get("options"))
        out = full_path(body.get("output"), "results folder")
        picked = [(i, self.entries[i]) for i in body.get("ids", []) if i in self.entries and self.entries[i]["volume"]]
        if not picked:
            raise UserError("Choose at least one volume to align.")
        names = [e["name"].lower() for _, e in picked]
        if len(set(names)) < len(names):
            raise UserError("Two of these volumes have the same name and would overwrite each other. Align them into different folders.")
        for _, e in picked:
            target, src = (os.path.normcase(os.path.abspath(p)) for p in (os.path.join(out, e["name"]), e["path"]))
            if src == target or src.startswith(target + os.sep):
                raise UserError("The results would land in the folder that holds the source. Choose another results folder.")
        try:
            os.makedirs(out, exist_ok=True)
        except OSError:
            raise UserError(f"The results folder could not be made: {out}")
        with self.lock:
            self.settings.update(output=out, options={k: v for k, v in opt.items() if k != "voxel"})    # a voxel size belongs to one volume
            self.save()
        for i, e in picked:
            self.queue.add(i, e["name"], e["path"], out, opt)
        return self.state({})

    def repair(self, body, kind="repair"):
        e = self.entry(body)
        if not self.result(e)[1]:
            raise UserError("Align this volume first.")
        self.queue.add(body["id"], e["name"], e["path"], self.settings["output"], self.settings["options"], kind)
        return self.state({})

    def denoise(self, body):
        return self.repair(body, "denoise")

    def sharpen(self, body):
        if not self.cleaned(self.entry(body))[1]:
            raise UserError("Reduce the noise of this volume first: sharpening works on the denoised volume.")
        return self.repair(body, "sharpen")

    def even(self, body):
        e = self.entry(body)
        if not self.result(e)[1]:
            raise UserError("Align this volume first.")
        want = dict(curtains=body.get("curtains", "auto"), brightness=body.get("brightness", "keep"))
        if want["curtains"] not in ("auto", "remove", "keep") or want["brightness"] not in ("even", "keep"):
            raise UserError("That choice for curtains or brightness is not known.")
        self.queue.add(body["id"], e["name"], e["path"], self.settings["output"], dict(self.settings["options"], **want), "even")
        return self.state({})

    def cancel(self, body):
        self.queue.cancel(body.get("job"))
        return self.state({})

    def reveal(self, body):
        """Open the results folder in Explorer."""
        p = self.out(self.entry(body))
        if not os.path.isdir(p):
            raise UserError("There are no results for this volume yet.")
        os.startfile(p)
        return {}


def _size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)


def make_handler(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    get = {"/api/state": app.state, "/api/volume": app.volume, "/api/browse": app.browse, "/api/planes": app.planes}
    post = {"/api/open": app.open, "/api/align": app.align, "/api/repair": app.repair, "/api/denoise": app.denoise, "/api/sharpen": app.sharpen, "/api/even": app.even, "/api/cancel": app.cancel, "/api/reveal": app.reveal}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True          # header and body are two writes; waiting between them makes scrolling stutter

        def log_message(self, *a):
            pass

        def send(self, data, kind, code=200, cache="no-store", extra=()):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def json(self, obj, code=200):
            self.send(json.dumps(obj).encode(), "application/json", code)

        def run(self, fn, arg):
            try:
                self.json(fn(arg))
            except UserError as e:
                self.json(dict(error=str(e)), 400)
            except (BrokenPipeError, ConnectionError):
                pass
            except Exception as e:
                traceback.print_exc()
                self.json(dict(error=f"Unexpected problem: {type(e).__name__}: {e}"), 500)

        def allowed(self):
            # Only this computer's own window: refuses other names that point here and other sites' pages.
            app.quiet = 0
            if self.headers.get("Host") in hosts and self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none"):
                return True
            self.close_connection = True
            self.json(dict(error="Not allowed"), 403)
            return False

        def do_POST(self):
            if not self.allowed():
                return
            u = urlsplit(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            if u.path not in post or self.headers.get("X-EasyVEM") != "1" or n > 1 << 20:
                self.close_connection = True
                return self.json(dict(error="Not allowed"), 403)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                assert isinstance(body, dict)
            except (ValueError, AssertionError):
                return self.json(dict(error="Bad request"), 400)
            self.run(post[u.path], body)

        def do_GET(self):
            if not self.allowed():
                return
            u = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in get:
                return self.run(get[u.path], q)
            try:
                if u.path == "/api/plane":
                    a, per = app.plane(q)
                    if a is not None:
                        return self.send(a.tobytes(), "application/octet-stream", extra=[("X-Size", f"{a.shape[1]},{a.shape[0]},{per}")])
                elif u.path == "/api/preview":
                    e = app.entry(q)
                    if e["volume"]:
                        return self.send(middle(app.result(e)[1] or e["path"]), "image/jpeg")
                elif u.path in ("/report", "/motion.csv"):
                    f = "report.html" if u.path == "/report" else "motion.csv"
                    e = app.entry(q)
                    if app.result(e)[0]:
                        with open(os.path.join(app.out(e), f), "rb") as fh:
                            data = fh.read()
                        if f == "report.html":
                            return self.send(data, TYPES[".html"])
                        name = "".join(c if c.isascii() and (c.isalnum() or c in "-_") else "_" for c in e["name"])
                        return self.send(data, "text/csv; charset=utf-8", extra=[("Content-Disposition", f'attachment; filename="{name}_motion.csv"')])
                else:
                    f = os.path.normpath(os.path.join(STATIC, "index.html" if u.path == "/" else u.path.lstrip("/")))
                    if f.startswith(STATIC + os.sep) and os.path.isfile(f):
                        with open(f, "rb") as fh:
                            return self.send(fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))
            except (BrokenPipeError, ConnectionError):
                return
            except (UserError, KeyError, ValueError, OSError):
                pass
            try:
                self.json(dict(error="Not found"), 404)
            except ConnectionError:
                pass

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False          # on Windows this would let two copies share the port


def serve(app, port):
    """A running server on ``port``, or on any free port if that one is taken."""
    for p in (port, 0):
        try:
            s = Server(("127.0.0.1", p), BaseHTTPRequestHandler)
            break
        except OSError:
            if p == 0:
                raise
    s.RequestHandlerClass = make_handler(app, s.server_port)
    return s


def stop_when_unused(app, server, step=5):
    """Quit a few minutes after the window is closed, but never during a job. Counts steps rather
    than clock time, so a sleeping computer does not end it."""
    while True:
        time.sleep(step)
        app.quiet += step
        if app.quiet > IDLE_SECONDS and not app.queue.busy:
            server.shutdown()
            return
