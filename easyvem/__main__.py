"""Command line: python -m easyvem <volume> -o <output folder>"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import csv
import json
import shutil
import sys
import time

import cv2
import numpy as np

from . import STAGING, __version__, render, report, validate
from .align import align
from .checks import check
from .readers import read


def publish(new, out, names):
    """Swap finished files in for those of an earlier run."""
    def one(f):
        src, dst = os.path.join(new, f), os.path.join(out, f)
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        elif os.path.exists(dst):
            os.remove(dst)
        if os.path.exists(src):
            os.replace(src, dst)

    try:
        for f in names:
            for again in range(20):                         # the window reads the small files now and then, for an instant
                try:
                    one(f)
                    break
                except PermissionError:
                    if again == 19:
                        raise
                    time.sleep(0.25)
    except OSError as e:
        sys.exit(f"Finished, but an earlier result could not be replaced; it may be open in another program ({e}). "
                 f"The remaining new files are in {new}. Move them before aligning this volume again.")
    shutil.rmtree(new, ignore_errors=True)


class Tapped:
    """Passes slices on to the writer and a copy to the report's views."""

    def __init__(self, rend, views):
        self._r, self._v = rend, views
        self.shape, self.dtype, self.vol = rend.shape, rend.dtype, rend.vol

    def slice(self, z):
        a = self._r.slice(z)
        self._v.add(z, np.asarray(self.vol.read(z)), a)
        return a


def main(argv=None):
    ap = argparse.ArgumentParser(prog="easyvem", description="Aligns volume EM data and corrects motion within each scan.")
    ap.add_argument("input", help="MRC volume, multi-page TIFF, or folder with one TIFF per slice")
    ap.add_argument("-o", "--output", required=True, help="folder for results; a subfolder per volume is made")
    ap.add_argument("--format", nargs="+", choices=("mrc", "tiff", "zarr"), default=["mrc"], help="one or more output types (default mrc)")
    ap.add_argument("--voxel", nargs=3, type=float, metavar=("X", "Y", "Z"), help="voxel size in nm, if the recorded one is missing or wrong")
    ap.add_argument("--trend", choices=("keep", "remove"), default="keep",
                    help="slow path through the stack: keep it as in the source (default), or straighten it. Straightening also bends tissue that really leans")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="where to compute (default: GPU if there is one)")
    ap.add_argument("--workers", type=int, default=4, help="parallel threads (default 4)")
    ap.add_argument("--align-only", action="store_true", help="solve and report numbers, but do not write the volume")
    ap.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)     # machine-readable, for the window
    a = ap.parse_args(argv)
    if a.workers < 1 or (a.voxel and min(a.voxel) <= 0):
        ap.error("--workers and --voxel must be positive")
    cv2.setNumThreads(1)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0, last = time.time(), {}

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    def progress(stage, done, total):
        pct = 100 * done // max(total, 1)
        if a.progress and last.get(stage) != pct:
            last[stage] = pct
            print("@" + json.dumps(dict(stage=stage, percent=pct)), flush=True)

    try:
        vol = read(a.input, a.voxel)
    except (ValueError, OSError) as e:
        sys.exit(str(e))
    final = os.path.join(a.output, vol.name)
    out = os.path.join(final, STAGING)                   # an earlier result stays intact until this one is complete
    if os.path.abspath(a.input).startswith(os.path.abspath(final) + os.sep):
        sys.exit("The output folder holds the source file. Choose another one.")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    log(f"{vol.name}: {vol.shape[2]} x {vol.shape[1]} x {vol.shape[0]} voxels of {' x '.join(f'{v:.4g}' for v in vol.voxel_nm)} nm, {vol.source}")
    found = check(vol, a.workers, progress)
    log(f"checked: {len(found['repeated'])} repeated, {len(found['blank'])} blank, {len(found['soft'])} soft slices")
    try:
        res = align(vol, found, a.device, trend=a.trend, cache=os.path.join(out, "cache"), log=log, progress=progress)
    except (ValueError, MemoryError) as e:
        shutil.rmtree(out, ignore_errors=True)
        sys.exit(str(e))
    scores, agree = validate.score(res.checks, res.halves), validate.agreement(res.halves, res.motion)
    s = scores[min(scores)]
    log(f"left-out check, Y jitter: {s['source']['frame_y']:.3f} px in the source, {s['frames']['frame_y']:.3f} with frame shifts, {s['lines']['frame_y']:.3f} with line motion")
    flagged = report.flags(vol, found, res, agree)
    if res.uncut:                                        # pictures of one surface, not slices: later steps pass them over
        found["blank"] = np.union1d(found["blank"], np.arange(res.uncut))
        flagged.append(f"Slices 0 to {res.uncut - 1} show the face before the ion beam reached it: {res.uncut} pictures of one surface, not slices. They are left empty.")
    files = ["motion.csv", "result.json"]
    if not a.align_only:
        views = report.Views(vol, vol.shape[0])
        rend = Tapped(render.Renderer(vol, res.motion, res.correction, res.face, range(res.uncut)), views)
        kinds = dict(mrc=(render.write_mrc, ".mrc"), tiff=(render.write_tiff, ".ome.tif"), zarr=(render.write_zarr, ".ome.zarr"))
        for f in dict.fromkeys(a.format):
            name = vol.name + "_aligned" + kinds[f][1]
            log("writing " + name)
            try:
                kinds[f][0](rend, os.path.join(out, name), vol.voxel_nm, a.workers, progress)
            except ValueError as e:
                sys.exit(str(e))
            files.insert(0, name)
    shifts = res.motion.shifts(res.correction, res.motion.at)
    with open(os.path.join(out, "motion.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slice", "x_px"] + [f"y_px_at_line_{v:.0f}" for v in res.motion.at])
        w.writerows([z, f"{p[0, 0]:.4f}"] + [f"{v:.4f}" for v in p[:, 1]] for z, p in enumerate(shifts))
    public = {k: v for k, v in agree.items() if k != "per_slice"}
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(dict(easyvem=__version__, source=os.path.abspath(a.input), volumes=[f for f in files if "_aligned." in f], shape=vol.shape, voxel_nm=vol.voxel_nm, trend=a.trend, left_out=scores, agreement=public,
                       checks=dict(repeated=found["repeated"].tolist(), blank=found["blank"].tolist(), soft=found["soft"].tolist(), shared_noise=None if np.isnan(found["noise"]) else found["noise"],
                                   source_slice_nm=found["thickness_nm"]), flags=flagged, places=report.places(found, res, agree), knots=res.motion.at.tolist(), path=np.round(res.path, 4).tolist(),
                       trend_path=np.round(res.trend, 4).tolist(),
                       face=None if res.face is None else dict(share=round(res.face.share, 3), slides_px_per_slice=[round(v, 3) for v in res.face.rate], reference=res.reference, uncut=res.uncut)), fh)
    if not a.align_only:
        report.write(os.path.join(out, "report.html"), vol, found, res, scores, agree, flagged, views, files, time.time() - t0, a.trend)
        files.append("report.html")
    shutil.rmtree(os.path.join(out, "cache"), ignore_errors=True)
    for f in os.listdir(final):                          # what was made from an alignment goes with it
        if f in ("repair.json", "denoise.json", "denoise.pt", "sharpen.json", "even.json") or "_repaired." in f or "_denoised." in f or "_sharpened." in f or "_evened." in f:
            files.append(f)
    publish(out, final, files)
    for f in flagged:
        log("CHECK: " + f)
    log("done: " + final)


if __name__ == "__main__":
    main()
