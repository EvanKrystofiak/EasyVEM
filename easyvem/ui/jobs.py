"""Runs alignments one after another, each in its own process. Adapted from EasyStitch."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from .. import STAGING
from .. import CLEANING, EVENING, REPAIRING, SHARPENING

# Seconds each stage took on a volume of 1610 x 912 x 1105 voxels; only their ratio matters for the progress bar.
STAGES = [("check", "Check the slices", 30), ("face", "Find the cut face", 25), ("filter", "Prepare the images", 15), ("measure", "Find the motion", 430),
          ("validate", "Test it on separate halves", 530), ("reference", "Follow the trench walls", 250), ("write", "Write the aligned volume", 45)]
REPAIR = [("screen", "Look for double slices", 90), ("repair", "Take them apart", 80), ("write", "Write the repaired volume", 20)]
DENOISE = [("load", "Load the volume", 20), ("noise", "Measure the noise", 90), ("learn", "Learn tissue from noise", 1200), ("write", "Write the denoised volume", 500)]
SHARPEN = [("measure", "Measure the blur by direction", 40), ("load", "Load the volume", 20), ("write", "Write the sharpened volume", 500)]
EVEN = [("measure", "Measure curtains and brightness", 60), ("write", "Write the evened volume", 700)]
KINDS = dict(align=(STAGING, STAGES, "alignment", "aligning"), repair=(REPAIRING, REPAIR, "repair", "repairing"), denoise=(CLEANING, DENOISE, "noise reduction", "denoising"),
             sharpen=(SHARPENING, SHARPEN, "sharpening", "sharpening"), even=(EVENING, EVEN, "removal of curtains and charging", "evening out"))
MODULES = dict(repair="easyvem.repair", denoise="easyvem.clean", sharpen="easyvem.sharpen", even="easyvem.even")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def python_exe():
    """The console interpreter, also when the window itself runs under pythonw."""
    p = os.path.join(os.path.dirname(sys.executable), "python.exe")
    return p if os.name == "nt" and os.path.isfile(p) else sys.executable


class Job:
    count = 0

    def __init__(self, volume_id, name, source, output, options, kind="align"):
        Job.count += 1
        self.id, self.volume, self.name, self.source, self.output, self.options = Job.count, volume_id, name, source, output, options
        self.kind = kind
        self.staging, self.stages, self.noun, self.doing = KINDS[kind]
        self.state, self.percent, self.log, self.error = "waiting", {}, [], None
        self.started = self.ended = None
        self.proc = None

    def command(self):
        o = self.options
        if self.kind != "align":
            c = [python_exe(), "-m", MODULES[self.kind], os.path.join(self.output, self.name), "--progress", "--workers", str(o["workers"])]
            if self.kind == "even":
                c += ["--curtains", o.get("curtains", "auto"), "--brightness", o.get("brightness", "keep")]
            return c + (["--device", o["device"]] if self.kind != "repair" else [])
        c = [python_exe(), "-m", "easyvem", self.source, "-o", self.output, "--progress", "--format", *o["formats"],
             "--trend", o["trend"], "--device", o["device"], "--workers", str(o["workers"])]
        return c + (["--voxel", *(str(v) for v in o["voxel"])] if o.get("voxel") else [])

    def to_dict(self):
        seen = list(dict(self.percent))                      # a stage may finish early: it is over once a later one has begun
        last = max((i for i, (k, *_) in enumerate(self.stages) if k in seen), default=-1)
        pct = {k: 100 if i < last else self.percent.get(k) for i, (k, *_) in enumerate(self.stages)}
        done = sum(w * (pct[k] or 0) / 100 for k, _, w in self.stages)
        frac = done / sum(w for *_, w in self.stages)
        now = (self.ended or time.time()) - self.started if self.started else 0
        left = now * (1 - frac) / frac if self.state == "running" and frac > 0.1 else None
        return dict(id=self.id, kind=self.kind, doing=self.doing, noun=self.noun, volume=self.volume, name=self.name, state=self.state, percent=round(100 * frac, 1), elapsed=now,
                    remaining=left, error=self.error, log=self.log[-200:], output=os.path.join(self.output, self.name),
                    stages=[dict(key=k, label=n, percent=pct[k]) for k, n, _ in self.stages])


class Queue:
    def __init__(self):
        self.jobs, self._lock, self._wake = [], threading.Lock(), threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def add(self, *args):
        with self._lock:
            if any(j.volume == args[0] and j.state in ("waiting", "running") for j in self.jobs):
                return None
            j = Job(*args)
            self.jobs = [k for k in self.jobs if k.volume != j.volume] + [j]
        self._wake.set()
        return j

    def cancel(self, job_id):
        with self._lock:
            for j in self.jobs:
                if j.id == job_id and j.state in ("waiting", "running"):
                    j.state = "cancelled"
                    j.ended = time.time()
                    if j.proc:
                        j.proc.terminate()
                    return True
        return False

    @property
    def busy(self):
        return any(j.state in ("waiting", "running") for j in self.jobs)

    def to_list(self):
        with self._lock:
            return [j.to_dict() for j in self.jobs]

    def _loop(self):
        while True:
            self._wake.wait()
            with self._lock:
                j = next((j for j in self.jobs if j.state == "waiting"), None)
                if j is None:
                    self._wake.clear()
                    continue
                j.state, j.started = "running", time.time()
            try:
                self._run(j)
            except Exception as e:
                with self._lock:
                    if j.state == "running":
                        j.state, j.error = "failed", f"{type(e).__name__}: {e}"
            j.ended = j.ended or time.time()

    def _run(self, j):
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with self._lock:
            if j.state != "running":
                return
            j.proc = subprocess.Popen(j.command(), cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, creationflags=flags, text=True, encoding="utf-8", errors="replace")
        with j.proc.stdout as lines:
            for line in lines:
                line = line.rstrip()
                if line.startswith("@{"):
                    p = json.loads(line[1:])
                    j.percent[p["stage"]] = p["percent"]
                elif line:
                    j.log.append(line)
        code = j.proc.wait()
        with self._lock:
            if j.state == "running":
                j.state = "done" if code == 0 else "failed"
                if code:
                    j.error = next((s for s in reversed(j.log) if not s.startswith("[")), f"The {j.noun} stopped with code {code}")
                    j.error = re.sub(r"^(ValueError|SystemExit): ", "", j.error)
            stopped = j.state == "cancelled"
        if stopped:
            shutil.rmtree(os.path.join(j.output, j.name, j.staging), ignore_errors=True)
            try:
                os.rmdir(os.path.join(j.output, j.name))         # only if nothing else is in it
            except OSError:
                pass
