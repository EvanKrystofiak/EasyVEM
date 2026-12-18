from __future__ import annotations

import os

from . import mrc, omezarr, tiffs

READERS = (mrc, omezarr, tiffs)


def read(path, voxel_nm=None):
    """Open a volume. ``voxel_nm`` (x, y, z) replaces what the file says."""
    for r in READERS:
        if r.can_read(path):
            vol = r.read(path)
            if voxel_nm:
                vol.voxel_nm = tuple(float(v) for v in voxel_nm)
            return vol
    raise ValueError(f"Not a volume this program can read: {path}")


def discover(folder, deep=4, most=4000):
    """Volumes in a folder and its subfolders, and whether the search was cut short.

    Left out: results of this program, and MRC files with an .mdoc beside them, which are montages or tilt series."""
    found, seen = [], 0
    stack = [(os.path.abspath(folder), 0)]
    while stack:
        path, level = stack.pop()
        seen += 1
        if seen > most:
            return sorted(found, key=str.lower), True
        try:
            with os.scandir(path) as it:
                items = [(e.name, e.is_dir()) for e in it]
        except OSError:
            continue
        names = {n.lower() for n, _ in items}
        ours = "result.json" in names
        for n, is_dir in items:
            p = os.path.join(path, n)
            if is_dir:
                if omezarr.can_read(p):
                    if not (ours and "_aligned." in n):
                        found.append(p)
                elif level < deep and not n.startswith((".", "$", "_in_progress")) and not n.lower().endswith(".zarr"):
                    stack.append((p, level + 1))
            elif mrc.can_read(p) and n.lower() + ".mdoc" not in names and not (ours and "_aligned." in n):
                found.append(p)
        flat = [n for n, d in items if not d and n.lower().endswith(tiffs.EXT)]
        if len(flat) >= 10:                              # one image per slice
            found.append(path)
        else:
            found += [os.path.join(path, n) for n in flat if not (ours and "_aligned." in n) and tiffs.pages(os.path.join(path, n)) >= 10]
    return sorted(found, key=str.lower), False
