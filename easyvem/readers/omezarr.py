"""OME-Zarr volumes (0.4), such as those written by this program."""
from __future__ import annotations

import json
import os
import re
import threading

from ..model import Volume

NAME = "OME-Zarr volume"
NM = dict(angstrom=0.1, nanometer=1.0, micrometer=1e3, millimeter=1e6)


def can_read(path):
    return os.path.isfile(os.path.join(path, ".zattrs"))


def read(path):
    import zarr
    root = zarr.open_group(path, mode="r")
    try:
        with open(os.path.join(path, ".zattrs"), encoding="utf-8") as fh:
            ms = json.load(fh)["multiscales"][0]
        first = ms["datasets"][0]
        data = root[first["path"]]
        scale = next(t["scale"] for t in first["coordinateTransformations"] if t["type"] == "scale")
    except (KeyError, IndexError, StopIteration):
        raise ValueError(f"Not an OME-Zarr image: {path}")
    if data.ndim != 3:
        raise ValueError(f"Only volumes with three axes are supported, this has {data.ndim}: {path}")
    unit = [NM.get(a.get("unit"), 0.0) if isinstance(a, dict) else 0.0 for a in ms["axes"]]
    lock, depth, kept = threading.Lock(), data.chunks[0], {}

    def get(z):                                     # a chunk holds many slices, so the last block is kept
        z = range(data.shape[0])[z]
        with lock:
            if z // depth not in kept:
                kept.clear()
                kept[z // depth] = data[z // depth * depth:(z // depth + 1) * depth]
            return kept[z // depth][z % depth]

    name = re.sub(r"(\.ome)?\.zarr$", "", os.path.basename(os.path.normpath(path)), flags=re.I)
    return Volume(name, path, data.shape, data.dtype, tuple(s * u for s, u in zip(scale, unit))[::-1], get, NAME)
