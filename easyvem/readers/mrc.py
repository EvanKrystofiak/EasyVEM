"""MRC volumes (Atlas 3D, IMOD). Header reading follows EasyStitch."""
from __future__ import annotations

import os
import struct

import numpy as np

from ..model import Volume

NAME = "MRC volume"
TYPES = {0: "i1", 1: "i2", 2: "f4", 6: "u2"}


def can_read(path):
    return os.path.isfile(path) and path.lower().endswith((".mrc", ".rec", ".st", ".map"))


def read(path):
    with open(path, "rb") as fh:
        h = fh.read(1024)
    if len(h) < 1024:
        raise ValueError(f"Not an MRC file: {path}")
    order = next((o for o in "<>" if 0 < struct.unpack(o + "i", h[:4])[0] < 1 << 20
                  and struct.unpack(o + "i", h[12:16])[0] in (0, 1, 2, 4, 6, 12, 101)), None)
    if order is None:
        raise ValueError(f"Not an MRC file: {path}")
    nx, ny, nz, mode = struct.unpack(order + "4i", h[:16])
    if mode not in TYPES:
        raise ValueError(f"MRC pixel type {mode} is not supported: {path}")
    kind = TYPES[mode]
    if mode == 0:       # IMOD files say in a flag whether bytes are signed; without its stamp they are unsigned
        stamp, flags = h[152:156] == b"IMOD", struct.unpack(order + "i", h[156:160])[0]
        kind = "i1" if stamp and flags & 1 else "u1"
    m, cell = struct.unpack(order + "3i", h[28:40]), struct.unpack(order + "3f", h[40:52])
    start = 1024 + struct.unpack(order + "i", h[92:96])[0]
    dtype = np.dtype(order + kind)
    if os.path.getsize(path) < start + nx * ny * nz * dtype.itemsize:
        raise ValueError(f"The MRC file is incomplete, it is shorter than its header says: {path}")

    def get(z):                                     # opens the file only while reading, so that it can be replaced or moved
        z = range(nz)[z]
        return np.fromfile(path, dtype, nx * ny, offset=start + z * nx * ny * dtype.itemsize).reshape(ny, nx)

    voxel = tuple(c / k / 10 if k > 0 and c > 0 else 0.0 for c, k in zip(cell, m))
    return Volume(os.path.splitext(os.path.basename(path))[0], path, (nz, ny, nx), dtype, voxel, get, NAME)
