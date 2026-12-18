"""A folder with one TIFF per slice, in natural name order, or a single multi-page TIFF."""
from __future__ import annotations

import os
import re
import threading
from xml.etree import ElementTree

import numpy as np
import tifffile

from ..model import Volume

NAME = "TIFF slices"
EXT = (".tif", ".tiff")


def _natural(s):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)]


def _files(folder):
    return sorted((f for f in os.listdir(folder) if f.lower().endswith(EXT)), key=_natural)


def can_read(path):
    return (os.path.isdir(path) and len(_files(path)) > 1) or (os.path.isfile(path) and path.lower().endswith(EXT))


def pages(path):
    """Number of images in a TIFF, 0 if it cannot be read."""
    try:
        with tifffile.TiffFile(path) as t:
            return len(t.pages)
    except (OSError, ValueError, tifffile.TiffFileError):
        return 0


def _pixel_nm(page):
    """X and Y pixel size from the TIFF resolution tags, 0 when they carry no real unit."""
    out = []
    unit = page.tags.get("ResolutionUnit")
    scale = {2: 25.4e6, 3: 1e7}.get(int(unit.value) if unit else 1)
    for k in ("XResolution", "YResolution"):
        t = page.tags.get(k)
        v = t.value[0] / t.value[1] if t and t.value[1] else 0
        nm = scale / v if scale and v else 0.0
        out.append(nm if 0 < nm < 5000 else 0.0)        # 72 dpi and the like are not pixel sizes
    return out


def _z_nm(xml):
    """Slice distance in an OME header, 0 if it is not there."""
    try:
        px = next(e.attrib for e in ElementTree.fromstring(xml).iter() if e.tag.endswith("}Pixels"))
        return float(px["PhysicalSizeZ"]) * dict(nm=1.0, mm=1e6).get(px.get("PhysicalSizeZUnit"), 1e3)
    except (StopIteration, KeyError, ValueError, ElementTree.ParseError):
        return 0.0


def read(path):
    if os.path.isdir(path):
        names = _files(path)
        with tifffile.TiffFile(os.path.join(path, names[0])) as t:
            p = t.pages[0]
            shape, dtype, px = p.shape, p.dtype, _pixel_nm(p)

        def get(z):
            a = tifffile.imread(os.path.join(path, names[z]))
            if a.shape != shape:
                raise ValueError(f"{names[z]} has size {a.shape}, the first slice has {shape}")
            return a

        z_nm, n, name = 0.0, len(names), os.path.basename(os.path.normpath(path))
    else:
        tif = tifffile.TiffFile(path)
        p = tif.pages[0]
        shape, dtype, px, n = p.shape, p.dtype, _pixel_nm(p), len(tif.pages)
        if n < 2:
            raise ValueError(f"The TIFF holds one image, not a stack: {path}")
        z_nm = _z_nm(tif.ome_metadata) if tif.is_ome else 0.0
        names, start = None, tif.series[0].dataoffset
        if start is not None and len(tif.series) == 1 and len(shape) == 2:      # one plain block: no need to keep the file open
            kind = dtype.newbyteorder(tif.byteorder)
            tif.close()

            def get(z):
                z = range(n)[z]
                return np.fromfile(path, kind, shape[0] * shape[1], offset=start + z * shape[0] * shape[1] * kind.itemsize).reshape(shape)
        else:
            lock = threading.Lock()                     # an open TIFF cannot be read by two threads at once

            def get(z):
                with lock:
                    return tif.pages[z].asarray()
        name = re.sub(r"(\.ome)?\.tiff?$", "", os.path.basename(path), flags=re.I)
    if len(shape) != 2:
        raise ValueError(f"Only single-channel images are supported, this has shape {shape}: {path}")
    return Volume(name, path, (n, *shape), dtype, (*px, z_nm), get, NAME, info=dict(files=names) if names else {})
