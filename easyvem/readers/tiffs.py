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


def _number(m, key):
    """A length from a Zeiss header in nm, None if it is not there."""
    v = (m or {}).get(key)
    if not v or len(v) < 3 or not isinstance(v[1], (int, float)):
        return None
    unit = str(v[2]).strip()
    scale = dict(pm=1e-3, nm=1.0, mm=1e6).get(unit, 1e3 if unit.endswith("m") and len(unit) == 2 else None)     # the micro sign arrives in several spellings
    return None if scale is None else float(v[1]) * scale


def _zeiss(first, last, n):
    """What the headers of a Zeiss FIB-SEM run say about its voxels: pixel size, and for a cross-section that the beam followed
    from slice to slice, the pixel height on the cut face and the slice thickness. (x, y, z) in nm and a note, or None.

    The cut face is parallel to the ion beam, so the electron beam sees it at the angle between the two columns: without tilt
    correction a pixel covers more of the face along Y. To stay on the face the image is moved after every slice by the slice
    thickness times the cosine of that angle, and the headers record this move."""
    px = _number(first, "ap_image_pixel_size")
    if not px or not 0 < px < 5000:
        return None
    y, z, note = px, 0.0, "Zeiss SEM"
    try:
        angle = float(first["ap_fib_sem_angle"][1])
        moved = (_number(last, "ap_beam_offset_y") - _number(first, "ap_beam_offset_y")) / (n - 1)
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
        return (px, float(y), float(z)), note
    if 20 < angle < 80 and abs(moved) > 0.5:                 # nm per slice: the beam followed the face
        z = round(abs(moved) / np.cos(np.radians(angle)), 1)
        if not first.get("dp_tilt_correction", (0, True))[1]:
            y = px / np.sin(np.radians(angle))
        note = f"Zeiss FIB-SEM, cut face seen at {angle:.0f} degrees; slice thickness from the beam tracking"
    return (px, float(y), float(z)), note


def read(path):
    note = ""
    if os.path.isdir(path):
        names = _files(path)
        with tifffile.TiffFile(os.path.join(path, names[0])) as t:
            p = t.pages[0]
            shape, dtype, px = p.shape, p.dtype, _pixel_nm(p)
            head = t.sem_metadata if t.is_sem else None
        if head:
            with tifffile.TiffFile(os.path.join(path, names[-1])) as t:
                found = _zeiss(head, t.sem_metadata if t.is_sem else None, len(names))
            if found:
                (px, z0), note = (list(found[0][:2]), found[0][2]), found[1]

        def get(z):
            a = tifffile.imread(os.path.join(path, names[z]))
            if a.shape != shape:
                raise ValueError(f"{names[z]} has size {a.shape}, the first slice has {shape}")
            return a

        z_nm, n, name = (z0 if note else 0.0), len(names), os.path.basename(os.path.normpath(path))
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
    return Volume(name, path, (n, *shape), dtype, (*px, z_nm), get, NAME + (", " + note if note else ""), info=dict(files=names) if names else {})
