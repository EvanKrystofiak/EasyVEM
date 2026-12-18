"""Source-independent description of a volume.

Coordinates everywhere: pixels, x along a scan line, y from line to line, z from slice to slice, in the order
the file stores them. Nothing is flipped, so results can be laid over the source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Volume:
    name: str
    path: str
    shape: tuple[int, int, int]             # slices, lines, pixels per line
    dtype: np.dtype
    voxel_nm: tuple[float, float, float]    # x, y, z; 0 if the source does not say
    read: Callable[[int], np.ndarray]       # one slice, as stored
    source: str = ""
    kind: str = "fibsem"
    info: dict = field(default_factory=dict)

    def float(self, z) -> np.ndarray:
        return np.asarray(self.read(int(z))).astype(np.float32)
