"""How a frame may have moved while it was scanned.

A frame's motion is a row of numbers: the X shift, then the Y shift at knots spread evenly over the scan lines, with
straight lines in between. The corrected frame is  out(x, y) = source(x + X, y + Y(y)).

Tests on two FIB-SEM volumes found nothing to gain from line-dependent X, rotation or sideways stretch (< 0.05 px).
"""
from __future__ import annotations

import numpy as np


class LineMotion:
    def __init__(self, height, spacing=48):
        self.height = height
        self.knots = max(4, int(round(height / spacing)) + 1)
        self.at = np.linspace(0, height - 1, self.knots)
        self.size = 1 + self.knots

    def hats(self, y):
        """Weights of the knots at lines ``y``."""
        g = np.clip(np.asarray(y, float) / self.at[1], 0, self.knots - 1 - 1e-9)
        i = g.astype(int)
        out = np.zeros((len(g), self.knots))
        r = np.arange(len(g))
        out[r, i], out[r, i + 1] = 1 - (g - i), g - i
        return out

    def design(self, y):
        """(lines, 2, size): shift in x and y at lines ``y`` per unit of each number."""
        P = np.zeros((len(y), 2, self.size))
        P[:, 0, 0] = 1
        P[:, 1, 1:] = self.hats(y)
        return P

    def shifts(self, U, y):
        """(..., lines, 2) shift in pixels."""
        return np.einsum("lci,...i->...lc", self.design(y), U)
