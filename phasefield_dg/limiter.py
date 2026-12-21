"""Bound-preserving limiter for a DG phase field, any polynomial order.

Zhang–Shu style scaling, the same idea as the legacy Joshaghani limiter
(root ``solver.py`` and ``legacy/chns/Limiter.py``), which only handled
order 1 on simplices. Here the min/max of c on each element are taken over
its vertices plus the points of an order ``2*order`` integration rule.

Relies on NGSolve's L2 basis: DOF 0 is the constant 1 and all higher basis
functions are mean-free on (affine) elements, so DOF 0 is the cell average
and scaling DOFs 1.. scales c about its mean. tests/test_limiter.py checks it.
"""
import logging
from dataclasses import dataclass

import numpy as np
import ngsolve as ngs

log = logging.getLogger(__name__)

_REF_VERTICES = {
    ngs.ET.TRIG: [(0, 0), (1, 0), (0, 1)],
    ngs.ET.QUAD: [(0, 0), (1, 0), (1, 1), (0, 1)],
    ngs.ET.TET: [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
}


@dataclass
class LimiterStats:
    n_limited: int
    n_mean_clipped: int
    mass_change: float
    min_before: float
    max_before: float


class BoundLimiter:
    """Scale about the cell means at the sampled points on affine cells.

    When a mean is infeasible, clip and return the mass deficit or surplus
    in proportion to each cell's remaining capacity (volume times headroom).
    This is globally conservative, but can move mass between distant cells.
    """

    def __init__(self, mesh, fes_c, bounds=(-1.0, 1.0), order=None):
        self.mesh = mesh
        self.lo, self.hi = bounds
        order = fes_c.globalorder if order is None else order
        ets = {el.type for el in mesh.Elements(ngs.VOL)}
        if len(ets) != 1 or next(iter(ets)) not in _REF_VERTICES:
            raise ValueError(f"BoundLimiter needs one element type out of TRIG/QUAD/TET, got {ets}")
        et = ets.pop()
        dim = mesh.dim
        pts = list(_REF_VERTICES[et]) + [tuple(p.point[:dim]) for p in ngs.IntegrationRule(et, 2 * order)]
        # held so the rule outlives the mapped rule built from it
        self._ir = ngs.IntegrationRule(points=pts, weights=[0.0] * len(pts))
        self._mir = mesh.MapToAllElements(self._ir, ngs.VOL)
        self._npts = len(pts)
        self._dofs = np.array([list(fes_c.GetDofNrs(el)) for el in mesh.Elements(ngs.VOL)])
        self._area = ngs.Integrate(ngs.CF(1.0), mesh, element_wise=True).NumPy().copy()

    def apply(self, gf_c) -> LimiterStats:
        vals = np.asarray(gf_c(self._mir)).reshape(self.mesh.ne, self._npts)
        vec = gf_c.vec.FV().NumPy()
        dofs = vec[self._dofs]                      # (ne, ndof_per_el) copy
        m, M = vals.min(axis=1), vals.max(axis=1)
        stats = LimiterStats(0, 0, 0.0, float(m.min()), float(M.max()))
        if not np.isfinite(vals).all():
            raise ValueError("cannot limit non-finite phase field")
        bad = (m < self.lo) | (M > self.hi)
        if not bad.any():
            return stats                            # bit-identical: nothing written

        mean_old = dofs[:, 0]
        mean = np.clip(mean_old, self.lo, self.hi)
        clipped = mean != mean_old
        if clipped.any():
            deficit = self._area @ (mean_old - mean)
            if deficit != 0:
                room = (self.hi if deficit > 0 else self.lo) - mean
                capacity = self._area @ room
                if abs(deficit) > abs(capacity):
                    raise ValueError("global phase mass outside feasible bounds")
                mean += (deficit / capacity) * room
                np.clip(mean, self.lo, self.hi, out=mean)
        shift = mean - mean_old
        m, M = m + shift, M + shift                 # extrema after redistribution
        theta = np.ones(self.mesh.ne)
        low, high = m < self.lo, M > self.hi        # mean is in bounds, so no 0/0
        theta[low] = (mean[low] - self.lo) / (mean[low] - m[low])
        theta[high] = np.minimum(theta[high], (self.hi - mean[high]) / (M[high] - mean[high]))

        idx = bad | (shift != 0)
        dofs[:, 0] = mean
        dofs[:, 1:] *= theta[:, None]
        vec[self._dofs[idx]] = dofs[idx]

        stats.n_limited = int(idx.sum())
        stats.n_mean_clipped = int(clipped.sum())
        stats.mass_change = float(self._area @ shift)
        if stats.n_mean_clipped:
            log.info("limiter: clipped %d cell means, mass change %.3e",
                     stats.n_mean_clipped, stats.mass_change)
        return stats
