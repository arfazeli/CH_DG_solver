"""Mesh refinement and coarsening for a 2D phase field.

NGSolve can refine but not coarsen, so every adaptation starts again from the
coarse base mesh and bisects the cells across which c changes too much. Cells
then disappear behind a moving interface as well as appear ahead of it.
"""
import logging

import ngsolve as ngs
import numpy as np

log = logging.getLogger(__name__)

_N = 6  # each cell looks up the wanted size on a lattice of this many intervals
_LATTICE = np.array([(i, j, _N - i - j) for i in range(_N + 1) for j in range(_N + 1 - i)]) / _N


def _triangles(mesh):
    points = np.array(mesh.ngmesh.Coordinates())[:, :2]
    cells = np.array([[v.nr - 1 for v in el.vertices] for el in mesh.ngmesh.Elements2D()])
    return points, cells


def _dilate(a, r):
    """Largest value in a (2r+1) x (2r+1) window."""
    a = np.pad(a, r, mode="edge")
    for axis in (0, 1):
        a = np.lib.stride_tricks.sliding_window_view(a, 2 * r + 1, axis=axis).max(axis=-1)
    return a


def _same(mesh, other):
    a, b = _triangles(mesh), _triangles(other)
    return (a[0].shape == b[0].shape and np.array_equal(a[1], b[1])
            and np.allclose(a[0], b[0], rtol=0, atol=1e-12 * np.ptp(a[0])))


def adapted_mesh(base, c, bounds, *, maxh, levels, theta, buffer):
    """Refine a copy of `base` for the phase field c, which lives on another mesh.

    A cell is split while c would change by more than theta times the phase
    range across its longest edge. `buffer` widens the refined band by that
    distance, and `levels` limits the size to about maxh / 2**levels.
    Returns None if the result equals the mesh of c.
    """
    current = c.space.mesh
    points, _ = _triangles(base)
    origin, extent = points.min(axis=0), np.ptp(points, axis=0)
    # Sample |grad c| on a grid finer than the smallest cell.
    n = np.ceil(4 * 2**levels * extent / maxh).astype(int)
    step = extent / n
    x, y = np.meshgrid(*(origin[k] + (np.arange(n[k]) + 0.5) * step[k] for k in (0, 1)),
                       indexing="ij")
    grad = ngs.grad(c)
    slope = ngs.sqrt(grad * grad)(current(x.ravel(), y.ravel())).reshape(n)
    slope = _dilate(slope, int(round(buffer / step.min())))
    wanted = theta * (bounds[1] - bounds[0]) / np.maximum(slope, 1e-300)

    mesh = ngs.Mesh(base.ngmesh.Copy())
    for _ in range(4 * levels):  # bisection takes several passes to halve a cell
        points, cells = _triangles(mesh)
        corners = points[cells]
        longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
        samples = np.einsum("qk,ekd->eqd", _LATTICE, corners)
        i, j = np.moveaxis(np.clip(((samples - origin) / step).astype(int), 0, n - 1), -1, 0)
        mark = (longest > wanted[i, j].min(axis=1)) & (longest > 2 * maxh / 2**levels)
        if not mark.any():
            break
        for el, flag in zip(mesh.ngmesh.Elements2D(), mark):
            el.refine = bool(flag)
        mesh.ngmesh.Refine(adaptive=True)  # without adaptive=True the marks are ignored
        mesh = ngs.Mesh(mesh.ngmesh)
    # A refined mesh also numbers the edges of its parents, a saved one does not.
    # The copy drops them, so velocities reload onto the right edges.
    mesh = ngs.Mesh(mesh.ngmesh.Copy())
    if _same(mesh, current):
        return None
    log.info("mesh adapted: %d -> %d cells", current.ne, mesh.ne)
    return mesh


def transfer(old, new, c_index):
    """Project every component of `old` onto the mesh of `new`, keeping the integral of c."""
    for source, target in zip(old.components, new.components):
        target.Set(source, bonus_intorder=4)
    # The projection can leave a small normal velocity on no-slip walls.
    ngs.Projector(new.space.FreeDofs(), True).Project(new.vec)
    c_old, c = old.components[c_index], new.components[c_index]
    mesh = c.space.mesh
    lost = ngs.Integrate(c_old, c_old.space.mesh) - ngs.Integrate(c, mesh)
    # DOF 0 of each cell is its mean (see limiter.py).
    c.vec.FV().NumPy()[::c.space.ndof // mesh.ne] += lost / ngs.Integrate(1, mesh)
