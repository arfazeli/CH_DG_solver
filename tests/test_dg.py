import numpy as np
import ngsolve as ngs
import pytest
from netgen.geom2d import SplineGeometry

from phasefield_dg.dg import avg, gradavg, ip_penalty, jump, tanh


# Build ngsolve objects per test from a fresh geometry, not at import from the
# shared global unit_square: that segfaulted the full suite at random in netgen.
@pytest.fixture
def mesh():
    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (1, 1), bcs=["bottom", "right", "top", "left"])
    return ngs.Mesh(geo.GenerateMesh(maxh=0.25))


@pytest.fixture
def fes(mesh):
    return ngs.L2(mesh, order=2, dgjumps=True)


def _gf(mesh, order, cf):
    gf = ngs.GridFunction(ngs.L2(mesh, order=order))
    gf.Set(cf)
    return gf


def _skeleton_norm(fes, integrand):
    # Integrate() cannot evaluate .Other(); test against the DG space instead
    lf = ngs.LinearForm(fes)
    lf += integrand * ngs.dx(skeleton=True)
    lf.Assemble()
    return lf.vec.Norm()


def test_jump_and_avg_of_continuous_function(mesh, fes):
    v = fes.TestFunction()
    g = _gf(mesh, 2, ngs.x * ngs.x + ngs.y)
    assert _skeleton_norm(fes, jump(g) * jump(v)) < 1e-12
    assert _skeleton_norm(fes, (avg(g) - g) * v) < 1e-12
    # sanity: a discontinuous field has a nonzero jump
    d = _gf(mesh, 0, ngs.IfPos(ngs.x - 0.5, 1, 0))
    assert _skeleton_norm(fes, jump(d) * jump(v)) > 0.1


def test_gradavg_of_linear_function(mesh, fes):
    v = fes.TestFunction()
    g = _gf(mesh, 1, 2 * ngs.x + 3 * ngs.y)
    err = gradavg(g) - ngs.CF((2, 3))
    assert _skeleton_norm(fes, err[0] * v) < 1e-12
    assert _skeleton_norm(fes, err[1] * v) < 1e-12


def test_tanh_matches_numpy(mesh):
    for v in (-3.0, -1.2, 0.0, 0.4, 2.5, 3.0):
        got = tanh(ngs.CF(v))(mesh(0.3, 0.3))
        assert abs(got - np.tanh(v)) < 1e-14


def test_ip_penalty(mesh):
    h = ngs.specialcf.mesh_size
    alpha = ip_penalty(10, 2)
    assert abs(ngs.Integrate((alpha * h - 40) ** 2 * ngs.dx, mesh)) < 1e-20
    assert abs(ngs.Integrate((alpha - 40 / h) ** 2 * ngs.dx, mesh)) < 1e-16
