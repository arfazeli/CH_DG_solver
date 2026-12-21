import numpy as np
import ngsolve as ngs
import pytest

from phasefield_dg.dg import avg, fixed_l2, gradavg, ip_penalty, jump, tanh

from conftest import square_mesh


@pytest.fixture
def mesh():
    return square_mesh(0.25)


@pytest.mark.parametrize("maxh, ne", [(0.1, 230), (0.2, 52), (0.25, 34)])
def test_square_mesh_matches_netgen_square_counts(maxh, ne):
    # element counts of netgen's global unit square meshed at the same maxh
    m = square_mesh(maxh)
    assert m.ne == ne and set(m.GetBoundaries()) == {"bottom", "right", "top", "left"}


@pytest.fixture
def fes(mesh):
    return fixed_l2(mesh, order=2, dgjumps=True)


def _gf(mesh, order, cf):
    gf = ngs.GridFunction(fixed_l2(mesh, order=order))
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
