import numpy as np
import ngsolve as ngs
import pytest
from netgen.geom2d import SplineGeometry

from phasefield_dg import newton
from phasefield_dg.dg import gradavg, ip_penalty, jump

dt = 0.1


# Build ngsolve objects per test from a fresh geometry, not at import from the
# shared global unit_square: that segfaulted the full suite at random in netgen.
@pytest.fixture
def mesh():
    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (1, 1), bcs=["bottom", "right", "top", "left"])
    return ngs.Mesh(geo.GenerateMesh(maxh=0.25))


def _ip(u, v):
    n = ngs.specialcf.normal(2)
    alpha = ip_penalty(4, 1)
    return (alpha * jump(u) * jump(v) - n * gradavg(u) * jump(v)
            - n * gradavg(v) * jump(u)) * ngs.dx(skeleton=True)


def _setup(fes, a_terms, sold_cf, mass):
    a = ngs.BilinearForm(fes)
    a += a_terms
    b = ngs.BilinearForm(fes)
    b += mass * ngs.dx
    b.Assemble()
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    if isinstance(sold_cf, tuple):
        for comp, cf in zip(sold.components, sold_cf):
            comp.Set(cf)
    else:
        sold.Set(sold_cf)
    s.vec.data = sold.vec
    return a, b, s, sold


def _scalar(mesh):
    f = 1 + ngs.x
    fes = ngs.L2(mesh, order=1, dgjumps=True)
    u, v = fes.TnT()
    terms = dt * ((ngs.grad(u) * ngs.grad(v) + (u**3 + u - f) * v) * ngs.dx
                  + _ip(u, v))
    return fes, _setup(fes, terms, ngs.sin(3 * ngs.x) * ngs.y, u * v)


def _product(mesh):
    f = 1 + ngs.x
    V = ngs.L2(mesh, order=1, dgjumps=True)
    fes = V * V
    (u, c), (v, q) = fes.TnT()
    terms = dt * ((ngs.grad(u) * ngs.grad(v) + (u**3 + u - c - f) * v
                   + ngs.grad(c) * ngs.grad(q) + (c**3 + 2 * c - u) * q) * ngs.dx
                  + _ip(u, v) + _ip(c, q))
    return fes, _setup(fes, terms, (ngs.x * ngs.y, ngs.cos(2 * ngs.y)),
                       u * v + c * q)


# verbatim copy of the legacy CH step (solver.py:newton_solve), print dropped
def _legacy_ch_newton_solve(s, mesh, rhs, b, sold, a, As, mstar, w):
    rhs.data = b.mat * sold.vec
    rhs.data -= b.mat * s.vec
    a.Apply(s.vec, As)
    rhs.data -= As
    a.AssembleLinearization(s.vec)

    mstar.AsVector().data = b.mat.AsVector() + a.mat.AsVector()
    invmat = mstar.Inverse()
    w.data = invmat * rhs
    s.vec.data += w
    wnorm = w.Norm()
    return wnorm


def test_ch_style_matches_legacy(mesh):
    tol = 1e-10
    fes, (a, b, s, sold) = _scalar(mesh)
    mstar = b.mat.CreateMatrix()
    rhs, As, w = (s.vec.CreateVector() for _ in range(3))
    wnorm = 1e99
    legacy_its = 0
    while wnorm > tol:
        wnorm = _legacy_ch_newton_solve(s, mesh, rhs, b, sold, a, As, mstar, w)
        legacy_its += 1
    ref = s.vec.FV().NumPy().copy()

    s.vec.data = sold.vec
    res = newton.solve(s, sold, a, b, tol=tol, maxits=50)
    assert res.converged and res.its == legacy_its > 1
    assert len(res.history) == res.its
    assert res.wnorm == wnorm
    np.testing.assert_allclose(s.vec.FV().NumPy(), ref, rtol=1e-12, atol=0)


def test_chns_style_matches_legacy(mesh):
    tol, maxits = 1e-10, 50
    fes, (a, b, s, sold) = _product(mesh)
    # verbatim copy of legacy/chns/solver.py _build_invmat/_newton_step/_do_step
    mstar = b.mat.CreateMatrix()
    rhs, As, w = (s.vec.CreateVector() for _ in range(3))
    gf_w = ngs.GridFunction(fes)
    a.AssembleLinearization(s.vec)
    mstar.AsVector().data = (b.mat.AsVector() + a.mat.AsVector())
    invmat = mstar.Inverse(freedofs=fes.FreeDofs())
    w_u = float('inf')
    w_c = float('inf')
    its = 0
    history = []
    while (w_u > tol or w_c > tol) and its < maxits:
        rhs.data = b.mat * sold.vec
        rhs.data -= b.mat * s.vec
        a.Apply(s.vec, As)
        rhs.data -= As
        w.data = invmat * rhs
        s.vec.data += w
        wnorm = w.Norm()
        gf_w.vec.data = w
        comp_norms = [c.vec.Norm() for c in gf_w.components]
        w_u = comp_norms[0]
        w_c = comp_norms[1]
        history.append((wnorm, comp_norms))
        its += 1
    converged = w_u <= tol and w_c <= tol
    ref = s.vec.FV().NumPy().copy()

    s.vec.data = sold.vec
    res = newton.solve(s, sold, a, b, tol=tol, maxits=maxits, components=(0, 1),
                       freeze_jacobian=True, freedofs=fes.FreeDofs())
    assert converged and res.converged and res.its == its > 1
    assert res.history == history
    np.testing.assert_allclose(s.vec.FV().NumPy(), ref, rtol=1e-12, atol=0)


def test_maxits_stops_unconverged(mesh):
    fes, (a, b, s, sold) = _product(mesh)
    res = newton.solve(s, sold, a, b, tol=1e-30, maxits=1, components=(0, 1))
    assert not res.converged and res.its == 1
    assert len(res.history) == res.its == 1
    assert len(res.comp_norms) == 2
