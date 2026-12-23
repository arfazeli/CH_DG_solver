from pathlib import Path

import numpy as np
import ngsolve as ngs
import pytest

from phasefield_dg.dg import fixed_l2
from phasefield_dg.limiter import BoundLimiter

from conftest import square_mesh

ROOT = Path(__file__).resolve().parents[1]


def _step():  # sharp step: means inside, projection overshoots
    return ngs.IfPos(ngs.x - 0.43, 0.95, -0.95)


@pytest.fixture
def mesh():
    return square_mesh(0.2)


def _gf(mesh, order):
    fes = fixed_l2(mesh, order=order)
    return fes, ngs.GridFunction(fes)


def _random(gf, mesh, seed, mean_range=0.8, spread=0.5):
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, spread, gf.vec.size)
    nd = gf.vec.size // mesh.ne
    v[::nd] = rng.uniform(-mean_range, mean_range, mesh.ne)
    gf.vec.FV().NumPy()[:] = v


def _checkpoint_values(lim, gf, mesh):
    return np.asarray(gf(lim._mir)).reshape(mesh.ne, -1)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_dof0_is_cell_average(mesh, order):
    fes, gf = _gf(mesh, order)
    _random(gf, mesh, seed=order)
    area = ngs.Integrate(ngs.CF(1.0), mesh, element_wise=True).NumPy()
    avg = ngs.Integrate(gf, mesh, element_wise=True).NumPy() / area
    dof0 = gf.vec.FV().NumPy()[[fes.GetDofNrs(el)[0] for el in mesh.Elements(ngs.VOL)]]
    assert np.allclose(dof0, avg, rtol=0, atol=1e-13)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_within_bounds_untouched(mesh, order):
    fes, gf = _gf(mesh, order)
    gf.Set(0.5 * ngs.sin(3 * ngs.x) * ngs.cos(2 * ngs.y))
    before = gf.vec.FV().NumPy().copy()
    stats = BoundLimiter(mesh, fes, (-1.0, 1.0), order).apply(gf)
    assert np.array_equal(gf.vec.FV().NumPy(), before)
    assert (stats.n_limited, stats.n_mean_clipped, stats.mass_change) == (0, 0, 0.0)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_overshoot_limited_mean_kept(mesh, order):
    fes, gf = _gf(mesh, order)
    gf.Set(_step())
    lim = BoundLimiter(mesh, fes, (-1.0, 1.0), order)
    before = _checkpoint_values(lim, gf, mesh)
    dofs = np.array([list(fes.GetDofNrs(el)) for el in mesh.Elements(ngs.VOL)])
    mean_before = gf.vec.FV().NumPy()[dofs[:, 0]].copy()
    assert before.max() > 1 + 1e-3 and before.min() < -1 - 1e-3

    stats = lim.apply(gf)
    after = _checkpoint_values(lim, gf, mesh)
    assert stats.n_limited > 0 and stats.n_mean_clipped == 0 and stats.mass_change == 0.0
    assert stats.max_before == before.max() and stats.min_before == before.min()
    assert after.min() >= -1 - 1e-12 and after.max() <= 1 + 1e-12
    assert np.allclose(gf.vec.FV().NumPy()[dofs[:, 0]], mean_before, rtol=0, atol=1e-14)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_random_with_mean_clipping(mesh, order):
    fes, gf = _gf(mesh, order)
    _random(gf, mesh, seed=10 + order, mean_range=1.3)
    mass_before = ngs.Integrate(gf, mesh)
    lim = BoundLimiter(mesh, fes, (-1.0, 1.0), order)
    stats = lim.apply(gf)
    after = _checkpoint_values(lim, gf, mesh)
    assert stats.n_mean_clipped > 0
    assert abs(stats.mass_change) < 1e-14
    assert abs(ngs.Integrate(gf, mesh) - mass_before) < 1e-12
    assert after.min() >= -1 - 1e-12 and after.max() <= 1 + 1e-12
    assert abs(ngs.Integrate(gf, mesh) - mass_before - stats.mass_change) < 1e-12


def _joshaghani_order1(gf, r1, r2):
    """Order-1 triangle limiter of the original CHNS solver, for means inside the bounds."""
    v = gf.vec.FV().NumPy().reshape(-1, 3)
    a, b, c = v.T.copy()
    vertices = np.stack([a - b - c, a + 2 * b, a - b + c])
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    theta = np.ones(len(a))
    low, high = lo < r1, hi > r2
    theta[low] = (a[low] - r1) / (a[low] - lo[low])
    theta[high] = np.minimum(theta[high], (a[high] - r2) / (a[high] - hi[high]))
    v[:, 1:] *= theta[:, None]


def test_order1_matches_joshaghani(mesh):
    fes, gf = _gf(mesh, 1)
    _random(gf, mesh, seed=7)
    ref = ngs.GridFunction(fes)
    ref.vec.data = gf.vec
    _joshaghani_order1(ref, -1, 1)
    stats = BoundLimiter(mesh, fes, (-1.0, 1.0), 1).apply(gf)
    assert stats.n_limited > 0 and stats.n_mean_clipped == 0
    assert np.allclose(gf.vec.FV().NumPy(), ref.vec.FV().NumPy(), rtol=0, atol=1e-13)


def test_works_on_product_space_component(mesh):
    fes = ngs.FESpace([fixed_l2(mesh, order=2), fixed_l2(mesh, order=2)])
    s = ngs.GridFunction(fes)
    s.components[1].Set(_step())
    other = s.components[0].vec.FV().NumPy().copy()
    lim = BoundLimiter(mesh, fes.components[1], (-1.0, 1.0), 2)
    assert lim.apply(s.components[1]).n_limited > 0
    assert _checkpoint_values(lim, s.components[1], mesh).max() <= 1 + 1e-12
    assert np.array_equal(s.components[0].vec.FV().NumPy(), other)
    assert lim.apply(s.components[1]).max_before <= 1 + 1e-12


@pytest.mark.parametrize("value", [-1.01, 1.01])
def test_impossible_mass_leaves_field_untouched(mesh, value):
    fes, gf = _gf(mesh, 2)
    gf.Set(value)
    before = gf.vec.FV().NumPy().copy()
    with pytest.raises(ValueError, match="mass"):
        BoundLimiter(mesh, fes).apply(gf)
    np.testing.assert_array_equal(gf.vec.FV().NumPy(), before)


def test_limited_bubble_advances_conservatively():
    from phasefield_dg import ic
    from phasefield_dg.config import Config
    from phasefield_dg.models import ModelAGG

    cfg = Config()
    model = ModelAGG(cfg)
    mesh = ngs.Mesh(str(ROOT / "tests/regression/bubble.vol"))
    fes = model.spaces(mesh)
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    ic.apply(model, s, sold, mesh, cfg)
    c = s.components[model.c_index]
    initial = c.vec.FV().NumPy().copy()
    mass = ngs.Integrate(c, mesh)
    # The regression suite independently compares a fresh run with this snapshot.
    with np.load(ROOT / "tests/regression/chns_agg_bubble_limited.npz") as data:
        accepted = data["dt_hist"][:, 1].sum()
        assert accepted >= 2
        assert len(data["lim_mass"]) == accepted
        assert np.max(np.abs(data["lim_mass"])) < 1e-14
        assert np.all(data["lim_counts"][:, 0] > 0)
        s.vec.FV().NumPy()[:] = data["s"]
    assert np.linalg.norm(c.vec.FV().NumPy() - initial) > 1e-6
    assert abs(ngs.Integrate(c, mesh) - mass) < 1e-12
    values = _checkpoint_values(BoundLimiter(mesh, c.space), c, mesh)
    assert values.min() >= -1 - 1e-12 and values.max() <= 1 + 1e-12
