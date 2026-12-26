import numpy as np
import ngsolve as ngs
import pytest

from phasefield_dg import ic, newton
from phasefield_dg.config import Config, PhysicsConfig, load_yaml
from phasefield_dg.models import CHModel, get_model

from conftest import square_mesh


@pytest.fixture
def mesh():
    return square_mesh(0.25)


def _cfg(model="CH"):
    return Config(physics=PhysicsConfig(model=model))


def test_get_model():
    assert isinstance(get_model(_cfg("CH")), CHModel)
    with pytest.raises(ValueError):
        get_model(_cfg("XYZ"))


def test_spaces(mesh):
    fes = CHModel(_cfg()).spaces(mesh)
    assert len(fes.components) == 2
    assert all(V.globalorder == 2 for V in fes.components)


def test_forms_read_dt_through_parameter(mesh):
    model = CHModel(_cfg())
    fes = model.spaces(mesh)
    s = ngs.GridFunction(fes)
    ic.random_binary(s, mesh, seed=1)
    dt = ngs.Parameter(1e-6)
    a, b = model.forms(fes, dt, s)
    assert b.mat.nze > 0
    out = s.vec.CreateVector()
    a.Apply(s.vec, out)
    before = out.FV().NumPy().copy()
    dt.Set(1e-3)
    a.Apply(s.vec, out)
    assert not np.allclose(before, out.FV().NumPy())


def test_newton_options(mesh):
    cfg = _cfg()
    model = CHModel(cfg)
    assert model.newton_options(model.spaces(mesh)) == dict(
        tol=cfg.time_stepping.newton_tol, maxits=cfg.time_stepping.newton_maxits,
        components=None, freeze_jacobian=False, freedofs=None, inverse="")


def test_symmetric_system_without_convection(mesh):
    """Without convection the matrix is symmetric and Cholesky matches the default solver."""
    model = CHModel(Config(physics=PhysicsConfig(model="CH", velocity=(0.0, 0.0))))
    fes = model.spaces(mesh)
    options = model.newton_options(fes) | {"tol": 1e-9, "maxits": 10}
    assert options["inverse"] == "sparsecholesky"
    results = []
    for inverse in ("sparsecholesky", ""):
        s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
        s.components[0].Set(0.35 + 0.05 * ngs.sin(9 * ngs.x) * ngs.y)
        sold.vec.data = s.vec
        a, b = model.forms(fes, ngs.Parameter(1e-6), sold)
        assert newton.solve(s, sold, a, b, **options | {"inverse": inverse}).converged
        results.append(s.vec.FV().NumPy().copy())
    np.testing.assert_allclose(*results, rtol=0, atol=1e-12 * np.abs(results[0]).max())
    x, y, ax, ay = (s.vec.CreateVector() for _ in range(4))
    x.SetRandom()
    y.SetRandom()
    ax.data = a.mat * x + b.mat * x
    ay.data = a.mat * y + b.mat * y
    assert ngs.InnerProduct(ax, y) == pytest.approx(ngs.InnerProduct(ay, x), rel=1e-10)


def test_velocity_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("velocity: [1, 0.5]\n")
    assert load_yaml(p).physics.velocity == (1.0, 0.5)
    p.write_text("velocity: abc\n")
    with pytest.raises(ValueError, match="velocity"):
        load_yaml(p)


def test_random_binary(mesh):
    fes = CHModel(_cfg()).spaces(mesh)
    s1, s2 = ngs.GridFunction(fes), ngs.GridFunction(fes)
    s1.components[1].Set(1.0)
    ic.random_binary(s1, mesh, seed=42)
    ic.random_binary(s2, mesh, seed=42)
    assert np.array_equal(s1.vec.FV().NumPy(), s2.vec.FV().NumPy())
    c = s1.components[0].vec.FV().NumPy().reshape(mesh.ne, -1)
    assert set(c[:, 0]) <= {0.0, 1.0}
    assert np.all(c[:, 1:] == 0.0)
    assert np.all(s1.components[1].vec.FV().NumPy() == 0.0)
