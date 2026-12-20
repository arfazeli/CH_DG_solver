import numpy as np
import ngsolve as ngs
import pytest
from netgen.geom2d import unit_square

from phasefield_dg import ic
from phasefield_dg.config import Config, PhysicsConfig, load_yaml
from phasefield_dg.models import CHModel, get_model


@pytest.fixture(scope="module")
def mesh():
    return ngs.Mesh(unit_square.GenerateMesh(maxh=0.25))


def _cfg(model="CH"):
    return Config(physics=PhysicsConfig(model=model))


def test_get_model():
    assert isinstance(get_model(_cfg("CH")), CHModel)
    with pytest.raises(NotImplementedError):
        get_model(_cfg("H"))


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
        components=None, freeze_jacobian=False, freedofs=None)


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
