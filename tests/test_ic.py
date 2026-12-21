import ngsolve as ngs
import numpy as np
import pytest

from phasefield_dg import ic
from phasefield_dg.config import Config, PhysicsConfig
from phasefield_dg.models import get_model

from conftest import square_mesh

NAMES = ["random", "spinodal", "block", "perturbed_interface", "bubble"]
# points away from the diffuse interfaces (projection may overshoot near them)
POINTS = [(0.05, 0.05), (0.95, 0.95), (0.05, 0.95), (0.95, 0.05)]
EXPECTED_PHI = {  # phase profile phi in [-1, 1] at POINTS
    "block": (1, -1, -1, -1),
    "perturbed_interface": (-1, 1, 1, -1),
    "bubble": (1, 1, 1, 1),
}


@pytest.fixture
def mesh():
    return square_mesh(0.1)


def _setup(model_name, ic_name, mesh):
    phys = PhysicsConfig(model=model_name, eps_ch=0.05)
    phys.rho2, phys.eta2 = phys.rho1, phys.eta1
    cfg = Config(physics=phys)
    icfg = cfg.initial_condition
    icfg.type = ic_name
    icfg.bubble_x = icfg.bubble_y = 0.5
    icfg.bubble_r = 0.2
    model = get_model(cfg)
    fes = model.spaces(mesh)
    return cfg, model, ngs.GridFunction(fes), ngs.GridFunction(fes)


@pytest.mark.parametrize("name", ["bubble", "perturbed_interface"])
def test_ch_thin_interface_is_finite(mesh, name):
    cfg = Config(physics=PhysicsConfig(model="CH"))
    cfg.initial_condition.type = name
    model = get_model(cfg)
    fes = model.spaces(mesh)
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    ic.apply(model, s, sold, mesh, cfg)
    assert np.isfinite(s.vec.FV().NumPy()).all()
    np.testing.assert_array_equal(sold.vec.FV().NumPy(), s.vec.FV().NumPy())
    assert s.components[0](mesh(0.9, 0.9)) == pytest.approx(1.0)
    if name == "perturbed_interface":
        assert s.components[0](mesh(0.9, 0.1)) == pytest.approx(0.0)


def test_registry_keys():
    assert set(ic.REGISTRY) == set(NAMES)


def test_unknown_name_raises(mesh):
    cfg, model, s, sold = _setup("CH", "nope", mesh)
    with pytest.raises(ValueError, match="bubble"):
        ic.apply(model, s, sold, mesh, cfg)


def test_name_is_case_insensitive(mesh):
    cfg, model, s, sold = _setup("H", "  Bubble ", mesh)
    ic.apply(model, s, sold, mesh, cfg)
    assert s.components[model.c_index](mesh(0.05, 0.05)) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("model_name", ["CH", "H", "AGG"])
@pytest.mark.parametrize("ic_name", NAMES)
def test_ic(model_name, ic_name, mesh):
    cfg, model, s, sold = _setup(model_name, ic_name, mesh)
    ic.apply(model, s, sold, mesh, cfg)
    lo, hi = model.bounds
    to_c = lambda phi: lo + (hi - lo) * (np.asarray(phi, float) + 1) / 2

    c = s.components[model.c_index]
    values = np.array([c(mesh(x, y)) for x, y in POINTS])
    assert np.all(values >= lo - 1e-12) and np.all(values <= hi + 1e-12)

    icfg = cfg.initial_condition
    if ic_name in EXPECTED_PHI:
        np.testing.assert_allclose(values, to_c(EXPECTED_PHI[ic_name]), atol=1e-3)
    elif ic_name == "spinodal":
        mean = to_c(icfg.spinodal_mean)
        noise = icfg.spinodal_noise * (hi - lo) / 2
        assert np.all(np.abs(values - mean) <= noise + 1e-12)
        assert values.max() - values.min() > 1e-4
    else:  # random: each point sits in a cell whose average is one of the bounds
        assert all(min(abs(v - lo), abs(v - hi)) < 1e-12 for v in values)

    for i, name in enumerate(model.components):
        if i == model.c_index or (name == "mu" and model_name != "CH"):
            continue
        assert not np.any(s.components[i].vec.FV().NumPy()), name
    np.testing.assert_array_equal(sold.vec.FV().NumPy(), s.vec.FV().NumPy())


def test_ch_random_matches_random_binary(mesh):
    cfg, model, s, sold = _setup("CH", "random", mesh)
    ic.apply(model, s, sold, mesh, cfg)
    ref = ngs.GridFunction(s.space)
    ic.random_binary(ref, mesh, seed=42)
    np.testing.assert_array_equal(s.vec.FV().NumPy(), ref.vec.FV().NumPy())


@pytest.mark.parametrize("model_name", ["H", "AGG"])
def test_chns_random_cell_averages_are_plus_minus_one(model_name, mesh):
    cfg, model, s, sold = _setup(model_name, "random", mesh)
    ic.apply(model, s, sold, mesh, cfg)
    vec = s.components[model.c_index].vec.FV().NumPy()
    dof_per_el = len(vec) // mesh.ne
    avgs = vec[::dof_per_el]
    assert set(np.unique(avgs)) == {-1.0, 1.0}
    rest = np.delete(vec, np.arange(0, len(vec), dof_per_el))
    assert not np.any(rest)
