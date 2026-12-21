import numpy as np
import ngsolve as ngs
import pytest

from phasefield_dg import ic
from phasefield_dg.config import Config, PhysicsConfig
from phasefield_dg.models import ModelAGG, ModelH, get_model

from conftest import square_mesh


@pytest.fixture
def mesh():
    return square_mesh(0.25)


def _cfg(model, matched=True):
    phys = PhysicsConfig(model=model, eps_ch=0.05)
    if matched:
        phys.rho2, phys.eta2 = phys.rho1, phys.eta1
    return Config(physics=phys)


def test_get_model():
    assert isinstance(get_model(_cfg("H")), ModelH)
    assert isinstance(get_model(_cfg("AGG")), ModelAGG)
    assert ModelH.reassemble_b is False and ModelAGG.reassemble_b is True


def test_model_h_rejects_mismatched_phases(mesh):
    model = ModelH(_cfg("H", matched=False))
    fes = model.spaces(mesh)
    with pytest.raises(ValueError):
        model.forms(fes, ngs.Parameter(1e-4), ngs.GridFunction(fes))


def test_spaces(mesh):
    fes = ModelH(_cfg("H")).spaces(mesh)
    assert len(fes.components) == 4
    assert [V.globalorder for V in fes.components] == [2, 1, 2, 2]
    assert isinstance(fes.components[0], ngs.HDiv)
    free = fes.FreeDofs()
    assert free.NumSet() < len(free)  # velocity boundary dofs are Dirichlet


def test_forms_and_options(mesh):
    cfg = _cfg("AGG", matched=False)
    model = ModelAGG(cfg)
    fes = model.spaces(mesh)
    a, b = model.forms(fes, ngs.Parameter(1e-4), ngs.GridFunction(fes))
    assert b.mat.nze > 0
    ts = cfg.time_stepping
    opts = model.newton_options(fes)
    assert {k: v for k, v in opts.items() if k != "freedofs"} == dict(
        tol=ts.newton_tol, maxits=ts.newton_maxits, components=(0, 2), freeze_jacobian=True)
    assert str(opts["freedofs"]) == str(fes.FreeDofs())
    assert model.error_tolerances() == {0: ts.local_tol_u, 2: ts.local_tol}


def test_h_and_agg_agree_for_matched_phases(mesh):
    fes = ModelH(_cfg("H")).spaces(mesh)
    s = ngs.GridFunction(fes)
    s.vec.FV().NumPy()[:] = np.random.default_rng(0).uniform(-1, 1, fes.ndof)
    out = []
    for model in (ModelH(_cfg("H")), ModelAGG(_cfg("AGG"))):
        a, _ = model.forms(fes, ngs.Parameter(1e-3), s)
        r = s.vec.CreateVector()
        a.Apply(s.vec, r)
        out.append(r.FV().NumPy().copy())
    np.testing.assert_allclose(out[1], out[0], rtol=1e-12, atol=1e-12 * np.abs(out[0]).max())


@pytest.mark.parametrize("name", ["spinodal", "block", "perturbed_interface", "bubble"])
def test_ic(name):
    mesh = square_mesh(0.1)  # coarser meshes overshoot near tanh tails
    cfg = _cfg("H")
    cfg.initial_condition.bubble_x = cfg.initial_condition.bubble_y = 0.5
    cfg.initial_condition.bubble_r = 0.2
    cfg.initial_condition.type = name
    model = ModelH(cfg)
    fes = model.spaces(mesh)
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    ic.apply(model, s, sold, mesh, cfg)
    c = s.components[2]
    # points away from the diffuse interfaces (projection may overshoot near them)
    points = [(0.05, 0.05), (0.95, 0.95), (0.05, 0.95), (0.95, 0.05)]
    values = [c(mesh(x, y)) for x, y in points]
    for val in values:
        assert -1.0 - 1e-12 <= val <= 1.0 + 1e-12
    # the expected phase at each point, so an IC that sets nothing fails
    expected = {
        "block": (1, -1, -1, -1),                # c = +1 in the lower-left quadrant
        "perturbed_interface": (-1, 1, 1, -1),   # c = +1 above y = 0.5
        "bubble": (1, 1, 1, 1),                  # corners lie outside the bubble
    }
    if name in expected:
        np.testing.assert_allclose(values, expected[name], atol=1e-3)
    else:  # spinodal: cell averages within mean +- noise, and not all equal
        icfg = cfg.initial_condition
        for val in values:
            assert abs(val - icfg.spinodal_mean) <= icfg.spinodal_noise + 1e-12
        assert max(values) - min(values) > 1e-3
    np.testing.assert_array_equal(sold.vec.FV().NumPy(), s.vec.FV().NumPy())


def test_agg_mass_tracks_previous_phase(mesh):
    model = ModelAGG(_cfg("AGG", matched=False))
    fes = model.spaces(mesh)
    old, velocity = ngs.GridFunction(fes), ngs.GridFunction(fes)
    _, b = model.forms(fes, ngs.Parameter(1e-4), old)
    velocity.components[0].Set(ngs.CF((1, 0)))
    phys = model.cfg.physics
    for phase, density in [(-1, phys.rho1), (1, phys.rho2), (-1.01, phys.rho1)]:
        old.components[2].Set(phase)
        b.Assemble()
        assert ngs.InnerProduct(velocity.vec, b.mat * velocity.vec) == pytest.approx(density)


def test_agg_transport_does_no_work_for_continuous_velocity(mesh):
    cfg = _cfg("AGG", matched=False)
    cfg.discretisation.order = 3
    cfg.physics.g = cfg.physics.eta1 = cfg.physics.eta2 = 0
    model = ModelAGG(cfg)
    fes = model.spaces(mesh)
    state, velocity = ngs.GridFunction(fes), ngs.GridFunction(fes)
    # Curl of x(1-x)y(1-y) has zero divergence and zero normal trace.
    x, y = ngs.x - 0.5, ngs.y - 0.5
    state.components[0].Set(ngs.CF((-2 * y * (0.25 - x*x), 2 * x * (0.25 - y*y))))
    state.components[2].Set(16 * x * y * (y*y - x*x))
    velocity.components[0].vec.data = state.components[0].vec
    a, _ = model.forms(fes, ngs.Parameter(1), state)
    residual = state.vec.CreateVector()
    a.Apply(state.vec, residual)
    assert ngs.InnerProduct(velocity.vec, residual) == pytest.approx(0, abs=1e-12)


def test_repeated_spaces_preserve_mesh_and_cell_order():
    model = ModelAGG(_cfg("AGG", matched=False))
    for _ in range(100):
        mesh = square_mesh(0.005, 0.05, 0.1)
        elements = mesh.ngmesh.Elements2D().NumPy()
        before = {key: elements[key].copy() for key in elements.dtype.names}
        points = [v.point for v in mesh.vertices]
        boundaries = mesh.GetBoundaries()
        fes = model.spaces(mesh)
        if ngs.__version__ == "6.2.2404-51-gaa4ae2b4e":
            assert mesh.levels == 2  # no cells split, bypass first-level prolongation
        after = mesh.ngmesh.Elements2D().NumPy()
        for key, values in before.items():
            np.testing.assert_array_equal(after[key], values)
        assert points == [v.point for v in mesh.vertices]
        assert boundaries == mesh.GetBoundaries()
        for space, n in zip(fes.components[1:], (3, 6, 6)):
            assert space.ndof == n * mesh.ne
            assert space.GetDofNrs(ngs.ElementId(ngs.VOL, 1)) == tuple(range(n, 2 * n))
