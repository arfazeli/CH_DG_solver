import math

import numpy as np
import ngsolve as ngs
import pytest

from phasefield_dg import ic, newton
from phasefield_dg.config import Config, PhysicsConfig, TimeSteppingConfig
from phasefield_dg.models import CHModel
from phasefield_dg.stepping import AdaptiveStepDoubling, FixedStep

from conftest import square_mesh

TAU = 1e-6
NEWTON = dict(tol=1e-8, maxits=50, components=None, freeze_jacobian=False, freedofs=None)


@pytest.fixture
def problem():
    mesh = square_mesh(0.25)
    model = CHModel(Config(physics=PhysicsConfig(model="CH"),
                           time_stepping=TimeSteppingConfig(tau=TAU)))
    fes = model.spaces(mesh)
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    ic.random_binary(s, mesh, seed=3)
    sold.vec.data = s.vec
    dt = ngs.Parameter(TAU)
    a, b = model.forms(fes, dt, sold)
    return mesh, s, sold, a, b, dt


def _adaptive(problem, tolerances, **newton_overrides):
    mesh, s, sold, a, b, dt = problem
    return AdaptiveStepDoubling(s, sold, a, b, dt, mesh,
                                newton_options={**NEWTON, **newton_overrides},
                                tolerances=tolerances, dt_min=1e-9, dt_max=1e-5,
                                taskmanager=False)


def test_fixed_step_matches_hand_loop(problem):
    mesh, s, sold, a, b, dt = problem
    start = s.vec.FV().NumPy().copy()
    for _ in range(3):
        sold.vec.data = s.vec
        newton.solve(s, sold, a, b, **NEWTON)
    ref = s.vec.FV().NumPy().copy()

    s.vec.FV().NumPy()[:] = start
    stepper = FixedStep(s, sold, a, b, dt, newton_options=NEWTON)
    for _ in range(3):
        r = stepper.step(TAU)
        assert r.accepted and r.dt_new == TAU and r.errors == () and r.its > 0
    assert np.array_equal(s.vec.FV().NumPy(), ref)


def test_adaptive_rejects_on_tight_tolerance(problem):
    s = problem[1]
    before = s.vec.FV().NumPy().copy()
    stepper = _adaptive(problem, {0: 1e-30})
    rec = stepper.limiter = _Recorder()
    r = stepper.step(TAU)
    assert not r.accepted
    assert rec.calls == []
    assert np.array_equal(problem[2].vec.FV().NumPy(), before)
    assert r.dt_new >= stepper.dt_min
    assert len(r.errors) == 2 and not any(map(math.isnan, r.errors))
    assert np.array_equal(s.vec.FV().NumPy(), before)


def test_adaptive_accepts_on_loose_tolerance(problem):
    s = problem[1]
    before = s.vec.FV().NumPy().copy()
    stepper = _adaptive(problem, {0: 1e30})
    r = stepper.step(TAU)
    assert r.accepted and r.dt_new <= stepper.dt_max
    assert len(r.newton) == 3 and r.its == sum(n.its for n in r.newton)
    assert not np.array_equal(s.vec.FV().NumPy(), before)


def test_adaptive_newton_failure(problem):
    s = problem[1]
    before = s.vec.FV().NumPy().copy()
    stepper = _adaptive(problem, {0: 1.0}, tol=1e-30, maxits=1)
    r = stepper.step(TAU)
    assert not r.accepted
    assert len(r.errors) == 2 and all(map(math.isnan, r.errors))
    assert r.dt_new == max(0.5 * TAU, stepper.dt_min)
    assert np.array_equal(s.vec.FV().NumPy(), before)


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, s):
        self.calls.append(s.vec.FV().NumPy().copy())


def test_limiter_none_is_default(problem):
    mesh, s, sold, a, b, dt = problem
    start = s.vec.FV().NumPy().copy()
    FixedStep(s, sold, a, b, dt, newton_options=NEWTON).step(TAU)
    ref = s.vec.FV().NumPy().copy()
    s.vec.FV().NumPy()[:] = start
    FixedStep(s, sold, a, b, dt, newton_options=NEWTON, limiter=None).step(TAU)
    assert np.array_equal(s.vec.FV().NumPy(), ref)

    s.vec.FV().NumPy()[:] = start
    AdaptiveStepDoubling(s, sold, a, b, dt, mesh, newton_options=NEWTON, tolerances={0: 1e30},
                         dt_min=1e-9, dt_max=1e-5, taskmanager=False).step(TAU)
    ref = s.vec.FV().NumPy().copy()
    s.vec.FV().NumPy()[:] = start
    AdaptiveStepDoubling(s, sold, a, b, dt, mesh, newton_options=NEWTON, tolerances={0: 1e30},
                         dt_min=1e-9, dt_max=1e-5, taskmanager=False, limiter=None).step(TAU)
    assert np.array_equal(s.vec.FV().NumPy(), ref)


def test_fixed_step_limiter_after_converged_solve(problem):
    mesh, s, sold, a, b, dt = problem
    start = s.vec.FV().NumPy().copy()
    rec = _Recorder()
    r = FixedStep(s, sold, a, b, dt, newton_options=NEWTON, limiter=rec).step(TAU)
    assert r.accepted and len(rec.calls) == 1
    assert np.array_equal(rec.calls[0], s.vec.FV().NumPy())
    assert not np.array_equal(rec.calls[0], start)

    before = s.vec.FV().NumPy().copy()
    rec = _Recorder()
    r = FixedStep(s, sold, a, b, dt, newton_options={**NEWTON, "tol": 1e-30, "maxits": 1},
                  limiter=rec).step(TAU)
    assert not r.accepted and rec.calls == []
    assert np.array_equal(s.vec.FV().NumPy(), before)


def test_adaptive_limiter_only_after_acceptance(problem):
    mesh, s, sold, a, b, dt = problem
    rec = _Recorder()
    stepper = _adaptive(problem, {0: 1e30})
    stepper.limiter = rec
    r = stepper.step(TAU)
    assert r.accepted and len(rec.calls) == 1
    assert np.array_equal(rec.calls[-1], s.vec.FV().NumPy())
    assert not np.array_equal(rec.calls[0], stepper._gf_full.vec.FV().NumPy())

    rec = _Recorder()
    stepper = _adaptive(problem, {0: 1.0}, tol=1e-30, maxits=1)
    stepper.limiter = rec
    assert not stepper.step(TAU).accepted and rec.calls == []


def test_adaptive_limiter_changes_state(problem):
    """The limiter affects only the accepted solution, leaving the estimator alone."""
    mesh, s, sold, a, b, dt = problem
    stepper = _adaptive(problem, {0: 1e30})
    start = s.vec.FV().NumPy().copy()
    ref = stepper.step(TAU)
    s.vec.FV().NumPy()[:] = start
    stepper.limiter = lambda st: st.components[0].vec.FV().NumPy().__setitem__(slice(None), 0.25)
    result = stepper.step(TAU)
    assert result.accepted and result.errors == ref.errors and result.dt_new == ref.dt_new
    assert np.all(s.components[0].vec.FV().NumPy() == 0.25)
    assert not np.all(stepper._gf_full.components[0].vec.FV().NumPy() == 0.25)


@pytest.mark.parametrize("adaptive", [True, False])
def test_limiter_failure_rolls_back(problem, adaptive):
    mesh, s, sold, a, b, dt = problem
    start = s.vec.FV().NumPy().copy()

    def impossible(state):
        state.vec[:] = 0
        raise ValueError("impossible mass")

    stepper = (_adaptive(problem, {0: 1e30}) if adaptive else
               FixedStep(s, sold, a, b, dt, newton_options=NEWTON))
    stepper.limiter = impossible
    with pytest.raises(ValueError, match="impossible mass"):
        stepper.step(TAU)
    for state in (s, sold):
        np.testing.assert_array_equal(state.vec.FV().NumPy(), start)
