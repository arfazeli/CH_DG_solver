import math

import numpy as np
import ngsolve as ngs
import pytest
from netgen.geom2d import SplineGeometry

from phasefield_dg import ic, newton
from phasefield_dg.config import Config, PhysicsConfig, TimeSteppingConfig
from phasefield_dg.models import CHModel
from phasefield_dg.stepping import AdaptiveStepDoubling, FixedStep

TAU = 1e-6
NEWTON = dict(tol=1e-8, maxits=50, components=None, freeze_jacobian=False, freedofs=None)


@pytest.fixture
def problem():
    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (1, 1), bcs=["bottom", "right", "top", "left"])
    mesh = ngs.Mesh(geo.GenerateMesh(maxh=0.25))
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
    r = stepper.step(TAU)
    assert not r.accepted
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
