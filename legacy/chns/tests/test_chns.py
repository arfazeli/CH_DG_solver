"""
Tests for the CHNS DG solver.

Run with:
    cd CHNS_DG_solver
    pytest tests/ -v

Test groups:
    1  TestModelRestriction — ModelH raises on mismatched rho / eta
    2  TestMassMatrix       — b assembles correctly, c-block is consistent
    3  TestSmokeStep        — one adaptive step doesn't blow up (zero-velocity IC)
    4  TestMassConservation — integral(c) is preserved over multiple steps
"""

import math
import os
import sys

import numpy as np
import pytest

# Make sure the project root is on the path regardless of where pytest is run from.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ngsolve as ngs
from netgen.geom2d import unit_square

import user_settings as params
from weakform import ModelH, ModelAGG


# ============================================================
#  Shared fixtures
# ============================================================

@pytest.fixture(scope="module")
def coarse_mesh():
    """A very coarse unit-square mesh for fast tests."""
    return ngs.Mesh(unit_square.GenerateMesh(maxh=0.3))


@pytest.fixture(scope="module")
def chns_fes(coarse_mesh):
    """Product FESpace [HDiv, L2, L2, L2] matching the solver layout."""
    k  = params.order
    Vu = ngs.HDiv(coarse_mesh, order=k,     dgjumps=True,
                  dirichlet="left|right|bottom|top")
    Vp = ngs.L2  (coarse_mesh, order=k - 1, dgjumps=True)
    Vc = ngs.L2  (coarse_mesh, order=k,     dgjumps=True)
    Vm = ngs.L2  (coarse_mesh, order=k,     dgjumps=True)
    return ngs.FESpace([Vu, Vp, Vc, Vm])


@pytest.fixture(scope="module")
def dt_param():
    return ngs.Parameter(params.dt_init)


# ============================================================
#  Test group 2 — Model restriction check
# ============================================================

class TestModelRestriction:
    """ModelH._check_model_restriction() must raise when rho or eta differ."""

    def test_raises_on_mismatched_density(self, chns_fes, coarse_mesh, dt_param):
        orig = params.rho2
        params.rho2 = params.rho1 * 2.0
        try:
            model = ModelH(chns_fes, coarse_mesh, dt_param)
            with pytest.raises(Exception, match="rho1 == rho2"):
                model.build_wf()
        finally:
            params.rho2 = orig

    def test_raises_on_mismatched_viscosity(self, chns_fes, coarse_mesh, dt_param):
        orig = params.eta2
        params.eta2 = params.eta1 * 2.0
        try:
            model = ModelH(chns_fes, coarse_mesh, dt_param)
            with pytest.raises(Exception, match="eta1 == eta2"):
                model.build_wf()
        finally:
            params.eta2 = orig

    def test_succeeds_with_matched_params(self, chns_fes, coarse_mesh, dt_param):
        """build_wf() must return a dict with keys 'a' and 'b' when params match."""
        # Ensure matched (user_settings defaults are already matched)
        orig_rho2, orig_eta2 = params.rho2, params.eta2
        params.rho2 = params.rho1
        params.eta2 = params.eta1
        try:
            forms = ModelH(chns_fes, coarse_mesh, dt_param).build_wf()
            assert set(forms.keys()) == {"a", "b"}
        finally:
            params.rho2 = orig_rho2
            params.eta2 = orig_eta2


# ============================================================
#  Test group 3 — Mass matrix
# ============================================================

class TestMassMatrix:
    """Verify that the mass matrix b is assembled correctly.

    Key identity (c-block):
        gf_c.T @ b.mat @ gf_c == Integrate(c * c, mesh)
    when gf_c is a smooth L2 function and all other components are zero.
    For c = 1 everywhere:
        1.T @ M_c @ 1 == area(mesh) == 1.0
    """

    @pytest.fixture(scope="class")
    def model_h_forms(self, chns_fes, coarse_mesh, dt_param):
        """Assembled ModelH weak forms (shared across tests in this class)."""
        orig_rho2, orig_eta2 = params.rho2, params.eta2
        params.rho2 = params.rho1
        params.eta2 = params.eta1
        forms = ModelH(chns_fes, coarse_mesh, dt_param).build_wf()
        params.rho2 = orig_rho2
        params.eta2 = orig_eta2
        return forms

    def test_b_matrix_is_nonempty(self, model_h_forms):
        """b.mat should have nonzero entries after assembly."""
        b = model_h_forms["b"]
        assert b.mat.nze > 0, "b.mat has no nonzero entries"

    def test_c_block_mass_equals_mesh_area(self, chns_fes, coarse_mesh, model_h_forms):
        """Setting c = 1, all others = 0: v.T @ b.mat @ v == integral(1) = 1.0."""
        b  = model_h_forms["b"]
        gf = ngs.GridFunction(chns_fes)
        gf.vec[:] = 0.0
        gf.components[2].Set(ngs.CoefficientFunction(1.0))

        vTbv = ngs.InnerProduct(gf.vec, b.mat * gf.vec)
        area = ngs.Integrate(ngs.CoefficientFunction(1.0), coarse_mesh)

        assert abs(vTbv - area) < 1e-10, \
            f"c-block mass matrix sum = {vTbv}, expected mesh area = {area}"

    def test_b_is_positive_semidefinite(self, chns_fes, model_h_forms):
        """v.T @ b.mat @ v >= 0 for several random vectors."""
        b   = model_h_forms["b"]
        gf  = ngs.GridFunction(chns_fes)
        rng = np.random.default_rng(seed=0)

        for _ in range(10):
            gf.vec.FV().NumPy()[:] = rng.standard_normal(len(gf.vec))
            vTbv = ngs.InnerProduct(gf.vec, b.mat * gf.vec)
            assert vTbv >= -1e-10, \
                f"b.mat is not positive semi-definite: v.T @ b.mat @ v = {vTbv}"

    def test_agg_b_matrix_assembled(self, chns_fes, coarse_mesh, dt_param):
        """ModelAGG.build_wf() should also assemble b without error."""
        sold  = ngs.GridFunction(chns_fes)
        forms = ModelAGG(chns_fes, coarse_mesh, dt_param, sold).build_wf()
        assert forms["b"].mat.nze > 0, "AGG b.mat has no nonzero entries"


# ============================================================
#  Test group 4 — Smoke test: one adaptive step with zero-velocity IC
# ============================================================

class TestSmokeStep:
    """Verify the solver completes one adaptive time step without crashing.

    The block IC sets u = 0 and a smooth c profile.  With g = 0 (set
    temporarily) and no gravity body force, the only dynamics come from
    the Korteweg coupling.  The test checks:
      - Newton converges (step accepted or rejected, but no exception)
      - c stays bounded in [-1.5, 1.5] after a successful step
    """

    def test_one_step_completes(self, coarse_mesh):
        from chns import CHNSSolver
        from ic_bc import set_initial_conditions

        # Temporarily disable gravity so u=0 is closer to a steady state
        orig_g     = params.g
        orig_ic    = params.IC_TYPE
        orig_model = params.model
        orig_rho2  = params.rho2
        orig_eta2  = params.eta2
        params.g       = 0.0
        params.IC_TYPE = "block"
        params.model   = "H"
        params.rho2    = params.rho1
        params.eta2    = params.eta1

        try:
            chns = CHNSSolver(coarse_mesh)
            set_initial_conditions(chns)

            # Sanity: initial velocity should be near zero
            u_norm_init = math.sqrt(
                ngs.Integrate(
                    ngs.InnerProduct(chns.s.components[0],
                                     chns.s.components[0]),
                    coarse_mesh
                )
            )
            assert u_norm_init < 1e-12, \
                f"Initial ||u||_L2 = {u_norm_init}, expected ~0 after IC"

            # Run one adaptive step (may be accepted or rejected — either is fine)
            dt = params.dt_init
            accepted, dt_new, local_err, _ = chns.adaptive_step(dt)

            if accepted:
                # c should remain in a physically reasonable range
                c_gf   = chns.s.components[2]
                c_vals = c_gf.vec.FV().NumPy()
                assert c_vals.min() > -1.6, \
                    f"c undershot: min(c) = {c_vals.min()}"
                assert c_vals.max() <  1.6, \
                    f"c overshot: max(c) = {c_vals.max()}"

        finally:
            params.g       = orig_g
            params.IC_TYPE = orig_ic
            params.model   = orig_model
            params.rho2    = orig_rho2
            params.eta2    = orig_eta2


# ============================================================
#  Test group 5 — Mass conservation (spinodal IC, ModelH)
# ============================================================

class TestMassConservation:
    """integral(c) must be conserved across time steps.

    Proof sketch: testing the c-equation with r = 1 (constant) eliminates
    all DG facet terms (Jump(1) = 0, grad(1) = 0) and the bulk diffusion
    term via integration by parts with Neumann BCs.  The only surviving
    term is the time derivative, so integral(c_new) = integral(c_old)
    up to the Newton residual O(newton_tol).

    We run 3 accepted adaptive steps and check that the total drift in
    integral(c) is below 1e-5.
    """

    def test_c_mass_conserved_over_steps(self, coarse_mesh):
        from chns import CHNSSolver
        from ic_bc import set_initial_conditions

        orig_g     = params.g
        orig_ic    = params.IC_TYPE
        orig_model = params.model
        orig_rho2  = params.rho2
        orig_eta2  = params.eta2
        params.g       = 0.0          # no gravity (keeps velocity small)
        params.IC_TYPE = "spinodal"
        params.model   = "H"
        params.rho2    = params.rho1
        params.eta2    = params.eta1

        try:
            chns = CHNSSolver(coarse_mesh)
            set_initial_conditions(chns)

            c_init = ngs.Integrate(chns.s.components[2], coarse_mesh)

            dt          = params.dt_init
            accepted    = 0
            max_steps   = 15          # enough attempts to get 3 accepted steps

            for _ in range(max_steps):
                if accepted >= 3:
                    break
                step_accepted, dt_new, _, _ = chns.adaptive_step(dt)
                dt = dt_new
                if step_accepted:
                    accepted += 1

            assert accepted >= 3, \
                (f"Could not complete 3 accepted steps within {max_steps} attempts "
                 f"(accepted = {accepted})")

            c_final = ngs.Integrate(chns.s.components[2], coarse_mesh)

            drift = abs(c_final - c_init)
            assert drift < 1e-5, \
                (f"Mass conservation violated after {accepted} steps: "
                 f"integral(c) drifted by {drift:.2e}  "
                 f"(initial = {c_init:.6f}, final = {c_final:.6f})")

        finally:
            params.g       = orig_g
            params.IC_TYPE = orig_ic
            params.model   = orig_model
            params.rho2    = orig_rho2
            params.eta2    = orig_eta2
