"""
Initial and boundary conditions for the CHNS solver (chns.py).

FESpace component layout:
  0  HDiv  u   -- velocity
  1  L2    p   -- pressure
  2  L2    c   -- phase field
  3  L2    mu  -- chemical potential

Select the initial condition via IC_TYPE in user_settings.py:

  IC_TYPE = "spinodal"
      Random cell-average noise around a mean value c_bar.  Many small
      domains nucleate and coarsen — maximum topological complexity.
      Parameters: IC_SPINODAL_MEAN, IC_SPINODAL_NOISE, IC_SPINODAL_SEED

  IC_TYPE = "block"
      Smooth block of phase c=+1 in the lower-left quadrant.
      c = 2*H(0.5-x)*H(0.5-y) - 1, H logistic Heaviside.
      Corners have finite curvature so the interface relaxes to circular.

  IC_TYPE = "perturbed_interface"
      Horizontal flat interface at y=0.5 perturbed by two sinusoidal modes:
        c = tanh(d(x,y) / (sqrt(2)*eps))
        d = y - 0.5 - A1*sin(n1*pi*x) - A2*cos(n2*pi*x)
      Parameters: IC_A1, IC_n1, IC_A2, IC_n2

Boundary conditions:
  Velocity  : no-slip  u = 0  on all four walls.
              Enforced weakly via Nitsche's method in weakform.py.
  Phase/mu  : natural Neumann  (nabla c.n = 0, nabla mu.n = 0)
              satisfied automatically by the DG formulation.
"""

from math import sqrt as msqrt

import numpy as np
import ngsolve as ngs
from helpers import tanh
import user_settings as params


def set_initial_conditions(solver : object) -> None:
    """Dispatch to the IC selected by params.IC_TYPE.

    Parameters
    ----------
    solver : CHNSSolver   must expose  s, sold, mesh, fes
    """
    ic = params.IC_TYPE.strip().lower()
    if ic == "spinodal":
        _ic_spinodal(solver)
    elif ic == "block":
        _ic_block(solver)
    elif ic == "perturbed_interface":
        _ic_perturbed_interface(solver)
    elif ic == "bubble":
        _ic_bubble(solver)
    else:
        raise ValueError(
            "Unknown IC_TYPE '{}'. Choose 'spinodal', 'block', "
            "'perturbed_interface', or 'bubble'.".format(params.IC_TYPE)
        )


# ===========================================================================
#  IC 1 — Spinodal decomposition
#
#  IC_TYPE = "spinodal"
#
#  Random cell-average perturbation around IC_SPINODAL_MEAN.
#  Only the cell-average DOF (index 0 per element) is randomised;
#  higher-order moments are left zero for a smooth starting field.
#  mu is initialised from the bulk equilibrium (sigma/eps)*(c^3 - c).
# ===========================================================================

def _ic_spinodal(solver):
    eps  = params.eps_ch
    sig  = params.sigma_hat
    mean = params.IC_SPINODAL_MEAN
    amp  = params.IC_SPINODAL_NOISE
    seed = params.IC_SPINODAL_SEED

    rng = np.random.default_rng(seed=seed)

    c_gf  = solver.s.components[2]
    mu_gf = solver.s.components[3]

    n_el       = solver.mesh.ne
    dof_per_el = len(c_gf.vec) // n_el

    c_vals  = c_gf.vec.FV().NumPy()
    mu_vals = mu_gf.vec.FV().NumPy()

    # Randomise only the cell-average DOF; higher moments stay zero
    for i in range(n_el):
        nn         = i * dof_per_el
        c_avg      = mean + amp * rng.uniform(-1.0, 1.0)
        c_vals[nn] = np.clip(c_avg, -1.0, 1.0)

    # mu from bulk part of equilibrium: (sigma/eps)*(c^3 - c)
    mu_vals[:] = (sig / eps) * (c_vals**3 - c_vals)

    _sync_sold(solver)
    print("IC set: spinodal  mean={:.3f}  noise={:.3f}  seed={}".format(
          mean, amp, seed))
    print("        mesh elements : {:d}".format(solver.mesh.ne))
    print("        total DOFs    : {:d}".format(solver.fes.ndof))


# ===========================================================================
#  IC 2 — Smooth block (lower-left quadrant)
#
#  IC_TYPE = "block"
#
#  c = 2*H(0.5-x)*H(0.5-y) - 1  where H is the logistic Heaviside
#  with half-width sqrt(2)*eps.  c ≈ +1 inside {x<0.5, y<0.5}.
# ===========================================================================

def _ic_block(solver):
    _w   = msqrt(2) * params.eps_ch
    Hx   = 1.0 / (1.0 + ngs.exp(2.0 * (ngs.x - 0.5) / _w))
    Hy   = 1.0 / (1.0 + ngs.exp(2.0 * (ngs.y - 0.5) / _w))
    c_ic = 2.0 * Hx * Hy - 1.0

    _set_cf_fields(solver, c_ic)
    print("IC set: block (lower-left quadrant)")
    print("        mesh elements : {:d}".format(solver.mesh.ne))
    print("        total DOFs    : {:d}".format(solver.fes.ndof))


# ===========================================================================
#  IC 3 — Perturbed horizontal interface
#
#  IC_TYPE = "perturbed_interface"
#
#  c = tanh(d / (sqrt(2)*eps))
#  d = y - 0.5 - A1*sin(n1*pi*x) - A2*cos(n2*pi*x)
#
#  Two-mode sinusoidal perturbation of a flat interface.  Nonlinear mode
#  interaction folds and can pinch off droplets over time.
# ===========================================================================

def _ic_perturbed_interface(solver):
    eps    = params.eps_ch
    sig    = params.sigma_hat
    A1, n1 = params.IC_A1, params.IC_n1
    A2, n2 = params.IC_A2, params.IC_n2

    d     = ngs.y - 0.5 - A1 * ngs.sin(n1 * ngs.pi * ngs.x) - A2 * ngs.cos(n2 * ngs.pi * ngs.x)
    c_ic  = tanh(d / (msqrt(2) * eps))
    mu_ic = (sig / eps) * (c_ic**3 - c_ic)

    _set_cf_fields(solver, c_ic, mu_ic)
    print("IC set: perturbed_interface  A1={} n1={}  A2={} n2={}".format(
          A1, n1, A2, n2))
    print("        mesh elements : {:d}".format(solver.mesh.ne))
    print("        total DOFs    : {:d}".format(solver.fes.ndof))


# ===========================================================================
#  IC 4 — Rising bubble
#
#  IC_TYPE = "bubble"
#
#  A single circular bubble of lighter fluid (c = -1, rho1) placed near the
#  bottom of the domain, surrounded by heavier fluid (c = +1, rho2).
#  The tanh profile resolves the diffuse interface:
#    d   = sqrt((x-x0)^2 + (y-y0)^2) - R   (signed distance, + outside)
#    c   = tanh(d / (sqrt(2)*eps))
#  Buoyancy drives the bubble upward when rho2 > rho1 (AGG model).
#  Parameters: IC_BUBBLE_X, IC_BUBBLE_Y, IC_BUBBLE_R
# ===========================================================================

def _ic_bubble(solver):
    eps  = params.eps_ch
    sig  = params.sigma_hat
    x0   = params.IC_BUBBLE_X
    y0   = params.IC_BUBBLE_Y
    R    = params.IC_BUBBLE_R

    r     = ngs.sqrt((ngs.x - x0)**2 + (ngs.y - y0)**2)
    d     = r - R
    c_ic  = tanh(d / (msqrt(2) * eps))
    mu_ic = (sig / eps) * (c_ic**3 - c_ic)

    _set_cf_fields(solver, c_ic, mu_ic)
    print("IC set: bubble  center=({:.3f},{:.3f})  R={:.4f}  diameter={:.4f}".format(
          x0, y0, R, 2*R))
    print("        interface width ~{:.4f}  (4*sqrt(2)*eps)".format(4*msqrt(2)*eps))
    print("        mesh elements : {:d}".format(solver.mesh.ne))
    print("        total DOFs    : {:d}".format(solver.fes.ndof))


# ===========================================================================
#  Shared helpers
# ===========================================================================

def _set_cf_fields(solver, c_ic, mu_ic=None):
    """Set fields from CoefficientFunctions; zero u and p; sync sold."""
    solver.s.components[2].Set(c_ic)
    solver.s.components[0].Set(ngs.CoefficientFunction((0.0, 0.0)))
    solver.s.components[1].Set(ngs.CoefficientFunction(0.0))
    solver.s.components[3].Set(mu_ic if mu_ic is not None
                               else ngs.CoefficientFunction(0.0))
    _sync_sold(solver)


def _sync_sold(solver):
    """Zero u/p, then copy s → sold (needed for the first Newton step)."""
    solver.s.components[0].Set(ngs.CoefficientFunction((0.0, 0.0)))
    solver.s.components[1].Set(ngs.CoefficientFunction(0.0))
    solver.sold.vec.data = solver.s.vec.data
