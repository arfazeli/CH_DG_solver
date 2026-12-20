"""Initial conditions."""

import logging
from math import sqrt as msqrt

import ngsolve as ngs
import numpy as np

from phasefield_dg.dg import tanh

log = logging.getLogger(__name__)


def random_binary(s, mesh, seed=42, c_index=0, mu_index=1):
    """Each element's cell average of c is independently 0 or 1; higher-order DOFs and mu are 0."""
    vec = s.components[c_index].vec.FV().NumPy()
    n_el = mesh.ne
    dof_per_el = len(vec) // n_el

    rng = np.random.default_rng(seed=seed)
    values = rng.integers(0, 2, size=n_el).astype(float)

    for i in range(n_el):
        vec[i * dof_per_el] = values[i]
        for k in range(1, dof_per_el):
            vec[i * dof_per_el + k] = 0.0

    s.components[mu_index].Set(0.0)
    log.debug("IC set: random per-element binary (%d elements)", n_el)


# ── CHNS initial conditions (port of legacy/chns/ic_bc.py) ───────────────────
# Product-space layout: 0 u (HDiv), 1 p, 2 c, 3 mu.

def spinodal(s, sold, mesh, cfg):
    """Random cell-average noise around spinodal_mean; mu from the bulk equilibrium."""
    eps  = cfg.physics.eps_ch
    sig  = cfg.physics.sigma_hat
    mean = cfg.initial_condition.spinodal_mean
    amp  = cfg.initial_condition.spinodal_noise
    seed = cfg.initial_condition.spinodal_seed

    rng = np.random.default_rng(seed=seed)

    c_gf  = s.components[2]
    mu_gf = s.components[3]

    n_el       = mesh.ne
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

    _sync_sold(s, sold)
    log.debug("IC set: spinodal  mean=%.3f  noise=%.3f  seed=%d  (%d elements)",
              mean, amp, seed, mesh.ne)


def block(s, sold, mesh, cfg):
    """Smooth block of c = +1 in the lower-left quadrant."""
    _w   = msqrt(2) * cfg.physics.eps_ch
    Hx   = 1.0 / (1.0 + ngs.exp(2.0 * (ngs.x - 0.5) / _w))
    Hy   = 1.0 / (1.0 + ngs.exp(2.0 * (ngs.y - 0.5) / _w))
    c_ic = 2.0 * Hx * Hy - 1.0

    _set_cf_fields(s, sold, c_ic)
    log.debug("IC set: block (lower-left quadrant)  (%d elements)", mesh.ne)


def perturbed_interface(s, sold, mesh, cfg):
    """Flat interface at y = 0.5 perturbed by two sinusoidal modes."""
    ic = cfg.initial_condition
    eps    = cfg.physics.eps_ch
    sig    = cfg.physics.sigma_hat
    A1, n1 = ic.a1, ic.n1
    A2, n2 = ic.a2, ic.n2

    d     = ngs.y - 0.5 - A1 * ngs.sin(n1 * ngs.pi * ngs.x) - A2 * ngs.cos(n2 * ngs.pi * ngs.x)
    c_ic  = tanh(d / (msqrt(2) * eps))
    mu_ic = (sig / eps) * (c_ic**3 - c_ic)

    _set_cf_fields(s, sold, c_ic, mu_ic)
    log.debug("IC set: perturbed_interface  A1=%s n1=%s  A2=%s n2=%s  (%d elements)",
              A1, n1, A2, n2, mesh.ne)


def bubble(s, sold, mesh, cfg):
    """Circular bubble (c = -1) of radius bubble_r at (bubble_x, bubble_y) in c = +1."""
    eps  = cfg.physics.eps_ch
    sig  = cfg.physics.sigma_hat
    x0   = cfg.initial_condition.bubble_x
    y0   = cfg.initial_condition.bubble_y
    R    = cfg.initial_condition.bubble_r

    r     = ngs.sqrt((ngs.x - x0)**2 + (ngs.y - y0)**2)
    d     = r - R
    c_ic  = tanh(d / (msqrt(2) * eps))
    mu_ic = (sig / eps) * (c_ic**3 - c_ic)

    _set_cf_fields(s, sold, c_ic, mu_ic)
    log.debug("IC set: bubble  center=(%.3f,%.3f)  R=%.4f  (%d elements)", x0, y0, R, mesh.ne)


def _set_cf_fields(s, sold, c_ic, mu_ic=None):
    """Set fields from CoefficientFunctions; zero u and p; sync sold."""
    s.components[2].Set(c_ic)
    s.components[0].Set(ngs.CoefficientFunction((0.0, 0.0)))
    s.components[1].Set(ngs.CoefficientFunction(0.0))
    s.components[3].Set(mu_ic if mu_ic is not None
                        else ngs.CoefficientFunction(0.0))
    _sync_sold(s, sold)


def _sync_sold(s, sold):
    """Zero u/p, then copy s -> sold (needed for the first Newton step)."""
    s.components[0].Set(ngs.CoefficientFunction((0.0, 0.0)))
    s.components[1].Set(ngs.CoefficientFunction(0.0))
    sold.vec.data = s.vec.data
