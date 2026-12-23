"""Initial conditions.

Each IC is written once as a phase profile phi in [-1, 1] and mapped onto the
model's phase range ``model.bounds``. CHNS models (bounds (-1, 1)) use phi
as is, so their fields are bit-identical to the legacy CHNS ICs. CH models
start with mu = 0; CHNS models keep the legacy bulk-equilibrium mu.
"""

import logging
from math import sqrt as msqrt

import ngsolve as ngs
import numpy as np

from phasefield_dg.dg import tanh

log = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────────

def _is_chns(model):
    return tuple(model.bounds) == (-1.0, 1.0)


def _to_phase(model, phi):
    """Map phi in [-1, 1] onto model.bounds; identity (no arithmetic) for (-1, 1)."""
    if _is_chns(model):
        return phi
    lo, hi = model.bounds
    return lo + (hi - lo) * (phi + 1) / 2


def _mu_index(model):
    return model.components.index("mu")


def _zero_others(model, s):
    """Zero every component except c and mu (velocity, pressure)."""
    for i, name in enumerate(model.components):
        if i == model.c_index or name == "mu":
            continue
        gf = s.components[i]
        gf.Set(ngs.CoefficientFunction((0.0,) * gf.dim if gf.dim > 1 else 0.0))


def _finish(model, s, sold):
    """Zero non-phase components, then copy s -> sold (needed for the first Newton step)."""
    _zero_others(model, s)
    sold.vec.data = s.vec.data


def _set_cf_fields(model, s, sold, phi, mu_ic=None):
    """Set c from the profile phi and mu from mu_ic (CHNS only; CH gets 0)."""
    s.components[model.c_index].Set(_to_phase(model, phi))
    _zero_others(model, s)
    if not _is_chns(model):
        mu_ic = None
    s.components[_mu_index(model)].Set(mu_ic if mu_ic is not None
                                       else ngs.CoefficientFunction(0.0))
    _finish(model, s, sold)


def _random_cells(gf, mesh, seed, lo, hi):
    """Each cell average independently lo or hi; higher-order DOFs 0."""
    vec = gf.vec.FV().NumPy()
    n_el = mesh.ne
    dof_per_el = len(vec) // n_el

    rng = np.random.default_rng(seed=seed)
    values = rng.integers(0, 2, size=n_el).astype(float)
    if (lo, hi) != (0.0, 1.0):
        values = lo + (hi - lo) * values

    for i in range(n_el):
        vec[i * dof_per_el] = values[i]
        for k in range(1, dof_per_el):
            vec[i * dof_per_el + k] = 0.0


# ── registered initial conditions: (model, s, sold, mesh, cfg) ──────────────

def random(model, s, sold, mesh, cfg):
    """Each element's cell average of c is independently at one of the two bounds."""
    seed = cfg.initial_condition.spinodal_seed
    lo, hi = model.bounds
    _random_cells(s.components[model.c_index], mesh, seed, float(lo), float(hi))
    s.components[_mu_index(model)].Set(0.0)  # c = +-1 or 0/1: bulk mu is 0 either way
    _finish(model, s, sold)
    log.debug("IC set: random per-element binary  seed=%d  (%d elements)", seed, mesh.ne)


def spinodal(model, s, sold, mesh, cfg):
    """Random cell-average noise around spinodal_mean (both given on the [-1, 1] scale)."""
    eps  = cfg.physics.eps_ch
    sig  = cfg.physics.sigma_hat
    mean = cfg.initial_condition.spinodal_mean
    amp  = cfg.initial_condition.spinodal_noise
    seed = cfg.initial_condition.spinodal_seed

    rng = np.random.default_rng(seed=seed)

    c_gf  = s.components[model.c_index]
    mu_gf = s.components[_mu_index(model)]

    n_el       = mesh.ne
    dof_per_el = len(c_gf.vec) // n_el

    c_vals  = c_gf.vec.FV().NumPy()
    mu_vals = mu_gf.vec.FV().NumPy()

    # Randomise only the cell-average DOF; higher moments stay zero
    for i in range(n_el):
        nn         = i * dof_per_el
        c_avg      = mean + amp * rng.uniform(-1.0, 1.0)
        c_vals[nn] = _to_phase(model, np.clip(c_avg, -1.0, 1.0))

    if _is_chns(model):
        # mu from bulk part of equilibrium: (sigma/eps)*(c^3 - c)
        mu_vals[:] = (sig / eps) * (c_vals**3 - c_vals)
    else:
        mu_vals[:] = 0.0

    _finish(model, s, sold)
    log.debug("IC set: spinodal  mean=%.3f  noise=%.3f  seed=%d  (%d elements)",
              mean, amp, seed, mesh.ne)


def block(model, s, sold, mesh, cfg):
    """Smooth block of the upper phase (phi = +1) in the lower-left quadrant."""
    _w   = msqrt(2) * cfg.physics.eps_ch
    Hx   = 1.0 / (1.0 + ngs.exp(2.0 * (ngs.x - 0.5) / _w))
    Hy   = 1.0 / (1.0 + ngs.exp(2.0 * (ngs.y - 0.5) / _w))
    phi  = 2.0 * Hx * Hy - 1.0

    _set_cf_fields(model, s, sold, phi)
    log.debug("IC set: block (lower-left quadrant)  (%d elements)", mesh.ne)


def _profile(model, u):
    if _is_chns(model):
        return tanh(u)  # retain the original CHNS evaluation order
    # Both branches of IfPos can be evaluated, so bound the exponent itself.
    e = ngs.exp(-2 * ngs.IfPos(u, u, -u))
    magnitude = (1 - e) / (1 + e)
    return ngs.IfPos(u, magnitude, -magnitude)


def perturbed_interface(model, s, sold, mesh, cfg):
    """Flat interface at y = 0.5 perturbed by two sinusoidal modes."""
    ic = cfg.initial_condition
    eps    = cfg.physics.eps_ch
    sig    = cfg.physics.sigma_hat
    A1, n1 = ic.a1, ic.n1
    A2, n2 = ic.a2, ic.n2

    d     = ngs.y - 0.5 - A1 * ngs.sin(n1 * ngs.pi * ngs.x) - A2 * ngs.cos(n2 * ngs.pi * ngs.x)
    phi   = _profile(model, d / (msqrt(2) * eps))
    mu_ic = (sig / eps) * (phi**3 - phi) if _is_chns(model) else None

    _set_cf_fields(model, s, sold, phi, mu_ic)
    log.debug("IC set: perturbed_interface  A1=%s n1=%s  A2=%s n2=%s  (%d elements)",
              A1, n1, A2, n2, mesh.ne)


def bubble(model, s, sold, mesh, cfg):
    """Circular bubble (lower phase) of radius bubble_r at (bubble_x, bubble_y)."""
    eps  = cfg.physics.eps_ch
    sig  = cfg.physics.sigma_hat
    x0   = cfg.initial_condition.bubble_x
    y0   = cfg.initial_condition.bubble_y
    R    = cfg.initial_condition.bubble_r

    r     = ngs.sqrt((ngs.x - x0)**2 + (ngs.y - y0)**2)
    d     = r - R
    phi   = _profile(model, d / (msqrt(2) * eps))
    mu_ic = (sig / eps) * (phi**3 - phi) if _is_chns(model) else None

    _set_cf_fields(model, s, sold, phi, mu_ic)
    log.debug("IC set: bubble  center=(%.3f,%.3f)  R=%.4f  (%d elements)", x0, y0, R, mesh.ne)


REGISTRY = {
    "random": random,
    "spinodal": spinodal,
    "block": block,
    "perturbed_interface": perturbed_interface,
    "bubble": bubble,
}


# Drawn per cell, so they depend on the mesh and cannot be set again on a refined one.
PER_CELL = {"random", "spinodal"}


def apply(model, s, sold, mesh, cfg):
    """Set the initial condition named by cfg.initial_condition.type."""
    name = cfg.initial_condition.type.strip().lower()
    try:
        fn = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown initial condition {cfg.initial_condition.type!r}; "
                         f"valid: {', '.join(sorted(REGISTRY))}") from None
    fn(model, s, sold, mesh, cfg)


def random_binary(s, mesh, seed=42, c_index=0, mu_index=1):
    """Backwards-compatible CH random IC: cell averages 0 or 1, mu = 0; sold untouched."""
    _random_cells(s.components[c_index], mesh, seed, 0.0, 1.0)
    s.components[mu_index].Set(0.0)
    log.debug("IC set: random per-element binary (%d elements)", mesh.ne)
