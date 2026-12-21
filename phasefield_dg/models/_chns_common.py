"""Pieces shared by the two CHNS models (port of legacy/chns weakform.py + chns.py)."""

import ngsolve as ngs

from phasefield_dg.dg import Jump, gradavg, prepare_fixed_mesh


class CHNSBase:
    components = ("u", "p", "c", "mu")
    bounds = (-1.0, 1.0)
    c_index = 2

    def __init__(self, cfg):
        self.cfg = cfg

    def spaces(self, mesh):
        k = self.cfg.discretisation.order
        prepare_fixed_mesh(mesh)
        Vu = ngs.HDiv(mesh, order=k,     dgjumps=True, dirichlet="left|right|bottom|top")
        Vp = ngs.L2(mesh, order=k - 1, dgjumps=True)
        Vc = ngs.L2(mesh, order=k,     dgjumps=True)
        Vm = ngs.L2(mesh, order=k,     dgjumps=True)
        return ngs.FESpace([Vu, Vp, Vc, Vm])

    def newton_options(self, fes):
        ts = self.cfg.time_stepping
        return dict(tol=ts.newton_tol, maxits=ts.newton_maxits, components=(0, 2),
                    freeze_jacobian=True, freedofs=fes.FreeDofs())

    def error_tolerances(self):
        ts = self.cfg.time_stepping
        return {0: ts.local_tol_u, 2: ts.local_tol}


def add_ch_terms(a, b, fes_symbols, cfg, n, alpha, dt):
    """Phase-field and chemical potential terms; identical in Model H and AGG."""
    (u, p, c, mu), (v, q, r, s) = fes_symbols

    _M   = cfg.physics.M_mob
    _sig = cfg.physics.sigma_hat
    _eps = cfg.physics.eps_ch

    un = ngs.InnerProduct(u, n)

    # -- phase-field equation (test function: r) ---------------------------
    a += dt * (-c * ngs.InnerProduct(u, ngs.grad(r))) * ngs.dx
    a += dt * _M * ngs.InnerProduct(ngs.grad(mu), ngs.grad(r)) * ngs.dx

    a += dt * (
        c * ngs.IfPos(un, un, 0) + c.Other() * ngs.IfPos(un, 0, un)
    ) * Jump(r) * ngs.dx(skeleton=True)

    a += dt * (-_M * ngs.InnerProduct(gradavg(mu), n) * Jump(r)) * ngs.dx(skeleton=True)
    a += dt * (-_M * ngs.InnerProduct(gradavg(r),  n) * Jump(mu)) * ngs.dx(skeleton=True)
    a += dt * (_M * alpha * Jump(mu) * Jump(r)) * ngs.dx(skeleton=True)

    # -- chemical potential equation (test function: s) --------------------
    a += dt * (mu * s) * ngs.dx
    a += dt * (-(_sig / _eps) * (c**3 - c) * s) * ngs.dx
    a += dt * (-_sig * _eps * ngs.InnerProduct(ngs.grad(c), ngs.grad(s))) * ngs.dx

    a += dt * (+_sig * _eps * ngs.InnerProduct(gradavg(c), n) * Jump(s)) * ngs.dx(skeleton=True)
    a += dt * (+_sig * _eps * ngs.InnerProduct(gradavg(s), n) * Jump(c)) * ngs.dx(skeleton=True)
    a += dt * (-_sig * _eps * alpha * Jump(c) * Jump(s)) * ngs.dx(skeleton=True)

    # -- mass matrix ------------------------------------------------------
    b += c * r * ngs.dx
