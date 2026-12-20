"""CHNS model of Abels, Garcke & Gruen (2011, arXiv:1104.1336), DG in space.

Density and viscosity vary linearly with c. Port of legacy/chns/weakform.py:ModelAGG.
"""

import ngsolve as ngs

from phasefield_dg.dg import Jump, gradavg, ip_penalty
from phasefield_dg.models._chns_common import CHNSBase, add_ch_terms


class ModelAGG(CHNSBase):
    name = "AGG"
    reassemble_b = True

    def forms(self, fes, dt, sold):
        phys, disc = self.cfg.physics, self.cfg.discretisation
        symbols = fes.TnT()
        (u, p, c, mu), (v, q, r, s) = symbols
        n = ngs.specialcf.normal(fes.mesh.dim)
        alpha = ip_penalty(disc.penalty_param, disc.order)
        a = ngs.BilinearForm(fes)
        b = ngs.BilinearForm(fes)

        rho1, rho2 = phys.rho1, phys.rho2
        eta1, eta2 = phys.eta1, phys.eta2
        _eps_p     = disc.eps_p
        _g         = ngs.CoefficientFunction((0, -phys.g))

        # c_old: kept as in the legacy code; only the commented-out lagged density used it
        c_old = sold.components[2]  # noqa: F841

        # -- variable coefficients -----------------------------------------
        rho_c     = (rho2 - rho1) * 0.5 * c     + (rho1 + rho2) * 0.5
        #rho_c_old = (rho2 - rho1) * 0.5 * c_old + (rho1 + rho2) * 0.5
        eta_c     = (eta2 - eta1) * 0.5 * c     + (eta1 + eta2) * 0.5
        rho_c_other = (rho2 - rho1) * 0.5 * c.Other() + (rho1 + rho2) * 0.5
        eta_c_other = (eta2 - eta1) * 0.5 * c.Other() + (eta1 + eta2) * 0.5
        rho_avg   = (rho_c + rho_c_other) * 0.5
        eta_avg   = (eta_c + eta_c_other) * 0.5

        # -- relative mass flux  J_tilde = -(rho2 - rho1)/2 * M_mob * grad(mu) ----
        J_tilde   = -(rho2 - rho1) * 0.5 * phys.M_mob * ngs.grad(mu)

        un          = ngs.InnerProduct(u, n)
        J_tilde_n   = -(rho2 - rho1) * 0.5 * phys.M_mob * ngs.InnerProduct(gradavg(mu), n)

        # == mass matrix ====================================================
        b += rho_c * ngs.InnerProduct(u, v) * ngs.dx

        # == bulk: momentum =================================================
        a += dt * (-rho_c * ngs.InnerProduct(ngs.OuterProduct(u, u), ngs.Grad(v))) * ngs.dx
        a += dt * (-ngs.InnerProduct(ngs.OuterProduct(u, J_tilde), ngs.Grad(v))) * ngs.dx
        a += dt * eta_c * ngs.InnerProduct(ngs.Grad(u), ngs.Grad(v)) * ngs.dx
        a += dt * (-p * ngs.div(v)) * ngs.dx
        a += dt * (-q * ngs.div(u)) * ngs.dx
        a += dt * (-_eps_p * p * q) * ngs.dx
        a += dt * (-rho_c * ngs.InnerProduct(_g, v)) * ngs.dx
        a += dt * (-mu * ngs.InnerProduct(ngs.grad(c), v)) * ngs.dx

        # == interior facets: UDS for rho*u-convection  =====================
        a += dt * ngs.InnerProduct(
            rho_avg * (u * ngs.IfPos(un, un, 0) + u.Other() * ngs.IfPos(un, 0, un)),
            Jump(v)
        ) * ngs.dx(skeleton=True)

        # == interior facets: UDS for J_tilde-convection  ===================
        a += dt * ngs.InnerProduct(
            u * ngs.IfPos(J_tilde_n, J_tilde_n, 0) + u.Other() * ngs.IfPos(J_tilde_n, 0, J_tilde_n),
            Jump(v)
        ) * ngs.dx(skeleton=True)

        # == interior facets: SIP viscous (average eta)  ====================
        a += dt * (-eta_avg * ngs.InnerProduct(gradavg(u), ngs.OuterProduct(Jump(v), n))) * ngs.dx(skeleton=True)
        a += dt * (-eta_avg * ngs.InnerProduct(gradavg(v), ngs.OuterProduct(Jump(u), n))) * ngs.dx(skeleton=True)
        a += dt * ( eta_avg * alpha * ngs.InnerProduct(Jump(u), Jump(v))) * ngs.dx(skeleton=True)

        # == boundary: Nitsche no-slip  =====================================
        un_b = ngs.InnerProduct(u, n)
        a += dt * rho_c * ngs.InnerProduct(u * ngs.IfPos(un_b, un_b, 0), v) * ngs.ds(skeleton=True)
        a += dt * (-eta_c * ngs.InnerProduct(ngs.Grad(u), ngs.OuterProduct(v, n))) * ngs.ds(skeleton=True)
        a += dt * (-eta_c * ngs.InnerProduct(ngs.Grad(v), ngs.OuterProduct(u, n))) * ngs.ds(skeleton=True)
        a += dt * ( eta_c * alpha * ngs.InnerProduct(u, v)) * ngs.ds(skeleton=True)

        add_ch_terms(a, b, symbols, self.cfg, n, alpha, dt)
        b.Assemble()
        return a, b
