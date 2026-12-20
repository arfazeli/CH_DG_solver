"""CHNS model of Abels, Garcke & Gruen (2011, arXiv:1104.1336), DG in space."""

import ngsolve as ngs

from phasefield_dg.dg import Jump, avg, gradavg, ip_penalty
from phasefield_dg.models._chns_common import CHNSBase, add_ch_terms
from phasefield_dg.models.chns_h import ModelH


class ModelAGG(CHNSBase):
    name = "AGG"
    reassemble_b = True

    def forms(self, fes, dt, sold):
        phys, disc = self.cfg.physics, self.cfg.discretisation
        if phys.rho1 == phys.rho2 and phys.eta1 == phys.eta2:
            return ModelH(self.cfg).forms(fes, dt, sold)

        symbols = fes.TnT()
        (u, p, c, mu), (v, q, r, s) = symbols
        u_old, _, c_old, mu_old = sold.components
        n = ngs.specialcf.normal(fes.mesh.dim)
        alpha = ip_penalty(disc.penalty_param, disc.order)
        a = ngs.BilinearForm(fes)
        b = ngs.BilinearForm(fes)

        rho1, rho2 = phys.rho1, phys.rho2
        eta1, eta2 = phys.eta1, phys.eta2
        _eps_p     = disc.eps_p
        _g         = ngs.CoefficientFunction((0, -phys.g))

        def density(phase):
            # DG overshoot can make rho negative. Bound only the material law.
            bounded = ngs.IfPos(phase - 1, 1, ngs.IfPos(phase + 1, phase, -1))
            return (rho2 - rho1) * 0.5 * bounded + (rho1 + rho2) * 0.5

        rho_c, rho_old = density(c), density(c_old)
        eta_c = (eta2 - eta1) * 0.5 * c_old + (eta1 + eta2) * 0.5
        eta_avg = avg(eta_c)

        # Half-sum of AGG (2.34) and its conservative form. With v=u this
        # gives the kinetic energy change plus rho_old * |u-u_old|^2 / 2.
        b += rho_old * ngs.InnerProduct(u, v) * ngs.dx
        a += 0.5 * (rho_c - rho_old) * ngs.InnerProduct(u, v) * ngs.dx

        # Lag the transporting mass flux rho*u + J on each substep. The
        # skew volume term does no work and upwinding dissipates |fn| [u]^2/2.
        j_coeff = -(rho2 - rho1) * 0.5 * phys.M_mob
        flux = rho_old * u_old + j_coeff * ngs.grad(mu_old)
        fn = (avg(rho_old) * ngs.InnerProduct(u_old, n)
              + j_coeff * ngs.InnerProduct(gradavg(mu_old), n))
        a += 0.5 * dt * (ngs.InnerProduct(ngs.Grad(u) * flux, v)
                         - ngs.InnerProduct(ngs.Grad(v) * flux, u)) * ngs.dx
        outflow, inflow = ngs.IfPos(fn, fn, 0), ngs.IfPos(fn, 0, fn)
        a += 0.5 * dt * (
            ngs.InnerProduct(outflow * u + inflow * u.Other(), Jump(v))
            - ngs.InnerProduct(Jump(u), inflow * v + outflow * v.Other())
        ) * ngs.dx(skeleton=True)

        a += dt * eta_c * ngs.InnerProduct(ngs.Grad(u), ngs.Grad(v)) * ngs.dx
        a += dt * (-p * ngs.div(v)) * ngs.dx
        a += dt * (-q * ngs.div(u)) * ngs.dx
        a += dt * (-_eps_p * p * q) * ngs.dx
        a += dt * (-rho_c * ngs.InnerProduct(_g, v)) * ngs.dx
        a += dt * (-mu * ngs.InnerProduct(ngs.grad(c), v)) * ngs.dx

        # == interior facets: SIP viscous (average eta)  ====================
        a += dt * (-eta_avg * ngs.InnerProduct(gradavg(u), ngs.OuterProduct(Jump(v), n))) * ngs.dx(skeleton=True)
        a += dt * (-eta_avg * ngs.InnerProduct(gradavg(v), ngs.OuterProduct(Jump(u), n))) * ngs.dx(skeleton=True)
        a += dt * ( eta_avg * alpha * ngs.InnerProduct(Jump(u), Jump(v))) * ngs.dx(skeleton=True)

        # == boundary: Nitsche no-slip  =====================================
        a += dt * (-eta_c * ngs.InnerProduct(ngs.Grad(u), ngs.OuterProduct(v, n))) * ngs.ds(skeleton=True)
        a += dt * (-eta_c * ngs.InnerProduct(ngs.Grad(v), ngs.OuterProduct(u, n))) * ngs.ds(skeleton=True)
        a += dt * ( eta_c * alpha * ngs.InnerProduct(u, v)) * ngs.ds(skeleton=True)

        # Use the same lagged velocity for CH transport. This keeps the
        # upwind and viscous facets linear for NGSolve's facet assembly.
        ch_symbols = ((u_old, p, c, mu), (v, q, r, s))
        add_ch_terms(a, b, ch_symbols, self.cfg, n, alpha, dt)
        b.Assemble()
        return a, b
