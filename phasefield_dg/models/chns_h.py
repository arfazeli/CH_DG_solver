"""CHNS Model H (matched densities and viscosities), DG in space.

Port of legacy/chns/weakform.py:ModelH.
"""

import ngsolve as ngs

from phasefield_dg.dg import Jump, gradavg, ip_penalty
from phasefield_dg.models._chns_common import CHNSBase, add_ch_terms


class ModelH(CHNSBase):
    name = "H"
    reassemble_b = False

    def forms(self, fes, dt, sold):
        phys, disc = self.cfg.physics, self.cfg.discretisation
        if phys.rho1 != phys.rho2 or phys.eta1 != phys.eta2:
            raise ValueError("Model H is only applicable when rho1 == rho2 and eta1 == eta2")

        symbols = fes.TnT()
        (u, p, c, mu), (v, q, r, s) = symbols
        n = ngs.specialcf.normal(fes.mesh.dim)
        alpha = ip_penalty(disc.penalty_param, disc.order)
        a = ngs.BilinearForm(fes)
        b = ngs.BilinearForm(fes)

        _rho   = phys.rho1
        _eta   = phys.eta1
        _eps_p = disc.eps_p
        _g     = ngs.CoefficientFunction((0, -phys.g))

        un = ngs.InnerProduct(u, n)

        # -- bulk terms -----------------------------------------------------
        a += dt * (-ngs.InnerProduct(ngs.OuterProduct(u, u), ngs.Grad(v))) * ngs.dx
        a += dt * _eta * ngs.InnerProduct(ngs.Grad(u), ngs.Grad(v)) * ngs.dx
        a += dt * (-p * ngs.div(v)) * ngs.dx
        a += dt * (-q * ngs.div(u)) * ngs.dx
        a += dt * (-_eps_p * p * q) * ngs.dx
        a += dt * (-_rho * ngs.InnerProduct(_g, v)) * ngs.dx
        a += dt * (-mu * ngs.InnerProduct(ngs.grad(c), v)) * ngs.dx   # Korteweg coupling

        # -- interior facets: UDS convection ----------------------------------
        a += dt * ngs.InnerProduct(
            u * ngs.IfPos(un, un, 0) + u.Other() * ngs.IfPos(un, 0, un), Jump(v)
        ) * ngs.dx(skeleton=True)

        # -- interior facets: SIP viscous -------------------------------------
        a += dt * (-_eta * ngs.InnerProduct(gradavg(u), ngs.OuterProduct(Jump(v), n))) * ngs.dx(skeleton=True)
        a += dt * (-_eta * ngs.InnerProduct(gradavg(v), ngs.OuterProduct(Jump(u), n))) * ngs.dx(skeleton=True)
        a += dt * (_eta * alpha * ngs.InnerProduct(Jump(u), Jump(v))) * ngs.dx(skeleton=True)

        # -- boundary: Nitsche no-slip ----------------------------------------
        un_b = ngs.InnerProduct(u, n)
        a += dt * ngs.InnerProduct(u * ngs.IfPos(un_b, un_b, 0), v) * ngs.ds(skeleton=True)
        a += dt * (-_eta * ngs.InnerProduct(ngs.Grad(u), ngs.OuterProduct(v, n))) * ngs.ds(skeleton=True)
        a += dt * (-_eta * ngs.InnerProduct(ngs.Grad(v), ngs.OuterProduct(u, n))) * ngs.ds(skeleton=True)
        a += dt * (_eta * alpha * ngs.InnerProduct(u, v)) * ngs.ds(skeleton=True)

        # -- mass matrix ------------------------------------------------------
        b += _rho * ngs.InnerProduct(u, v) * ngs.dx

        add_ch_terms(a, b, symbols, self.cfg, n, alpha, dt)
        b.Assemble()
        return a, b
