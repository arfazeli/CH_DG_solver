"""
DG weak forms for Cahn-Hilliard Navier-Stokes (CHNS).

  ModelH   — matched densities (Hohenberg & Halperin Model H)
  ModelAGG — different densities (Abels, Garcke, Grün 2011, arXiv:1104.1336)

See README.md for the full PDE systems and variable definitions.
"""

import ngsolve as ngs

from helpers import Jump, gradavg
import user_settings as params


class ModelH:
    """Monolithic DG weak form for CHNS Model H (matched densities).

    Applicable only when rho1 == rho2 and eta1 == eta2.
    See README.md for the full governing equations.

    The mass matrix b uses constant density rho1 = rho2.
    """

    def __init__(self, fes : ngs.comp.FESpace, mesh : ngs.comp.Mesh, dt : ngs.fem.Parameter):
        self.fes  = fes
        self.mesh = mesh
        self.dt   = dt

        (self.u, self.p, self.c, self.mu), \
        (self.v, self.q, self.r, self.s) = fes.TnT()

        self.n     = ngs.specialcf.normal(mesh.dim)
        self.alpha = params.penalty_param * params.order**2 / ngs.specialcf.mesh_size

        self.a = ngs.BilinearForm(fes)
        self.b = ngs.BilinearForm(fes)

    def _check_model_restriction(self):
        """Raise if rho1 != rho2 or eta1 != eta2 (Model H assumption)."""
        if params.rho1 != params.rho2 or params.eta1 != params.eta2:
            raise Exception("Model H is only applicable when rho1 == rho2 and eta1 == eta2")

    def _ins_weakform(self):
        """Add NS momentum (including Korteweg coupling) and continuity terms to self.a and self.b."""
        u, v, p, q = self.u, self.v, self.p, self.q
        mu, c = self.mu, self.c
        n, alpha, dt = self.n, self.alpha, self.dt

        _rho   = params.rho1
        _eta   = params.eta1
        _eps_p = params.eps_p
        _g     = ngs.CoefficientFunction((0, -params.g))

        un = ngs.InnerProduct(u, n)

        # -- bulk terms -----------------------------------------------------
        self.a += dt * (-ngs.InnerProduct(ngs.OuterProduct(u, u), ngs.Grad(v))) * ngs.dx
        self.a += dt * _eta * ngs.InnerProduct(ngs.Grad(u), ngs.Grad(v)) * ngs.dx
        self.a += dt * (-p * ngs.div(v)) * ngs.dx
        self.a += dt * (-q * ngs.div(u)) * ngs.dx
        self.a += dt * (-_eps_p * p * q) * ngs.dx
        self.a += dt * (-_rho * ngs.InnerProduct(_g, v)) * ngs.dx
        self.a += dt * (-mu * ngs.InnerProduct(ngs.grad(c), v)) * ngs.dx   ## Korteweg coupling term

        # -- interior facets: UDS convection ----------------------------------
        self.a += dt * ngs.InnerProduct(
            u * ngs.IfPos(un, un, 0) + u.Other() * ngs.IfPos(un, 0, un), Jump(v)
        ) * ngs.dx(skeleton=True)

        # -- interior facets: SIP viscous -------------------------------------
        self.a += dt * (-_eta * ngs.InnerProduct(gradavg(u), ngs.OuterProduct(Jump(v), n))) * ngs.dx(skeleton=True)
        self.a += dt * (-_eta * ngs.InnerProduct(gradavg(v), ngs.OuterProduct(Jump(u), n))) * ngs.dx(skeleton=True)
        self.a += dt * (_eta * alpha * ngs.InnerProduct(Jump(u), Jump(v))) * ngs.dx(skeleton=True)

        # -- boundary: Nitsche no-slip ----------------------------------------
        un_b = ngs.InnerProduct(u, n)
        self.a += dt * ngs.InnerProduct(u * ngs.IfPos(un_b, un_b, 0), v) * ngs.ds(skeleton=True)
        self.a += dt * (-_eta * ngs.InnerProduct(ngs.Grad(u), ngs.OuterProduct(v, n))) * ngs.ds(skeleton=True)
        self.a += dt * (-_eta * ngs.InnerProduct(ngs.Grad(v), ngs.OuterProduct(u, n))) * ngs.ds(skeleton=True)
        self.a += dt * (_eta * alpha * ngs.InnerProduct(u, v)) * ngs.ds(skeleton=True)

        # -- mass matrix ------------------------------------------------------
        self.b += _rho * ngs.InnerProduct(u, v) * ngs.dx

        return {"a": self.a, "b": self.b}

    def _ch_weakform(self):
        """Add CH phase-field and chemical potential terms to self.a and self.b."""
        u, v  = self.u, self.v
        c, r  = self.c, self.r
        mu, s = self.mu, self.s
        n, alpha, dt = self.n, self.alpha, self.dt

        _M   = params.M_mob
        _sig = params.sigma_hat
        _eps = params.eps_ch

        un = ngs.InnerProduct(u, n)

        # -- phase-field equation (test function: r) ---------------------------
        self.a += dt * (-c * ngs.InnerProduct(u, ngs.grad(r))) * ngs.dx
        self.a += dt * _M * ngs.InnerProduct(ngs.grad(mu), ngs.grad(r)) * ngs.dx

        self.a += dt * (
            c * ngs.IfPos(un, un, 0) + c.Other() * ngs.IfPos(un, 0, un)
        ) * Jump(r) * ngs.dx(skeleton=True)

        self.a += dt * (-_M * ngs.InnerProduct(gradavg(mu), n) * Jump(r)) * ngs.dx(skeleton=True)
        self.a += dt * (-_M * ngs.InnerProduct(gradavg(r),  n) * Jump(mu)) * ngs.dx(skeleton=True)
        self.a += dt * (_M * alpha * Jump(mu) * Jump(r)) * ngs.dx(skeleton=True)

        # -- chemical potential equation (test function: s) --------------------
        self.a += dt * (mu * s) * ngs.dx
        self.a += dt * (-(_sig / _eps) * (c**3 - c) * s) * ngs.dx
        self.a += dt * (-_sig * _eps * ngs.InnerProduct(ngs.grad(c), ngs.grad(s))) * ngs.dx

        self.a += dt * (+_sig * _eps * ngs.InnerProduct(gradavg(c), n) * Jump(s)) * ngs.dx(skeleton=True)
        self.a += dt * (+_sig * _eps * ngs.InnerProduct(gradavg(s), n) * Jump(c)) * ngs.dx(skeleton=True)
        self.a += dt * (-_sig * _eps * alpha * Jump(c) * Jump(s)) * ngs.dx(skeleton=True)

        # -- mass matrix ------------------------------------------------------
        self.b += c * r * ngs.dx

        return {"a": self.a, "b": self.b}

    def build_wf(self) -> dict:
        """Assemble and return the full CHNS weak forms.

        Returns
        -------
        dict with keys "a" (nonlinear spatial form) and "b" (assembled mass matrix)
        """
        self._check_model_restriction()
        self._ins_weakform()
        self._ch_weakform()
        self.b.Assemble()
        return {"a": self.a, "b": self.b}


class ModelAGG:
    """Monolithic DG weak form for AGG CHNS.

    Reference: Abels, Garcke, Grün (2011), arXiv:1104.1336
    See README.md for the full governing equations.

    Density rho(c) and viscosity eta(c) vary linearly with the phase field c:
        rho(c) = (rho2 - rho1) / 2 * c + (rho1 + rho2) / 2
        eta(c) = (eta2 - eta1) / 2 * c + (eta1 + eta2) / 2

    The mass matrix b uses the *lagged* density rho(c_old) via sold.components[2].
    Solver must call b.Assemble() at the start of each sub-step after updating sold.

    Reduces to ModelH when rho1 == rho2 and eta1 == eta2.
    """

    def __init__(self, fes : ngs.comp.FESpace, mesh : ngs.comp.Mesh,
                 dt : ngs.fem.Parameter, sold : ngs.comp.GridFunction):
        """
        Parameters
        ----------
        fes  : ProductFESpace  [HDiv, L2, L2, L2]
        mesh : ngsolve.Mesh
        dt   : ngsolve.Parameter
        sold : GridFunction    previous-time solution; b references sold.components[2]
                               for the lagged density.  Must be the same object that
                               Solver updates before calling b.Assemble().
        """
        self.fes  = fes
        self.mesh = mesh
        self.dt   = dt
        self.sold = sold

        (self.u, self.p, self.c, self.mu), \
        (self.v, self.q, self.r, self.s) = fes.TnT()

        self.n     = ngs.specialcf.normal(mesh.dim)
        self.alpha = params.penalty_param * params.order**2 / ngs.specialcf.mesh_size

        self.a = ngs.BilinearForm(fes)
        self.b = ngs.BilinearForm(fes)

    # -----------------------------------------------------------------------
    #  Momentum + continuity
    # -----------------------------------------------------------------------

    def _ins_weakform(self):
        """Add NS momentum (including Korteweg coupling) and continuity terms to self.a and self.b."""
        u, v   = self.u, self.v
        p, q   = self.p, self.q
        c, mu  = self.c, self.mu
        n, alpha, dt = self.n, self.alpha, self.dt

        rho1, rho2 = params.rho1, params.rho2
        eta1, eta2 = params.eta1, params.eta2
        _eps_p     = params.eps_p
        _g         = ngs.CoefficientFunction((0, -params.g))

        # c_old: phase field from previous time step (GridFunction coefficient in b)
        c_old = self.sold.components[2]

        # -- variable coefficients -----------------------------------------
        # rho(c) at current Newton iterate  (trial function c)
        rho_c     = (rho2 - rho1) * 0.5 * c     + (rho1 + rho2) * 0.5
        # rho(c_old) at old time step  (GridFunction c_old)
        #rho_c_old = (rho2 - rho1) * 0.5 * c_old + (rho1 + rho2) * 0.5
        # eta(c) at current Newton iterate
        eta_c     = (eta2 - eta1) * 0.5 * c     + (eta1 + eta2) * 0.5
        rho_c_other = (rho2 - rho1) * 0.5 * c.Other() + (rho1 + rho2) * 0.5
        eta_c_other = (eta2 - eta1) * 0.5 * c.Other() + (eta1 + eta2) * 0.5
        # arithmetic-mean rho and eta across interior facets
        rho_avg   = (rho_c + rho_c_other) * 0.5
        eta_avg   = (eta_c + eta_c_other) * 0.5

        # -- relative mass flux  J_tilde = -(rho2 - rho1)/2 * M_mob * grad(mu) ----
        J_tilde   = -(rho2 - rho1) * 0.5 * params.M_mob * ngs.grad(mu)

        # normal fluxes
        un          = ngs.InnerProduct(u, n)
        J_tilde_n   = -(rho2 - rho1) * 0.5 * params.M_mob * ngs.InnerProduct(gradavg(mu), n)

        # == mass matrix  (lagged density — reassembled each sub-step) ======
        self.b += rho_c * ngs.InnerProduct(u, v) * ngs.dx

        # == bulk: momentum =================================================
        # rho(c) * (u x u) : grad(v) — nonlinear convection with variable density
        self.a += dt * (-rho_c * ngs.InnerProduct(ngs.OuterProduct(u, u), ngs.Grad(v))) * ngs.dx
        # (J_tilde x u) : grad(v) — extra convection due to diffusive mass flux
        self.a += dt * (-ngs.InnerProduct(ngs.OuterProduct(u, J_tilde), ngs.Grad(v))) * ngs.dx
        # eta(c) * grad(u) : grad(v) — variable viscosity
        self.a += dt * eta_c * ngs.InnerProduct(ngs.Grad(u), ngs.Grad(v)) * ngs.dx
        # pressure-velocity coupling
        self.a += dt * (-p * ngs.div(v)) * ngs.dx
        self.a += dt * (-q * ngs.div(u)) * ngs.dx
        self.a += dt * (-_eps_p * p * q) * ngs.dx
        # gravity  rho(c) * g
        self.a += dt * (-rho_c * ngs.InnerProduct(_g, v)) * ngs.dx
        # Korteweg coupling  -mu * grad(c) . v  (same form as ModelH)
        self.a += dt * (-mu * ngs.InnerProduct(ngs.grad(c), v)) * ngs.dx

        # == interior facets: UDS for rho*u-convection  =====================
        self.a += dt * ngs.InnerProduct(
            rho_avg * (u * ngs.IfPos(un, un, 0) + u.Other() * ngs.IfPos(un, 0, un)),
            Jump(v)
        ) * ngs.dx(skeleton=True)

        # == interior facets: UDS for J_tilde-convection  ===================
        self.a += dt * ngs.InnerProduct(
            u * ngs.IfPos(J_tilde_n, J_tilde_n, 0) + u.Other() * ngs.IfPos(J_tilde_n, 0, J_tilde_n),
            Jump(v)
        ) * ngs.dx(skeleton=True)

        # == interior facets: SIP viscous (average eta)  ====================
        self.a += dt * (-eta_avg * ngs.InnerProduct(gradavg(u), ngs.OuterProduct(Jump(v), n))) * ngs.dx(skeleton=True)
        self.a += dt * (-eta_avg * ngs.InnerProduct(gradavg(v), ngs.OuterProduct(Jump(u), n))) * ngs.dx(skeleton=True)
        self.a += dt * ( eta_avg * alpha * ngs.InnerProduct(Jump(u), Jump(v))) * ngs.dx(skeleton=True)

        # == boundary: Nitsche no-slip  =====================================
        un_b = ngs.InnerProduct(u, n)
        self.a += dt * rho_c * ngs.InnerProduct(u * ngs.IfPos(un_b, un_b, 0), v) * ngs.ds(skeleton=True)
        self.a += dt * (-eta_c * ngs.InnerProduct(ngs.Grad(u), ngs.OuterProduct(v, n))) * ngs.ds(skeleton=True)
        self.a += dt * (-eta_c * ngs.InnerProduct(ngs.Grad(v), ngs.OuterProduct(u, n))) * ngs.ds(skeleton=True)
        self.a += dt * ( eta_c * alpha * ngs.InnerProduct(u, v)) * ngs.ds(skeleton=True)

        return {"a": self.a, "b": self.b}

    # -----------------------------------------------------------------------
    #  Phase field + chemical potential  (identical to ModelH)
    # -----------------------------------------------------------------------

    def _ch_weakform(self):
        """Add CH phase-field and chemical potential terms to self.a and self.b."""
        u, v  = self.u, self.v
        c, r  = self.c, self.r
        mu, s = self.mu, self.s
        n, alpha, dt = self.n, self.alpha, self.dt

        _M   = params.M_mob
        _sig = params.sigma_hat
        _eps = params.eps_ch

        un = ngs.InnerProduct(u, n)

        self.a += dt * (-c * ngs.InnerProduct(u, ngs.grad(r))) * ngs.dx
        self.a += dt * _M * ngs.InnerProduct(ngs.grad(mu), ngs.grad(r)) * ngs.dx

        self.a += dt * (
            c * ngs.IfPos(un, un, 0) + c.Other() * ngs.IfPos(un, 0, un)
        ) * Jump(r) * ngs.dx(skeleton=True)

        self.a += dt * (-_M * ngs.InnerProduct(gradavg(mu), n) * Jump(r)) * ngs.dx(skeleton=True)
        self.a += dt * (-_M * ngs.InnerProduct(gradavg(r),  n) * Jump(mu)) * ngs.dx(skeleton=True)
        self.a += dt * ( _M * alpha * Jump(mu) * Jump(r)) * ngs.dx(skeleton=True)

        self.a += dt * (mu * s) * ngs.dx
        self.a += dt * (-(_sig / _eps) * (c**3 - c) * s) * ngs.dx
        self.a += dt * (-_sig * _eps * ngs.InnerProduct(ngs.grad(c), ngs.grad(s))) * ngs.dx

        self.a += dt * (+_sig * _eps * ngs.InnerProduct(gradavg(c), n) * Jump(s)) * ngs.dx(skeleton=True)
        self.a += dt * (+_sig * _eps * ngs.InnerProduct(gradavg(s), n) * Jump(c)) * ngs.dx(skeleton=True)
        self.a += dt * (-_sig * _eps * alpha * Jump(c) * Jump(s)) * ngs.dx(skeleton=True)

        self.b += c * r * ngs.dx

        return {"a": self.a, "b": self.b}

    # -----------------------------------------------------------------------

    def build_wf(self) -> dict:
        """Build and return {"a": nonlinear form, "b": mass matrix}.

        b is assembled once here with sold = 0 (initial state), giving
        rho_avg = (rho1 + rho2) / 2 everywhere.  Solver will call b.Assemble()
        at the start of each sub-step after updating sold to c_old, producing
        the correct lagged density rho(c_old).
        """
        self._ins_weakform()
        self._ch_weakform()
        self.b.Assemble()
        return {"a": self.a, "b": self.b}
