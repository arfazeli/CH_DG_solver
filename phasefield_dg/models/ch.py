"""Cahn-Hilliard model, DG in space."""

import ngsolve as ngs

from phasefield_dg.dg import fixed_l2, gradavg, ip_penalty, jump


class CHModel:
    name = "CH"
    components = ("c", "mu")
    bounds = (0.0, 1.0)
    c_index = 0
    reassemble_b = False

    def __init__(self, cfg):
        self.cfg = cfg

    @property
    def _symmetric(self):
        return not any(self.cfg.physics.velocity)

    def spaces(self, mesh):
        V = fixed_l2(mesh, order=self.cfg.discretisation.order, dgjumps=True)
        return ngs.FESpace([V, V])

    def forms(self, fes, dt, sold):
        phys, disc = self.cfg.physics, self.cfg.discretisation
        c, mu = fes.TrialFunction()
        q, v = fes.TestFunction()
        if self._symmetric:  # this order of the two equations gives a symmetric matrix
            q, v = v, q
        dim = fes.mesh.dim
        n = ngs.specialcf.normal(dim)
        alpha = ip_penalty(disc.penalty_param, disc.order)
        dx = ngs.dx

        tau = dt
        M = phys.M_mob
        lam = phys.lambda_ch

        # chemical potential flux
        a = ngs.BilinearForm(fes)
        a += tau * M * ngs.grad(mu) * ngs.grad(q) * dx
        a += -tau * M * n * gradavg(mu) * jump(q) * dx(skeleton=True)
        a += -tau * M * n * gradavg(q) * jump(mu) * dx(skeleton=True)
        a += tau * M * alpha * jump(q) * jump(mu) * dx(skeleton=True)

        # mu = dF/dc, double-well F = 100 c^2 (1-c)^2
        a += mu * v * dx
        a += -200 * (c - 3 * c**2 + 2 * c**3) * v * dx

        # interface energy (Laplacian of c, DG)
        a += -lam * ngs.grad(c) * ngs.grad(v) * dx
        a += lam * n * gradavg(c) * jump(v) * dx(skeleton=True)
        a += lam * n * gradavg(v) * jump(c) * dx(skeleton=True)
        a += -lam * alpha * jump(c) * jump(v) * dx(skeleton=True)

        # convection
        vel = tuple(phys.velocity)
        vel = ngs.CoefficientFunction(vel + (0,) * (dim - len(vel)))  # (2, 2) -> (2, 2, 0) in 3D
        a += tau * -c * vel * ngs.grad(q) * dx
        a += tau * c * ngs.IfPos(vel * n, vel * n, 0) * jump(q) * dx(skeleton=True)
        a += tau * c * ngs.IfPos(vel * n, 0, vel * n) * jump(q) * dx(skeleton=True)

        # mass matrix
        b = ngs.BilinearForm(fes)
        b += c * q * dx
        b.Assemble()
        return a, b

    def newton_options(self, fes):
        ts = self.cfg.time_stepping
        return dict(tol=ts.newton_tol, maxits=ts.newton_maxits, components=None,
                    freeze_jacobian=False, freedofs=None,
                    inverse="sparsecholesky" if self._symmetric else "")
