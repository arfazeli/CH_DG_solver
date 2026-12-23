"""Shared setup for the validation drivers: the package's CH model, run headless."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ngsolve as ngs               # noqa: E402
from ngsolve import *               # noqa: E402,F401,F403

from phasefield_dg import newton    # noqa: E402
from phasefield_dg.config import Config, DiscretisationConfig, PhysicsConfig  # noqa: E402
from phasefield_dg.models import CHModel  # noqa: E402

OUT = ROOT / "validation" / "out"
OUT.mkdir(parents=True, exist_ok=True)


def dfdc(c):
    """f'(c) for the double well in the CH model: F = 100 c^2 (1-c)^2."""
    return 200 * (c - 3 * c**2 + 2 * c**3)


class DG:
    """Pure Cahn-Hilliard (no convection) with a relative Newton convergence test."""

    def __init__(self, mesh, order, tau, lam, M):
        cfg = Config(
            physics=PhysicsConfig(model="CH", M_mob=M, lambda_ch=lam, velocity=(0.0, 0.0)),
            discretisation=DiscretisationConfig(order=order, penalty_param=4.0))
        self.model = CHModel(cfg)
        self.mesh = mesh
        self.tau = ngs.Parameter(tau)  # change the step with tau.Set(...)
        self.fes = self.model.spaces(mesh)
        self.s, self.sold = ngs.GridFunction(self.fes), ngs.GridFunction(self.fes)
        self.a, self.b = self.model.forms(self.fes, self.tau, self.sold)
        self.c = self.s.components[0]

    def set_c(self, cf):
        self.c.Set(cf)
        self.s.components[1].Set(dfdc(self.c))
        self.sold.vec.data = self.s.vec

    def step(self, rtol=1e-10, maxit=25, legacy=False):
        """One implicit Euler step. legacy=True keeps the first solver's loose rule: stop at |w| <= 20.
        Returns the number of Newton iterations; raises if Newton does not converge."""
        self.sold.vec.data = self.s.vec
        for it in range(1, maxit + 1):
            wn = newton.solve(self.s, self.sold, self.a, self.b, tol=0.0, maxits=1).wnorm
            if wn != wn:
                raise FloatingPointError("NaN in Newton update")
            if wn <= (20 if legacy else rtol * self.s.vec.Norm()):
                return it
        raise RuntimeError(f"Newton did not converge in {maxit} its (|w|={wn:.3e})")
