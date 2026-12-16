"""Shared setup for the validation drivers: run the repo's DG weak form headless."""
import contextlib
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                      # config.py reads config.yaml from cwd
sys.path.insert(0, str(ROOT))

from ngsolve import *               # noqa: E402,F401
from config import params           # noqa: E402
from weakform import build_weakform # noqa: E402
from solver import newton_solve     # noqa: E402

OUT = ROOT / "validation" / "out"
OUT.mkdir(parents=True, exist_ok=True)
params.velocity = (0.0, 0.0)        # pure Cahn-Hilliard: switch off the convection term


def dfdc(c):
    """f'(c) for the double well hard-coded in weakform.py: F = 100 c^2 (1-c)^2."""
    return 200 * (c - 3 * c**2 + 2 * c**3)


class DG:
    """The repo's weak form + newton_solve, with a real convergence test."""

    def __init__(self, mesh, order=None, tau=None, lam=None, M=None):
        for k, v in dict(order=order, tau=tau, lamdba=lam, M=M).items():
            if v is not None:
                setattr(params, k, v)
        self.mesh = mesh
        V = L2(mesh, order=params.order, dgjumps=True)
        self.fes = FESpace([V, V])
        self.s, self.sold = GridFunction(self.fes), GridFunction(self.fes)
        self.c = self.s.components[0]

    def set_c(self, cf):
        self.c.Set(cf)
        self.s.components[1].Set(dfdc(self.c))
        self.sold.vec.data = self.s.vec
        # forms must be built after the IC is set (same as ch.py)
        self.a, self.b = build_weakform(self.fes)
        self.mstar = self.b.mat.CreateMatrix()
        self.rhs, self.As, self.w = (self.s.vec.CreateVector() for _ in range(3))

    def step(self, rtol=1e-10, maxit=25, legacy=False):
        """One implicit Euler step. legacy=True reproduces ch.py: iterate while |w| > 20.
        Returns the number of Newton iterations; raises if Newton does not converge."""
        self.sold.vec.data = self.s.vec
        for it in range(1, maxit + 1):
            with contextlib.redirect_stdout(io.StringIO()):
                wn = newton_solve(self.s, self.mesh, self.rhs, self.b, self.sold,
                                  self.a, self.As, self.mstar, self.w)
            if wn != wn:
                raise FloatingPointError("NaN in Newton update")
            if legacy and wn <= 20:
                return it
            if not legacy and wn <= rtol * self.s.vec.Norm():
                return it
        raise RuntimeError(f"Newton did not converge in {maxit} its (|w|={wn:.3e})")
