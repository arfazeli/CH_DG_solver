"""Time integrators: fixed-step implicit Euler and adaptive step doubling.

Both take forms and options rather than a model object, so they drive the
package models and the legacy CHNS forms alike.
"""

import contextlib
import logging
from dataclasses import dataclass, field
from math import sqrt

import ngsolve as ngs

from phasefield_dg import newton

log = logging.getLogger(__name__)


@dataclass
class StepResult:
    accepted: bool
    dt_new: float
    errors: tuple = ()
    its: int = 0
    newton: list = field(default_factory=list)


def _threads(enabled):
    return ngs.TaskManager() if enabled else contextlib.nullcontext()


def _limit(s, sold, limiter):
    if limiter is not None:
        try:
            limiter(s)
        except Exception:
            s.vec.data = sold.vec
            raise


class FixedStep:
    """Implicit Euler with a fixed step (the CH loop)."""

    def __init__(self, s, sold, a, b, dt, *, newton_options,
                 reassemble_b=False, taskmanager=False, limiter=None):
        self.s, self.sold, self.a, self.b, self.dt = s, sold, a, b, dt
        self.newton_options = newton_options
        self.reassemble_b = reassemble_b
        self.taskmanager = taskmanager
        self.limiter = limiter

    def step(self, tau):
        self.dt.Set(tau)
        self.sold.vec.data = self.s.vec
        with _threads(self.taskmanager):
            if self.reassemble_b:
                self.b.Assemble()
            res = newton.solve(self.s, self.sold, self.a, self.b,
                               **self.newton_options)
        if res.converged:
            _limit(self.s, self.sold, self.limiter)
        else:
            self.s.vec.data = self.sold.vec
        return StepResult(res.converged, tau, (), res.its, [res])


class AdaptiveStepDoubling:
    """One full step vs two half steps; port of legacy CHNS Solver.adaptive_step."""

    def __init__(self, s, sold, a, b, dt, mesh, *, newton_options, tolerances,
                 dt_min, dt_max, reassemble_b=False, taskmanager=True, limiter=None):
        self.s, self.sold, self.a, self.b, self.dt = s, sold, a, b, dt
        self.mesh = mesh
        self.newton_options = newton_options
        self.tolerances = tolerances
        self.dt_min, self.dt_max = dt_min, dt_max
        self.reassemble_b = reassemble_b
        self.taskmanager = taskmanager
        self.limiter = limiter

        self._s_save = s.vec.CreateVector()
        self._s_mid = s.vec.CreateVector()
        self._gf_full = ngs.GridFunction(s.space)

    def _do_step(self, start, dt_val, label):
        self.dt.Set(dt_val)
        self.sold.vec.data = start
        self.s.vec.data = start
        with _threads(self.taskmanager):
            if self.reassemble_b:
                self.b.Assemble()
            res = newton.solve(self.s, self.sold, self.a, self.b,
                               **self.newton_options)
        log.debug("[%s] Newton %d its  %s", label, res.its,
                  "OK" if res.converged else "FAIL")
        return res

    def step(self, dt_val):
        dt = dt_val
        self._s_save.data = self.s.vec
        nan = (float('nan'),) * len(self.s.components)
        results = []

        def fail(label):
            self.s.vec.data = self._s_save
            self.sold.vec.data = self._s_save
            dt_new = max(dt * 0.5, self.dt_min)
            log.info("REJECTED (Newton fail, %s)  dt_new=%.2e", label, dt_new)
            return StepResult(False, dt_new, nan, sum(r.its for r in results), results)

        results.append(self._do_step(self._s_save, dt, "full"))
        if not results[-1].converged:
            return fail("full step")
        self._gf_full.vec.data = self.s.vec

        dt_half = dt * 0.5
        results.append(self._do_step(self._s_save, dt_half, "half-1"))
        if not results[-1].converged:
            return fail("half-step 1")
        self._s_mid.data = self.s.vec

        results.append(self._do_step(self._s_mid, dt_half, "half-2"))
        if not results[-1].converged:
            return fail("half-step 2")

        self.sold.vec.data = self._s_save
        # Compare the unmodified Newton solutions so limiting cannot bias dt.
        errors = []
        for full, half in zip(self._gf_full.components, self.s.components):
            diff = full - half
            if diff.dim > 1:
                errors.append(sqrt(ngs.Integrate(ngs.InnerProduct(diff, diff), self.mesh)))
            else:
                errors.append(sqrt(ngs.Integrate(diff ** 2, self.mesh)))
        errors = tuple(errors)

        local_error = max(errors[i] / tol for i, tol in self.tolerances.items())
        scale = (1.0 / (2.0 * local_error + 1e-30)) ** 0.5
        scale = min(max(scale, 0.3), 2.0)
        dt_new = 0.9 * dt * scale
        dt_new = min(max(dt_new, self.dt_min), self.dt_max)

        its = sum(r.its for r in results)
        errs_msg = "  ".join("err%d=%.2e" % (i, e) for i, e in enumerate(errors))
        if local_error > 1.0:
            self.s.vec.data = self._s_save
            log.info("REJECTED  %s  dt_new=%.2e", errs_msg, dt_new)
            return StepResult(False, dt_new, errors, its, results)
        _limit(self.s, self.sold, self.limiter)
        log.info("ACCEPTED  %s  dt_new=%.2e", errs_msg, dt_new)
        return StepResult(True, dt_new, errors, its, results)
