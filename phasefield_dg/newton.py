"""Newton solver reproducing the legacy CH and CHNS loops."""

import logging
from dataclasses import dataclass, field

import ngsolve as ngs


@dataclass
class NewtonResult:
    converged: bool
    its: int
    wnorm: float
    comp_norms: list = field(default_factory=list)
    history: list = field(default_factory=list)


def solve(s, sold, a, b, *, tol, maxits, components=None,
          freeze_jacobian=False, freedofs=None, inverse="", logger=None):
    """Solve b(s - sold) + a(s) = 0 for s in place.

    freeze_jacobian=False re-linearises every iteration (CH);
    True linearises once before the loop (CHNS). components=None stops on
    the total update norm, otherwise on the listed component norms.
    inverse names the direct solver, by default the one NGSolve picks.
    The caller owns threading (TaskManager)."""
    log = logger or logging.getLogger(__name__)
    mstar = b.mat.CreateMatrix()
    rhs = s.vec.CreateVector()
    As = s.vec.CreateVector()
    w = s.vec.CreateVector()
    gf_w = ngs.GridFunction(s.space)

    def build_invmat():
        a.AssembleLinearization(s.vec)
        mstar.AsVector().data = b.mat.AsVector() + a.mat.AsVector()
        if freedofs is None:
            return mstar.Inverse(inverse=inverse)
        return mstar.Inverse(freedofs=freedofs, inverse=inverse)

    def done(wnorm, comp_norms):
        if components is None:
            return wnorm <= tol
        return all(comp_norms[i] <= tol for i in components)

    if freeze_jacobian:
        invmat = build_invmat()

    wnorm = float('inf')
    comp_norms = [float('inf')] * len(gf_w.components)
    its = 0
    history = []
    while not done(wnorm, comp_norms) and its < maxits:
        if not freeze_jacobian:
            invmat = build_invmat()
        rhs.data = b.mat * sold.vec
        rhs.data -= b.mat * s.vec
        a.Apply(s.vec, As)
        rhs.data -= As
        w.data = invmat * rhs
        s.vec.data += w
        wnorm = w.Norm()
        gf_w.vec.data = w
        comp_norms = [c.vec.Norm() for c in gf_w.components]
        history.append((wnorm, comp_norms))
        its += 1
        log.debug("Newton it %2d  |w|=%.6e  comps=%s", its, wnorm,
                  ["%.6e" % v for v in comp_norms])

    return NewtonResult(done(wnorm, comp_norms), its, wnorm, comp_norms, history)
