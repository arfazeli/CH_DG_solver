"""DG face helpers shared by the CH and CHNS weak forms."""

import ngsolve as ngs


def jump(u):
    return u - u.Other()


Jump = jump


def avg(u):
    return (u + u.Other())/2


def gradavg(u):
    return (ngs.grad(u) + ngs.grad(u).Other())/2


def tanh(u):
    """Hyperbolic tangent as a NGSolve CoefficientFunction."""
    e = ngs.exp(2 * u)
    return (e - 1) / (e + 1)


def ip_penalty(penalty_param, order):
    """Interior-penalty coefficient alpha = penalty_param * order**2 / h."""
    return penalty_param * order**2 / ngs.specialcf.mesh_size
