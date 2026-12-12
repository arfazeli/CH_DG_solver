'''
Helper functions for weakform implementaiton
'''

import ngsolve as ngs

def Jump(u):
    return u - u.Other()

def avg(u):
    return (u + u.Other())/2

def gradavg(u):
    return (ngs.grad(u) + ngs.grad(u).Other())/2

def tanh(u):
    """Hyperbolic tangent as a NGSolve CoefficientFunction."""
    e = ngs.exp(2 * u)
    return (e - 1) / (e + 1)
