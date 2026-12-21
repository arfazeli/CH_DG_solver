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


def prepare_fixed_mesh(mesh):
    """Bypass the pinned build's first-level triangular L2 prolongation crash.

    A hierarchy update with no marked cells leaves connectivity, coordinates
    and DG numbering intact. Do this once, before constructing any spaces.
    This is for fixed meshes only, not a multigrid or adaptive hierarchy.
    """
    if mesh.dim != 2 or mesh.levels != 1 or ngs.__version__ != "6.2.2404-51-gaa4ae2b4e":
        return
    if not all(el.type == ngs.ET.TRIG for el in mesh.Elements()):
        return
    count = mesh.ne
    flags = [el.refine for el in mesh.ngmesh.Elements2D()]
    for el in mesh.Elements():
        mesh.SetRefinementFlag(el, False)
    mesh.Refine()
    if mesh.ne != count or mesh.levels != 2:
        raise RuntimeError("unexpected mesh change during fixed-space setup")
    for el, flag in zip(mesh.ngmesh.Elements2D(), flags):
        el.refine = flag


def fixed_l2(mesh, **kwargs):
    prepare_fixed_mesh(mesh)
    return ngs.L2(mesh, **kwargs)
