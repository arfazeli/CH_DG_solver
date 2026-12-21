import ngsolve as ngs
from netgen.geom2d import SplineGeometry


def square_mesh(maxh, width=1.0, height=1.0):
    """Build each test mesh from a fresh rectangle with unit-square boundary names."""
    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (width, height), bcs=["bottom", "right", "top", "left"])
    return ngs.Mesh(geo.GenerateMesh(maxh=maxh))
