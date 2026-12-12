import numpy as np


class Limiter:
    """Bound-preserving slope limiter (Joshaghani) for linear DG elements.

    Clips a scalar GridFunction to [bounds[0], bounds[1]] element-wise
    by scaling the higher-order moments while preserving the cell average.
    """

    def __init__(self, mesh, bounds=(-1, 1), element_type="TRIG"):
        self.mesh         = mesh
        self.bounds       = bounds
        self.element_type = element_type

        if element_type == "TRIG":
            self._vertices = [(0, 0), (1, 0), (0, 1)]
        elif element_type == "TET":
            self._vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]

    def _ref_element_vertices_val(self, gfu, gfu_index):
        val      = []
        vertices = self._vertices
        if self.element_type == "TRIG":
            a = gfu.vec[gfu_index]
            b = gfu.vec[gfu_index + 1]
            c = gfu.vec[gfu_index + 2]
            for vx, vy in vertices:
                val.append((a - b - c) + (3*b + c)*vx + (2*c)*vy)
        elif self.element_type == "TET":
            a = gfu.vec[gfu_index]
            b = gfu.vec[gfu_index + 1]
            c = gfu.vec[gfu_index + 2]
            d = gfu.vec[gfu_index + 3]
            for vx, vy, vz in vertices:
                val.append((a - b - 2*c - 4*d)
                           + (4*b + 2*c + 4*d)*vx
                           + (6*c + 4*d)*vy
                           + 8*d*vz)
        return val

    def _vertices_gfu_val(self, gfu):
        n_el            = self.mesh.ne
        dof_per_el      = int(len(gfu.vec) / n_el)
        gfu_vert_val    = np.zeros((n_el, dof_per_el))
        for i in range(n_el):
            gfu_vert_val[i, :] = self._ref_element_vertices_val(gfu, i * dof_per_el)
        return gfu_vert_val

    def apply(self, gfu):
        r1, r2       = self.bounds
        n_el         = self.mesh.ne
        dof_per_el   = int(len(gfu.vec.FV().NumPy()) / n_el)
        vert_val     = self._vertices_gfu_val(gfu)
        quad_min     = vert_val.min(axis=1)
        quad_max     = vert_val.max(axis=1)
        theta        = np.ones(n_el, dtype=float)

        for i in range(n_el):
            nn = dof_per_el * i
            if gfu.vec[nn] < r1:
                gfu.vec[nn] = r1
            if gfu.vec[nn] > r2:
                gfu.vec[nn] = r2
            if quad_min[i] < r1:
                theta[i] = (gfu.vec[nn] - r1) / (gfu.vec[nn] - quad_min[i])
            if quad_max[i] > r2:
                theta2   = (gfu.vec[nn] - r2) / (gfu.vec[nn] - quad_max[i])
                theta[i] = min(theta[i], theta2)
            if theta[i] < 1:
                for k in range(1, dof_per_el):
                    gfu.vec[nn + k] = theta[i] * gfu.vec[nn + k]
