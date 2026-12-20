"""Initial conditions."""

import logging

import numpy as np

log = logging.getLogger(__name__)


def random_binary(s, mesh, seed=42, c_index=0, mu_index=1):
    """Each element's cell average of c is independently 0 or 1; higher-order DOFs and mu are 0."""
    vec = s.components[c_index].vec.FV().NumPy()
    n_el = mesh.ne
    dof_per_el = len(vec) // n_el

    rng = np.random.default_rng(seed=seed)
    values = rng.integers(0, 2, size=n_el).astype(float)

    for i in range(n_el):
        vec[i * dof_per_el] = values[i]
        for k in range(1, dof_per_el):
            vec[i * dof_per_el + k] = 0.0

    s.components[mu_index].Set(0.0)
    log.debug("IC set: random per-element binary (%d elements)", n_el)
