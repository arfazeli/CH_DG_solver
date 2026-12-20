"""Interface every phase-field model implements."""

from typing import Protocol

import ngsolve as ngs


class Model(Protocol):
    name: str
    components: tuple[str, ...]
    bounds: tuple[float, float]  # bounds of the phase field c
    c_index: int                 # index of c in the product space
    reassemble_b: bool

    def spaces(self, mesh) -> ngs.FESpace:
        ...

    def forms(self, fes, dt: ngs.Parameter, sold) -> tuple:
        """Return (a, b): a nonlinear and not assembled, b assembled.
        dt is read through the Parameter so the step can change without rebuilding."""
        ...

    def newton_options(self, fes) -> dict:
        """Keyword arguments for phasefield_dg.newton.solve."""
        ...

    # Optional: adaptive models only; fixed-step models (CH) may omit it.
    def error_tolerances(self) -> dict:
        """{component index: local error tolerance} for AdaptiveStepDoubling."""
        ...
