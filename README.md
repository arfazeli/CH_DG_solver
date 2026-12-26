# PhaseField-DG

Discontinuous Galerkin solvers for phase separation and incompressible two-phase flow, built on [NGSolve](https://ngsolve.org/).

<p align="center">
  <a href="docs/media/spinodal.mp4"><img src="docs/media/spinodal.gif" height="300" alt="Spinodal decomposition (Cahn–Hilliard)"></a>
  <a href="docs/media/rising_bubble.mp4"><img src="docs/media/rising_bubble.gif" height="300" alt="Rising bubble with a 1:1000 density ratio on an adaptive mesh (AGG)"></a>
</p>
<p align="center"><em>Left: spinodal decomposition (Cahn–Hilliard). Right: rising bubble with a 1:1000 density ratio on an adaptive mesh (AGG).</em></p>

## Models

| Model | Use it for |
|---|---|
| [Cahn–Hilliard](phasefield_dg/models/ch.py) | Phase separation with a prescribed velocity |
| [Model H](phasefield_dg/models/chns_h.py) | Two-phase flow with matched densities and viscosities |
| [AGG](phasefield_dg/models/chns_agg.py) | Two-phase flow with different densities and viscosities ([Abels, Garcke & Grün, 2011](https://arxiv.org/abs/1104.1336)) |

All models use interior-penalty DG and a shared Newton solver. The coupled models use adaptive time stepping, an optional limiter keeps the phase field within its bounds, and the mesh can follow the interfaces.

## Quick start

Requires Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run a case and convert the results for [ParaView](https://www.paraview.org/):

```bash
python -m phasefield_dg run cases/bubble_agg.yaml --out runs/bubble
python -m phasefield_dg post runs/bubble
```

Then open `runs/bubble/transient.pvd`. Override any setting with `--set`, and continue a run from its last checkpoint:

```bash
python -m phasefield_dg run cases/bubble_agg.yaml --out runs/coarse --set maxh=0.005
python -m phasefield_dg run runs/coarse/config.yaml --set restart=true
```

### Adaptive meshes

With `amr: true` the run starts on a coarse mesh of size `maxh` that is refined around the interfaces and coarsened again behind them:

```bash
python -m phasefield_dg run cases/spinodal_amr.yaml --out runs/amr
```

| Setting | Meaning |
|---|---|
| `amr_levels` | The finest cells are about `maxh / 2**amr_levels` |
| `amr_every` | Accepted steps between mesh updates |
| `amr_theta` | Largest change of the phase field across a cell, relative to its range. Smaller values refine more |
| `amr_buffer` | Extra distance refined around the interfaces |

## Tests

```bash
python -m pytest -q tests
```

The regression tests compare short CH, Model H and AGG runs with stored results.


## License

[MIT](LICENSE)
