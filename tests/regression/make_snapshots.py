"""Golden regression snapshots for the CH, Model H and AGG cases.

    python tests/regression/make_snapshots.py           # write the goldens
    python tests/regression/make_snapshots.py --check   # run every case twice in tmp, compare

ch_random and chns_h_interface were written by the original CH and CHNS solvers.
The AGG cases load bubble.vol, because Netgen meshes that rectangle differently
on macOS and Linux.
Each case runs in its own subprocess, so NGSolve's global state starts fresh.
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = ["ch_random", "chns_h_interface", "chns_agg_bubble", "chns_agg_bubble_limited"]
# Relative to each array's largest entry; leaves room for macOS/Linux round-off.
RTOL = dict.fromkeys(CASES, 1e-9) | {"chns_agg_bubble_limited": 1e-7}  # pressure differs by 2e-8
MASS_ATOL = 1e-14  # limiter mass change is zero up to round-off


# ── cases (run inside the child process) ─────────────────────────────────────

def case_ch_random():
    sys.path.insert(0, str(ROOT))
    import ngsolve as ngs
    from netgen.geom2d import unit_square
    from phasefield_dg import ic
    from phasefield_dg.config import (Config, DiscretisationConfig, PhysicsConfig,
                                      TimeSteppingConfig)
    from phasefield_dg.models import get_model
    from phasefield_dg.stepping import FixedStep

    tau = 1e-6
    cfg = Config(
        physics=PhysicsConfig(model="CH", M_mob=1.0, lambda_ch=1e-2, velocity=(2.0, 2.0)),
        discretisation=DiscretisationConfig(order=2, penalty_param=4.0),
        time_stepping=TimeSteppingConfig(tau=tau, newton_tol=20.0, newton_maxits=100))
    mesh = ngs.Mesh(unit_square.GenerateMesh(maxh=0.1))
    model = get_model(cfg)
    fes = model.spaces(mesh)
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    cfg.initial_condition.type = "random"
    cfg.initial_condition.spinodal_seed = 42
    ic.apply(model, s, sold, mesh, cfg)
    dt = ngs.Parameter(tau)
    a, b = model.forms(fes, dt, sold)
    stepper = FixedStep(s, sold, a, b, dt, newton_options=model.newton_options(fes),
                        taskmanager=False)
    for _ in range(5):
        stepper.step(tau)
    return {"c": s.components[0].vec.FV().NumPy().copy(),
            "mu": s.components[1].vec.FV().NumPy().copy()}


def _chns_run(cfg, mesh_fn, steps=3):
    import ngsolve as ngs
    from phasefield_dg import ic
    from phasefield_dg.models import get_model
    from phasefield_dg.stepping import AdaptiveStepDoubling

    ngs.SetNumThreads(cfg.runtime.num_threads)
    mesh = mesh_fn(cfg)
    model = get_model(cfg)
    fes = model.spaces(mesh)
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    ts = cfg.time_stepping
    dt = ngs.Parameter(ts.dt_init)
    a, b = model.forms(fes, dt, sold)
    ic.apply(model, s, sold, mesh, cfg)
    limiter, lim_stats = None, []
    if cfg.discretisation.limiter:
        from phasefield_dg.limiter import BoundLimiter
        lim = BoundLimiter(mesh, fes.components[model.c_index], (-1.0, 1.0),
                           cfg.discretisation.order)

        def limiter(s):
            lim_stats.append(lim.apply(s.components[model.c_index]))
    stepper = AdaptiveStepDoubling(
        s, sold, a, b, dt, mesh, newton_options=model.newton_options(fes),
        tolerances=model.error_tolerances(), dt_min=ts.dt_min, dt_max=ts.dt_max,
        reassemble_b=model.reassemble_b, taskmanager=True, limiter=limiter)
    dt_val, hist = ts.dt_init, []
    for _ in range(steps):
        r = stepper.step(dt_val)
        hist.append((dt_val, float(r.accepted), r.dt_new))
        dt_val = r.dt_new
    out = {"s": s.vec.FV().NumPy().copy(), "dt_hist": np.array(hist)}
    if lim_stats:  # one row per accepted step
        out["lim_counts"] = np.array([(x.n_limited, x.n_mean_clipped) for x in lim_stats], float)
        out["lim_mass"] = np.array([x.mass_change for x in lim_stats])
        out["lim_range"] = np.array([(x.min_before, x.max_before) for x in lim_stats])
    return out


def case_chns_h_interface():
    sys.path.insert(0, str(ROOT))
    import ngsolve as ngs
    from netgen.geom2d import unit_square
    from phasefield_dg.config import Config
    cfg = Config()
    cfg.physics.model = "H"
    cfg.physics.rho2, cfg.physics.eta2 = cfg.physics.rho1, cfg.physics.eta1
    cfg.physics.eps_ch = 0.01
    cfg.initial_condition.type = "perturbed_interface"
    return _chns_run(cfg, lambda c: ngs.Mesh(unit_square.GenerateMesh(maxh=0.1)))


def case_chns_agg_bubble(limiter=False, stored_mesh=True):
    sys.path.insert(0, str(ROOT))
    import ngsolve as ngs
    from netgen.geom2d import SplineGeometry
    from phasefield_dg.config import Config

    def mesh_fn(c):
        if stored_mesh:
            return ngs.Mesh(str(HERE / "bubble.vol"))
        geo, L = SplineGeometry(), c.discretisation.domain_L
        geo.AddRectangle((0, 0), (L, 2 * L), bcs=["bottom", "right", "top", "left"])
        return ngs.Mesh(geo.GenerateMesh(maxh=L / 10))

    cfg = Config()
    cfg.physics.model = "AGG"
    cfg.initial_condition.type = "bubble"
    cfg.discretisation.limiter = limiter
    return _chns_run(cfg, mesh_fn)


def case_chns_agg_bubble_limited():
    return case_chns_agg_bubble(limiter=True)


def case_chns_agg_bubble_generated():
    """Not a golden: reference for the command line, which generates its own mesh."""
    return case_chns_agg_bubble(stored_mesh=False)


# ── driver ───────────────────────────────────────────────────────────────────

def run_case(name, out):
    """Run one case in a fresh interpreter, write it to `out`, return seconds."""
    t0 = time.perf_counter()
    subprocess.run([sys.executable, __file__, "--case", name, "--out", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    return time.perf_counter() - t0


def max_rel_diff(a_path, b_path):
    a, b = np.load(a_path), np.load(b_path)
    assert sorted(a.files) == sorted(b.files), (a.files, b.files)
    worst = 0.0
    for k in a.files:
        if k == "lim_mass":
            assert np.abs(a[k]).max() < MASS_ATOL and np.abs(b[k]).max() < MASS_ATOL
            continue
        assert a[k].shape == b[k].shape, (k, a[k].shape, b[k].shape)
        scale = max(np.abs(b[k]).max(), np.finfo(float).tiny)
        worst = max(worst, np.abs(a[k] - b[k]).max() / scale)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.case:
        np.savez(args.out, **globals()["case_" + args.case]())
        return

    if not args.check:
        for name in CASES:
            print(f"{name}: {run_case(name, HERE / (name + '.npz')):.1f} s")
        return

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name in CASES:
            r1, r2 = Path(tmp, name + "_1.npz"), Path(tmp, name + "_2.npz")
            t1, t2 = run_case(name, r1), run_case(name, r2)
            d_runs = max_rel_diff(r1, r2)
            d_gold = max_rel_diff(r1, HERE / (name + ".npz"))
            good = max(d_runs, d_gold) <= RTOL[name]
            ok &= good
            print(f"{name}: run-vs-run {d_runs:.2e}  run-vs-golden {d_gold:.2e}  "
                  f"time {t1:.1f}/{t2:.1f} s  {'OK' if good else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
