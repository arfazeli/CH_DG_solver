"""Golden regression snapshots for the CH and CHNS solvers.

    python tests/regression/make_snapshots.py           # write the three legacy goldens
    python tests/regression/make_snapshots.py --package # write package-only goldens
    python tests/regression/make_snapshots.py --check   # run every case twice in tmp, compare

CHNS cases need env CHNS_SRC pointing at a CHNS_DG_solver checkout.
Each case runs in its own subprocess: the two repos share module names
(weakform, solver, ic_bc, ...) and module-level state.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CH_ROOT = HERE.parents[1]
CASES = ["ch_random", "chns_h_interface", "chns_agg_bubble"]
RTOL = 1e-12
PKG_CASES = {  # package case -> golden it must match
    "pkg_ch_random": "ch_random",
    "pkgstep_chns_h_interface": "chns_h_interface",
    "pkgstep_chns_agg_bubble": "chns_agg_bubble",
    "pkg_chns_h_interface": "chns_h_interface",
    "pkg_chns_agg_bubble": "pkg_chns_agg_bubble",
    "pkg_chns_agg_bubble_limited": "pkg_chns_agg_bubble_limited",
}


# ── cases (run inside the child process) ─────────────────────────────────────

def case_ch_random():
    os.chdir(CH_ROOT)                      # config.yaml is read from cwd
    sys.path.insert(0, str(CH_ROOT))
    sys.modules["netgen.gui"] = types.ModuleType("netgen.gui")  # headless: ch.py imports it
    from netgen.geom2d import unit_square
    from ngsolve import Mesh
    from config import params
    from ch import CahnHilliardSolver
    from ic_bc import set_initial_conditions

    assert (params.order, params.tau, params.amr) == (2, 1e-6, False), "config.yaml changed"
    ch = CahnHilliardSolver(Mesh(unit_square.GenerateMesh(maxh=0.1)))
    set_initial_conditions(ch, seed=42)
    ch._rebuild_solver_objects()
    for _ in range(5):
        ch.time_step()
    return {"c": ch.s.components[0].vec.FV().NumPy().copy(),
            "mu": ch.s.components[1].vec.FV().NumPy().copy()}


def _chns_run(mesh_fn, steps=3, package_stepper=False, **overrides):
    src = os.environ.get("CHNS_SRC")
    if not src:
        sys.exit("CHNS_SRC is not set")
    sys.path.insert(0, src)
    import user_settings as params
    for k, v in overrides.items():
        setattr(params, k, v)
    from chns import CHNSSolver
    from ic_bc import set_initial_conditions

    chns = CHNSSolver(mesh_fn(params))
    set_initial_conditions(chns)
    if package_stepper:
        sys.path.insert(0, str(CH_ROOT))
        from phasefield_dg.stepping import AdaptiveStepDoubling
        stepper = AdaptiveStepDoubling(
            chns.s, chns.sold, chns.solver.a, chns.solver.b, chns.dt, chns.mesh,
            newton_options=dict(tol=params.newton_tol, maxits=params.newton_maxits,
                                components=(0, 2), freeze_jacobian=True,
                                freedofs=chns.fes.FreeDofs()),
            tolerances={0: params.local_tol_u, 2: params.local_tol},
            dt_min=params.dt_min, dt_max=params.dt_max,
            reassemble_b=(params.model == "AGG"))

        def take_step(dt):
            r = stepper.step(dt)
            return r.accepted, r.dt_new
    else:
        def take_step(dt):
            accepted, dt_new, *_ = chns.adaptive_step(dt)
            return accepted, dt_new
    dt, hist = params.dt_init, []
    for _ in range(steps):
        accepted, dt_new = take_step(dt)
        hist.append((dt, float(accepted), dt_new))
        dt = dt_new
    return {"s": chns.s.vec.FV().NumPy().copy(), "dt_hist": np.array(hist)}


def _h_interface_mesh(p):
    import ngsolve as ngs
    from netgen.geom2d import unit_square
    p.rho2, p.eta2 = p.rho1, p.eta1    # Model H requires matched phases
    return ngs.Mesh(unit_square.GenerateMesh(maxh=0.1))


def _agg_bubble_mesh(p):
    import ngsolve as ngs
    from netgen.geom2d import SplineGeometry
    geo, L = SplineGeometry(), p.domain_L
    geo.AddRectangle((0, 0), (L, 2 * L), bcs=["bottom", "right", "top", "left"])
    return ngs.Mesh(geo.GenerateMesh(maxh=L / 10))


# eps_ch: the default 0.0008 overflows helpers.tanh (exp(2u)) to NaN on the unit square
H_INTERFACE = dict(model="H", IC_TYPE="perturbed_interface", eps_ch=0.01)
AGG_BUBBLE = dict(model="AGG", IC_TYPE="bubble")


def case_chns_h_interface():
    return _chns_run(_h_interface_mesh, **H_INTERFACE)


def case_chns_agg_bubble():
    return _chns_run(_agg_bubble_mesh, **AGG_BUBBLE)


def case_pkgstep_chns_h_interface():
    return _chns_run(_h_interface_mesh, package_stepper=True, **H_INTERFACE)


def case_pkgstep_chns_agg_bubble():
    return _chns_run(_agg_bubble_mesh, package_stepper=True, **AGG_BUBBLE)


def case_pkg_ch_random():
    sys.path.insert(0, str(CH_ROOT))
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


def _pkg_chns_run(cfg, mesh_fn, steps=3):
    """Package-only CHNS run; same construction order as legacy chns.py."""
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
    if lim_stats:  # one row per limiter call (converged sub-step)
        out["lim_counts"] = np.array([(x.n_limited, x.n_mean_clipped) for x in lim_stats], float)
        out["lim_mass"] = np.array([x.mass_change for x in lim_stats])
        out["lim_range"] = np.array([(x.min_before, x.max_before) for x in lim_stats])
    return out


def case_pkg_chns_h_interface():
    sys.path.insert(0, str(CH_ROOT))
    import ngsolve as ngs
    from netgen.geom2d import unit_square
    from phasefield_dg.config import Config
    cfg = Config()
    cfg.physics.model = "H"
    cfg.physics.rho2, cfg.physics.eta2 = cfg.physics.rho1, cfg.physics.eta1
    cfg.physics.eps_ch = 0.01
    cfg.initial_condition.type = "perturbed_interface"
    return _pkg_chns_run(cfg, lambda c: ngs.Mesh(unit_square.GenerateMesh(maxh=0.1)))


def case_pkg_chns_agg_bubble(limiter=False):
    sys.path.insert(0, str(CH_ROOT))
    import ngsolve as ngs
    from netgen.geom2d import SplineGeometry
    from phasefield_dg.config import Config

    def mesh_fn(c):
        geo, L = SplineGeometry(), c.discretisation.domain_L
        geo.AddRectangle((0, 0), (L, 2 * L), bcs=["bottom", "right", "top", "left"])
        return ngs.Mesh(geo.GenerateMesh(maxh=L / 10))

    cfg = Config()
    cfg.physics.model = "AGG"
    cfg.initial_condition.type = "bubble"
    cfg.discretisation.limiter = limiter
    return _pkg_chns_run(cfg, mesh_fn)


def case_pkg_chns_agg_bubble_limited():
    return case_pkg_chns_agg_bubble(limiter=True)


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
        assert a[k].shape == b[k].shape, (k, a[k].shape, b[k].shape)
        scale = max(np.abs(b[k]).max(), np.finfo(float).tiny)
        worst = max(worst, np.abs(a[k] - b[k]).max() / scale)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--package", action="store_true", help="select package-only goldens")
    args = ap.parse_args()

    if args.case:
        np.savez(args.out, **globals()["case_" + args.case]())
        return

    cases = [name for name, golden in PKG_CASES.items() if name == golden] if args.package else CASES
    if not args.check:
        for name in cases:
            print(f"{name}: {run_case(name, HERE / (name + '.npz')):.1f} s")
        return

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name in cases:
            r1, r2 = Path(tmp, name + "_1.npz"), Path(tmp, name + "_2.npz")
            t1, t2 = run_case(name, r1), run_case(name, r2)
            d_runs = max_rel_diff(r1, r2)
            d_gold = max_rel_diff(r1, HERE / (name + ".npz"))
            good = d_runs <= RTOL and d_gold <= RTOL
            ok &= good
            print(f"{name}: run-vs-run {d_runs:.2e}  run-vs-golden {d_gold:.2e}  "
                  f"time {t1:.1f}/{t2:.1f} s  {'OK' if good else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
