"""Run one fixed-mesh case and checkpoint accepted solutions."""
import csv
import os
import shutil
from dataclasses import asdict, dataclass
from math import isfinite, ulp
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import ngsolve as ngs
import yaml
from netgen.geom2d import SplineGeometry

from phasefield_dg import ic, io
from phasefield_dg.config import load_yaml
from phasefield_dg.limiter import BoundLimiter
from phasefield_dg.models import get_model
from phasefield_dg.stepping import AdaptiveStepDoubling, FixedStep


@dataclass
class RunSummary:
    t: float
    steps: int
    rejects: int
    newton_failures: int
    out_dir: Path


def _resume(directory, cfg, adaptive):
    saved = load_yaml(directory / "config.yaml")
    if (saved.physics != cfg.physics or saved.discretisation.order != cfg.discretisation.order
            or saved.time_stepping.adaptive != adaptive):
        raise ValueError("restart requires the saved physics, order and stepping mode")
    path, checkpoint = io.find_last_state(directory / "sol")
    for key in ("limiter", "penalty_param", "eps_p"):
        if getattr(saved.discretisation, key) != getattr(cfg.discretisation, key):
            raise ValueError(f"restart requires the saved discretisation.{key}")
    # The log is flushed on each attempt, checkpoints only every save_every
    # accepted steps. Keep retries at the checkpoint time, not later states.
    count, t, dt = 0, 0.0, None
    with (directory / "log.csv").open("rb") as stream:
        header = next(csv.reader([stream.readline().decode()]))
        end = stream.tell()
        while line := stream.readline():
            if not line.endswith(b"\n"):
                break  # interrupted write
            fields = next(csv.reader([line.decode()]))
            row = dict(zip(header, fields, strict=True))
            attempt_t = float(row["t"])
            if attempt_t > checkpoint:
                break
            accepted = int(row["accepted"])
            valid_time = attempt_t > t if accepted else attempt_t == t
            if accepted not in (0, 1) or not valid_time:
                raise ValueError("inconsistent time or acceptance flag in restart log")
            count += accepted
            t, dt = attempt_t, float(row["dt_new"])
            end = stream.tell()
        trim = end if end < os.fstat(stream.fileno()).st_size else None
    if path != io.state_path(directory / "sol", t):
        raise ValueError("last state does not match the restart log")
    return path, count, t, dt, trim


def _restore_log(path, end):
    # Back up the original before discarding work not represented by the state.
    with path.open("rb") as source, NamedTemporaryFile(
            dir=path.parent, prefix="log.csv.", suffix=".bak", delete=False) as backup:
        shutil.copyfileobj(source, backup)
    with path.open("r+b") as stream:
        stream.truncate(end)


def run(cfg, *, out_dir=None, max_steps=None, gui=False) -> RunSummary:
    disc, ts, output = cfg.discretisation, cfg.time_stepping, cfg.output
    if disc.amr:
        raise NotImplementedError("adaptive mesh refinement is not supported yet")
    model = get_model(cfg)
    adaptive = model.name != "CH" if ts.adaptive is None else ts.adaptive
    directory = Path(output.out_dir if out_dir is None else out_dir)
    threads = int(os.environ.get("NGS_NUM_THREADS", cfg.runtime.num_threads))
    if threads < 1 or disc.order < 1 or (max_steps is not None and max_steps < 0):
        raise ValueError("threads and order must be positive and max-steps nonnegative")
    if ts.save_every < 1 or output.vtk_every < 0:
        raise ValueError("save_every must be positive and vtk_every nonnegative")
    if not isfinite(ts.t_final) or ts.t_final < 0:
        raise ValueError("t_final must be finite and nonnegative")
    if adaptive and not (0 < ts.dt_min <= ts.dt_max and isfinite(ts.dt_max)):
        raise ValueError("expected 0 < dt_min <= dt_max")
    ngs.SetNumThreads(threads)
    if gui:
        import netgen.gui

    state, count, t, dt = None, 0, 0.0, None
    if ts.restart:
        state, count, t, dt, trim = _resume(directory, cfg, adaptive)
        mesh = io.load_mesh(directory)
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"{directory} is not empty, choose --out or set restart=true")
        if not all(isfinite(x) and x > 0 for x in (disc.domain_width, disc.domain_height, disc.maxh)):
            raise ValueError("domain dimensions and maxh must be finite and positive")
        geo = SplineGeometry()
        geo.AddRectangle((0, 0), (disc.domain_width, disc.domain_height),
                         bcs=["bottom", "right", "top", "left"])
        mesh = ngs.Mesh(geo.GenerateMesh(maxh=disc.maxh))
    if dt is None:
        dt = ts.dt_init if adaptive else ts.tau
    if not isfinite(dt) or dt <= 0:
        raise ValueError("time step must be finite and positive")

    fes = model.spaces(mesh)
    s, sold = ngs.GridFunction(fes), ngs.GridFunction(fes)
    if state:
        io.load_state(s, state)
        sold.vec.data = s.vec
    elif model.name == "CH":
        ic.apply(model, s, sold, mesh, cfg)
    parameter = ngs.Parameter(dt)
    a, b = model.forms(fes, parameter, sold)
    if not state and model.name != "CH":
        ic.apply(model, s, sold, mesh, cfg)
    c = s.components[model.c_index]
    if gui:
        ngs.Draw(c, mesh, "c")

    options = dict(newton_options=model.newton_options(fes), reassemble_b=model.reassemble_b)
    if disc.limiter:
        limiter = BoundLimiter(mesh, fes.components[model.c_index], model.bounds, disc.order)
        options["limiter"] = lambda solution: limiter.apply(solution.components[model.c_index])
    if adaptive:
        tolerances = ({model.c_index: ts.local_tol} if model.name == "CH"
                      else model.error_tolerances())
        if not all(isfinite(v) and v > 0 for v in tolerances.values()):
            raise ValueError("adaptive tolerances must be finite and positive")
        stepper = AdaptiveStepDoubling(s, sold, a, b, parameter, mesh, tolerances=tolerances,
                                       dt_min=ts.dt_min, dt_max=ts.dt_max, **options)
    else:
        stepper = FixedStep(s, sold, a, b, parameter, taskmanager=False, **options)

    if not ts.restart:
        directory.mkdir(parents=True, exist_ok=True)
        resolved = asdict(cfg)
        resolved["runtime"]["num_threads"] = threads
        resolved["time_stepping"]["adaptive"] = adaptive
        resolved["output"]["out_dir"] = str(directory)
        with (directory / "config.yaml").open("x") as stream:
            yaml.safe_dump(resolved, stream, sort_keys=False)
        _save_mesh(mesh, directory)

    if ts.restart and trim is not None:
        _restore_log(directory / "log.csv", trim)
    start = t
    steps = rejects = failures = 0
    saved_t = t if state else None
    with (directory / "log.csv").open("a" if ts.restart else "x", newline="") as stream:
        log = csv.writer(stream)
        if not ts.restart:
            log.writerow(["t", "dt", "accepted", "its", "dt_new",
                          *("error_" + name for name in model.components), "mass"])
        while t < ts.t_final and (max_steps is None or steps + rejects < max_steps):
            trial = min(dt, ts.t_final - t)
            if t + trial <= t:
                raise ValueError("time step too small to advance time")
            result = stepper.step(trial)
            failures += sum(not n.converged for n in result.newton)
            if result.accepted:
                steps += 1
                # Avoid accumulating roundoff over long fixed-step runs.
                t = t + trial if adaptive else start + steps * dt
                if ts.t_final - t <= ulp(ts.t_final):
                    t = ts.t_final
                count += 1
                if gui:
                    ngs.Redraw()
            else:
                rejects += 1
            if adaptive:
                dt = result.dt_new
            errors = result.errors or ("",) * len(model.components)
            log.writerow([t, trial, int(result.accepted), result.its, dt, *errors,
                          ngs.Integrate(c, mesh)])
            stream.flush()
            if result.accepted:
                if count % ts.save_every == 0:
                    saved_t = t
                    _save(s, directory, t)
                if output.vtk_every and count % output.vtk_every == 0:
                    stem = Path(io.state_path(directory / "sol", t)).stem
                    io.write_vtk(mesh, s, model, directory / "vtu" / stem)
            elif not adaptive or trial <= ts.dt_min:
                if t != saved_t:
                    _save(s, directory, t)
                raise RuntimeError("step rejected at dt_min" if adaptive else "fixed-step Newton failed")

    if t != saved_t:
        _save(s, directory, t)
    return RunSummary(t, steps, rejects, failures, directory)


def _save_mesh(mesh, directory):
    # Netgen prints 16 decimal places, losing bits on small domains.
    path = Path(io.save_mesh(mesh, directory))
    lines = path.read_text().splitlines(keepends=True)
    start = lines.index("points\n") + 2
    points = mesh.ngmesh.Coordinates()
    if int(lines[start - 1]) != len(points):
        raise ValueError("unexpected point count in mesh.vol")
    lines[start:start + len(points)] = [f"{x:.17g} {y:.17g} 0\n" for x, y in points]
    path.write_text("".join(lines))


def _save(s, directory, t):
    path = Path(io.state_path(directory / "sol", t))
    if path.exists():
        raise FileExistsError(f"state already exists: {path}")
    # A failed or interrupted Save must not leave a discoverable checkpoint.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        complete = io.save_state(s, staging, t)
        os.link(complete, path)  # atomic publication without overwriting a state
