"""Solver output: VTK snapshots, .sol state save/restart, and sol -> vtu conversion."""
import logging
import os
from pathlib import Path

import ngsolve as ngs

log = logging.getLogger(__name__)


def _named_coefs(mesh, s, model):
    coefs = []
    for gf in s.components:
        if mesh.dim == 2 and gf.dim == 2:
            # pad to 3 components so ParaView Surface LIC works on a 2D mesh
            coefs.append(ngs.CoefficientFunction((gf[0], gf[1], 0)))
        else:
            coefs.append(gf)
    return coefs, list(model.components)


def write_vtk(mesh, s, model, filename, subdivision=1):
    """Write one VTU of every model component; return the path with .vtu."""
    filename = str(filename)
    if filename.endswith(".vtu"):
        filename = filename[:-4]
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    coefs, names = _named_coefs(mesh, s, model)
    # fresh VTKOutput each call so its internal counter never appends a suffix
    ngs.VTKOutput(ma=mesh, coefs=coefs, names=names, filename=filename,
                  subdivision=subdivision).Do()
    return filename + ".vtu"


def state_path(directory, t):
    # Keep legacy names only when eight decimal places retain the exact time.
    stamp = f"{t:.8f}"
    if float(stamp) != t:
        stamp = repr(float(t))
    return str(Path(directory) / f"result_{stamp}.sol")


def _time_of(path):
    return float(Path(path).stem.split("_")[-1])


def _sorted_states(directory):
    return sorted(Path(directory).glob("*.sol"), key=_time_of)


def save_state(s, directory, t):
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = state_path(directory, t)
    s.Save(path)
    return path


def load_state(s, path):
    s.Load(str(path))


def find_last_state(directory):
    """Return (path, t) of the .sol file with the largest time in its name."""
    states = _sorted_states(directory)
    if not states:
        raise FileNotFoundError(f"no .sol state files found in {directory}")
    return str(states[-1]), _time_of(states[-1])


def save_mesh(mesh, directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = str(Path(directory) / "mesh.vol")
    mesh.ngmesh.Save(path)
    return path


def load_mesh(directory):
    return ngs.Mesh(str(Path(directory) / "mesh.vol"))


def write_pvd(path, entries):
    """Write a ParaView collection; entries are (time, relative_vtu_path)."""
    lines = ['<?xml version="1.0"?>\n',
             '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n',
             '<Collection>\n']
    lines += ['<DataSet timestep="%.16e" group="" part="0" file="%s"/>\n' % (t, f)
              for t, f in entries]
    lines += ['</Collection>\n', '</VTKFile>\n']
    Path(path).write_text("".join(lines))
    return str(path)


def sol_to_vtu(run_dir, model, mesh=None, subdivision=2, delete_sol=False):
    """Convert <run_dir>/sol/*.sol to <run_dir>/vtu/*.vtu and write transient.pvd.

    A state with its own .vol file (adaptive meshes) is read on that mesh.
    Serial: VTKOutput is not thread-safe, and a process pool isn't worth it here.
    """
    run_dir = Path(run_dir)
    if mesh is None:
        mesh = load_mesh(run_dir)
    s = None
    entries = []
    states = _sorted_states(run_dir / "sol")
    log.info("converting %d .sol files in %s", len(states), run_dir / "sol")
    for sol in states:
        own_mesh = sol.with_suffix(".vol")
        if own_mesh.exists():
            mesh = ngs.Mesh(str(own_mesh))
            s = None
        if s is None:
            s = ngs.GridFunction(model.spaces(mesh))
        load_state(s, sol)
        write_vtk(mesh, s, model, run_dir / "vtu" / sol.stem, subdivision=subdivision)
        entries.append((_time_of(sol), f"vtu/{sol.stem}.vtu"))
        if delete_sol:
            os.remove(sol)
            own_mesh.unlink(missing_ok=True)
    return write_pvd(run_dir / "transient.pvd", entries)
