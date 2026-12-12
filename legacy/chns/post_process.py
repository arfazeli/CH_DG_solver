"""
Post-processor for the CHNS solver.

Converts .sol files saved by chns.py into .vtu files for Paraview and
writes a transient.pvd time-series index file.

Usage (after chns.py has finished):
    python post_process.py

Output:
    solution/vtu/result_<time>.vtu   -- one file per saved time step
    solution/transient.pvd           -- Paraview time-series collection

The .sol filename encodes the simulation time (result_0.00012345.sol),
which is extracted to set the correct timestep in the .pvd file.
"""

import os
from pathlib import Path
from multiprocessing.pool import Pool
from multiprocessing import cpu_count

from netgen.geom2d import SplineGeometry
import ngsolve as ngs

import user_settings as params


# ---------------------------------------------------------------------------
#  Per-file worker  (runs in a separate process via multiprocessing.Pool)
# ---------------------------------------------------------------------------

def _sol_to_vtu(gfu : ngs.comp.GridFunction, sol_path_str : str,
                delete_sol : bool, subdivision : int, mesh : ngs.comp.Mesh) -> str:
    """Load one .sol file and write the corresponding .vtu.

    Parameters
    ----------
    gfu          : GridFunction   pre-allocated on the CHNS FESpace
    sol_path_str : str            path to the .sol file
    delete_sol   : bool           remove the .sol file after conversion
    subdivision  : int            VTK element subdivision for smoother output
    mesh         : ngsolve.Mesh   the mesh the solution lives on

    Returns
    -------
    str   entry line for the .pvd file
    """
    sol_name  = Path(sol_path_str).stem          # e.g. result_0.00012345
    time_str  = sol_name.split('_')[-1]           # e.g. 0.00012345
    filename  = 'solution/vtu/' + sol_name        # no extension — VTKOutput adds .vtu

    gfu.Load(sol_path_str)

    # Pad velocity with zero z-component so ParaView Surface LIC works on the
    # 2D mesh (LIC requires a 3-component vector on a planar surface).
    u    = gfu.components[0]
    u_3d = ngs.CoefficientFunction((u[0], u[1], 0))

    ngs.VTKOutput(
        ma         = mesh,
        coefs      = [u_3d,                # velocity   u  (3-component)
                      gfu.components[1],   # pressure   p
                      gfu.components[2],   # phase      c
                      gfu.components[3]],  # chem. pot  mu
        names      = ["u", "p", "c", "mu"],
        filename   = filename,
        subdivision= subdivision,
    ).Do()

    if delete_sol:
        os.remove(sol_path_str)

    return '<DataSet timestep="%e" group="" part="0" file="%s"/>\n' % (
        float(time_str), 'vtu/' + sol_name + '.vtu'
    )


# ---------------------------------------------------------------------------
#  Main conversion routine
# ---------------------------------------------------------------------------

def sol_to_vtu(sol_dir : str = 'solution/sol/', delete_sol : bool = False, subdivision : int = 2) -> None:
    """Convert all .sol files in sol_dir to .vtu and write transient.pvd.

    Parameters
    ----------
    sol_dir    : str   directory containing the .sol files
    delete_sol : bool  delete each .sol file after conversion (default False)
    subdivision: int   VTK subdivision level per element (default 2)
    """
    os.makedirs('solution/vtu', exist_ok=True)

    pvd_path = 'solution/transient.pvd'
    if os.path.isfile(pvd_path):
        os.remove(pvd_path)

    # Rebuild the same mesh the solver used
    geo = SplineGeometry()
    L   = params.domain_L
    geo.AddRectangle((0, 0), (L, 2 * L), bcs=["bottom", "right", "top", "left"])
    mesh = ngs.Mesh(geo.GenerateMesh(maxh=params.maxh))
    mesh = ngs.Mesh("newmesh.vol")

    k   = params.order
    fes = ngs.FESpace([
        ngs.HDiv(mesh, order=k,     dgjumps=True),   # u
        ngs.L2  (mesh, order=k - 1, dgjumps=True),   # p
        ngs.L2  (mesh, order=k,     dgjumps=True),   # c
        ngs.L2  (mesh, order=k,     dgjumps=True),   # mu
    ])

    # Collect and sort .sol files by simulation time (encoded in filename)
    sol_files = sorted(
        Path(sol_dir).rglob('*.sol'),
        key=lambda p: float(p.stem.split('_')[-1])
    )
    sol_paths = [str(p) for p in sol_files]
    n_files   = len(sol_paths)

    if n_files == 0:
        print("No .sol files found in", sol_dir)
        return

    print("Converting {:d} .sol files → solution/vtu/ ...".format(n_files))

    # One GridFunction per worker process to avoid shared-state issues
    n_threads   = min(n_files, cpu_count())
    gfus        = [ngs.GridFunction(fes) for _ in range(n_threads)]
    output_list = [''] * n_files

    # NOTE: Pool (not ThreadPool) is required — VTKOutput is not thread-safe
    with Pool(processes=n_threads) as pool:
        results = [
            pool.apply_async(
                _sol_to_vtu,
                (gfus[i % n_threads], sol_paths[i], delete_sol, subdivision, mesh)
            )
            for i in range(n_files)
        ]
        for i, r in enumerate(results):
            output_list[i] = r.get()

    # Write .pvd collection file
    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="Collection" version="0.1"\n'
        'byte_order="LittleEndian"\ncompressor="vtkZLibDataCompressor">\n'
        '<Collection>\n'
    )
    footer = '</Collection>\n</VTKFile>'

    with open(pvd_path, 'w') as f:
        f.write(header)
        for line in output_list:
            f.write(line)
        f.write(footer)

    print("Done.  solution/transient.pvd written.")


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sol_to_vtu()
