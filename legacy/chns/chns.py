
import os
from pathlib import Path

from netgen.geom2d import SplineGeometry
import ngsolve as ngs

from weakform import ModelH , ModelAGG
from solver   import Solver
from ic_bc    import set_initial_conditions
import user_settings as params

ngs.SetNumThreads(params.num_threads)


# ---------------------------------------------------------------------------
#  Solver builder
# ---------------------------------------------------------------------------

class CHNSSolver:
    """Builds FESpace + weak forms, then delegates time-stepping to Solver.

    Attributes
    ----------
    mesh   : ngsolve.Mesh
    fes    : ProductFESpace  [HDiv, L2, L2, L2]
    dt     : ngsolve.Parameter  shared with the weak form and Solver
    solver : Solver             owns s, sold, and time-stepping logic
    """

    def __init__(self, mesh : ngs.comp.Mesh) -> None:
        self.mesh = mesh
        self._build()

    def _build(self):
        k = params.order

        Vu = ngs.HDiv(self.mesh, order=k,     dgjumps=True, dirichlet="left|right|bottom|top")
        Vp = ngs.L2  (self.mesh, order=k - 1, dgjumps=True)
        Vc = ngs.L2  (self.mesh, order=k,     dgjumps=True)
        Vm = ngs.L2  (self.mesh, order=k,     dgjumps=True)

        self.fes = ngs.FESpace([Vu, Vp, Vc, Vm])
        self.dt  = ngs.Parameter(params.dt_init)



        if params.model == "H":
            print("Initializing the H model solver.")
            forms = ModelH(self.fes, self.mesh, self.dt).build_wf()
            self.solver = Solver(self.fes, forms["a"], forms["b"], self.mesh, self.dt)
        elif params.model == "AGG":
            print("Initializing the AGG model solver.")
            sold = ngs.GridFunction(self.fes)
            forms = ModelAGG(self.fes, self.mesh, self.dt, sold).build_wf()
            self.solver = Solver(
                self.fes, forms["a"], forms["b"], self.mesh, self.dt,
                gf_sold=sold
            )
            self.solver.reassemble_b = True  # b must be refreshed each sub-step
        else:
            raise Exception("Choose one the implemented CHNS models : H or AGG")



    # -- convenience pass-throughs so ic_bc.py and main() work unchanged --

    @property
    def s(self):
        return self.solver.s

    @property
    def sold(self):
        return self.solver.sold

    def adaptive_step(self, dt : float, t : float = None) -> tuple:
        return self.solver.adaptive_step(dt, t=t)


# ---------------------------------------------------------------------------
#  Main time loop
# ---------------------------------------------------------------------------

def _sol_filename(t):
    return "solution/sol/result_{:.8f}.sol".format(round(t, 8))


def _find_last_sol():
    """Return (path, time) for the latest .sol file, or raise if none found."""
    sol_files = sorted(
        Path("solution/sol").glob("*.sol"),
        key=lambda p: float(p.stem.split("_")[-1])
    )
    if not sol_files:
        raise FileNotFoundError(
            "restart=True but no .sol files found in solution/sol/"
        )
    last = sol_files[-1]
    return str(last), float(last.stem.split("_")[-1])


def main():
    os.makedirs("solution/sol", exist_ok=True)

    geo = SplineGeometry()
    L   = params.domain_L
    geo.AddRectangle((0, 0), (L, 2 * L), bcs=["bottom", "right", "top", "left"])
    mesh = ngs.Mesh(geo.GenerateMesh(maxh=params.maxh))
    mesh.ngmesh.Save("newmesh.vol")
    
    chns = CHNSSolver(mesh)

    if params.restart:
        sol_path, t = _find_last_sol()
        chns.s.Load(sol_path)
        chns.sold.vec.data = chns.s.vec.data
        step = 0
        dt   = params.dt_init
        print("Restarting from {:s}  (t = {:.6e})".format(sol_path, t))
    else:
        set_initial_conditions(chns)
        chns.s.Save(_sol_filename(0.0))
        t    = 0.0
        step = 0
        dt   = params.dt_init

    log_mode = "a" if params.restart else "w"
    log_txt  = open("solution/log.txt", log_mode)
    log_csv  = open("solution/log.csv", log_mode)
    if not params.restart:
        log_csv.write("time,status,total_its,err_u,err_p,err_c,err_mu,dt_new\n")

    chns.solver.log_file = log_txt

    try:
        while t < params.t_final:
            print("\nStarting solve at t = {:.6e}".format(t))

            accepted, dt_new, err_u, err_p, err_c, err_mu, total_its = chns.adaptive_step(dt, t=t)

            status = "accepted" if accepted else "rejected"
            log_csv.write("{:.6e},{:s},{:d},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}\n".format(
                t, status, total_its, err_u, err_p, err_c, err_mu, dt_new))
            log_csv.flush()

            if accepted:
                t    += dt
                step += 1
                dt    = dt_new
                ngs.Redraw(blocking=False)
                if step % params.save_every == 0:
                    chns.s.Save(_sol_filename(t))
            else:
                if dt <= params.dt_min:
                    print("\ndt = {:.2e} already at dt_min = {:.2e} and rejected, stopping.".format(
                          dt, params.dt_min))
                    break
                dt = dt_new
    finally:
        log_txt.close()
        log_csv.close()

    chns.s.Save(_sol_filename(t))
    print("\nDone.  t = {:.4e}  total accepted steps = {:d}".format(t, step))


if __name__ == "__main__":
    main()
