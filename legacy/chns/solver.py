from math import sqrt as msqrt

import ngsolve as ngs

import user_settings as params
from Limiter import Limiter


class Solver:
    """Newton solver with three-step adaptive time-stepping for CHNS.

    Attributes
    ----------
    fes            : ProductFESpace
    a              : BilinearForm   nonlinear spatial form
    b              : BilinearForm   mass matrix
    mesh           : ngsolve.Mesh
    dt             : ngsolve.Parameter  shared with the weak form
    s              : GridFunction   current solution
    sold           : GridFunction   previous time-step solution
    reassemble_b   : bool           set True for AGG (variable density mass matrix)
    """

    def __init__(self, fes : ngs.comp.FESpace, a : ngs.comp.BilinearForm,
                 b : ngs.comp.BilinearForm, mesh : ngs.comp.Mesh,
                 dt : ngs.fem.Parameter, gf_sold : ngs.comp.GridFunction = None):
        """
        Parameters
        ----------
        gf_sold : GridFunction, optional
            Pre-allocated sold GridFunction.  Pass the same object that was given
            to ModelAGG so that b's variable-density coefficient stays in sync.
            If None, a fresh GridFunction is created internally.
        """
        self.fes  = fes
        self.a    = a
        self.b    = b
        self.mesh = mesh
        self.dt   = dt

        self.s    = ngs.GridFunction(fes)
        self.sold = gf_sold if gf_sold is not None else ngs.GridFunction(fes)

        self.mstar = self.b.mat.CreateMatrix()
        self.rhs   = self.s.vec.CreateVector()
        self.As    = self.s.vec.CreateVector()
        self.w     = self.s.vec.CreateVector()

        self._s_save  = self.s.vec.CreateVector()
        self._s_mid   = self.s.vec.CreateVector()
        self._s_full  = self.s.vec.CreateVector()
        self._gf_full = ngs.GridFunction(fes)
        self._gf_w    = ngs.GridFunction(fes)   # reused to extract per-component Newton norms

        # Set True for AGG model — b depends on c_old and must be reassembled
        # at the start of each sub-step after sold is updated.
        self.reassemble_b = False
        self.log_file     = None   # set to an open file handle to enable Newton logging

        #self._limiter = Limiter(mesh, bounds=(-1, 1))

    # ------------------------------------------------------------------
    #  Low-level helpers
    # ------------------------------------------------------------------

    def _build_invmat(self) -> object:
        self.a.AssembleLinearization(self.s.vec)
        self.mstar.AsVector().data = (self.b.mat.AsVector()
                                      + self.a.mat.AsVector())
        return self.mstar.Inverse(freedofs=self.fes.FreeDofs())

    def _newton_step(self, invmat : object) -> tuple:
        self.rhs.data  = self.b.mat * self.sold.vec
        self.rhs.data -= self.b.mat * self.s.vec
        self.a.Apply(self.s.vec, self.As)
        self.rhs.data -= self.As
        self.w.data    = invmat * self.rhs
        self.s.vec.data += self.w
        wnorm = self.w.Norm()
        self._gf_w.vec.data = self.w
        comp_norms = [c.vec.Norm() for c in self._gf_w.components]
        return wnorm, comp_norms

    # ------------------------------------------------------------------
    #  One Newton solve from a given old-state vector
    # ------------------------------------------------------------------

    def _do_step(self, s_old_vec : object, dt_val : float, label : str = "") -> tuple:
        self.dt.Set(dt_val)
        self.sold.vec.data = s_old_vec
        self.s.vec.data    = s_old_vec

        # Reassemble b when the mass matrix depends on the solution (AGG model).
        # sold has just been set to c_old, so b.Assemble() picks up the correct
        # lagged density rho(c_old) via the GridFunction coefficient in b.
        with ngs.TaskManager():
            if self.reassemble_b:
                self.b.Assemble()
            invmat = self._build_invmat()

        w_u     = float('inf')
        w_c     = float('inf')
        its     = 0
        history = []   # list of (wnorm, [u_norm, p_norm, c_norm, mu_norm])
        while (w_u > params.newton_tol or w_c > params.newton_tol) and its < params.newton_maxits:
            with ngs.TaskManager():
                wnorm, comp_norms = self._newton_step(invmat)
            w_u = comp_norms[0]
            w_c = comp_norms[2]
            history.append((wnorm, comp_norms))
            its += 1

        converged = w_u <= params.newton_tol and w_c <= params.newton_tol
        status    = "OK" if converged else "FAIL"

        if self.log_file is not None:
            _VAR_NAMES = ["u", "p", "c", "mu"]
            tag = "[{:s}]".format(label.strip()) if label else "[]"
            for i, (w, cnorms) in enumerate(history):
                parts = "  ".join("{:s}={:.6e}".format(n, v)
                                  for n, v in zip(_VAR_NAMES, cnorms))
                self.log_file.write("  {:s} it {:2d}  |w|={:.6e}  {:s}\n".format(
                    tag, i + 1, w, parts))
            self.log_file.write("  {:s} Newton {:2d} its  w_u={:.2e}  w_c={:.2e}  {:s}\n\n".format(
                tag, its, w_u, w_c, status))

        return wnorm, its, converged

    # ------------------------------------------------------------------
    #  Three-step adaptive implicit-Euler step
    # ------------------------------------------------------------------

    def adaptive_step(self, dt : float, t : float = None) -> tuple:
        """One adaptive time step using the three-step error estimator.

        Returns
        -------
        accepted : bool
        dt_new   : float
        err_u    : float   L2 norm of (u_full  - u_two_halves);  inf on Newton failure
        err_p    : float   L2 norm of (p_full  - p_two_halves);  inf on Newton failure
        err_c    : float   L2 norm of (c_full  - c_two_halves);  inf on Newton failure
        err_mu   : float   L2 norm of (mu_full - mu_two_halves); inf on Newton failure
        total_its: int
        """
        if self.log_file is not None:
            self.log_file.write("=" * 60 + "\n")
            if t is not None:
                self.log_file.write("t = {:.6e}  dt = {:.4e}\n".format(t, dt))
            else:
                self.log_file.write("dt = {:.4e}\n".format(dt))
            self.log_file.write("=" * 60 + "\n")

        self._s_save.data = self.s.vec

        _nan4 = (float('nan'),) * 4

        _, its, conv = self._do_step(self._s_save, dt, label="full")
        total_its = its
        if not conv:
            self.s.vec.data = self._s_save
            dt_new = max(dt * 0.5, params.dt_min)
            msg = "REJECTED (Newton fail, full step)  dt_new={:.2e}".format(dt_new)
            print(msg)
            if self.log_file is not None:
                self.log_file.write(msg + "\n\n")
                self.log_file.flush()
            return False, dt_new, *_nan4, total_its

        self._s_full.data      = self.s.vec
        self._gf_full.vec.data = self.s.vec

        dt_half = dt * 0.5
        _, its, conv = self._do_step(self._s_save, dt_half, label="half-1")
        total_its += its
        if not conv:
            self.s.vec.data = self._s_save
            dt_new = max(dt * 0.5, params.dt_min)
            msg = "REJECTED (Newton fail, half-step 1)  dt_new={:.2e}".format(dt_new)
            print(msg)
            if self.log_file is not None:
                self.log_file.write(msg + "\n\n")
                self.log_file.flush()
            return False, dt_new, *_nan4, total_its

        self._s_mid.data = self.s.vec

        _, its, conv = self._do_step(self._s_mid, dt_half, label="half-2")
        total_its += its
        if not conv:
            self.s.vec.data = self._s_save
            dt_new = max(dt * 0.5, params.dt_min)
            msg = "REJECTED (Newton fail, half-step 2)  dt_new={:.2e}".format(dt_new)
            print(msg)
            if self.log_file is not None:
                self.log_file.write(msg + "\n\n")
                self.log_file.flush()
            return False, dt_new, *_nan4, total_its

        diff_u  = self._gf_full.components[0] - self.s.components[0]
        err_u   = msqrt(ngs.Integrate(ngs.InnerProduct(diff_u, diff_u), self.mesh))

        diff_p  = self._gf_full.components[1] - self.s.components[1]
        err_p   = msqrt(ngs.Integrate(diff_p ** 2, self.mesh))

        diff_c  = self._gf_full.components[2] - self.s.components[2]
        err_c   = msqrt(ngs.Integrate(diff_c ** 2, self.mesh))

        diff_mu = self._gf_full.components[3] - self.s.components[3]
        err_mu  = msqrt(ngs.Integrate(diff_mu ** 2, self.mesh))

        local_error = max(
            err_u  / params.local_tol_u,
            err_c  / params.local_tol
        )

        scale  = (1.0 / (2.0 * local_error + 1e-30)) ** 0.5
        scale  = min(max(scale, 0.3), 2.0)
        dt_new = 0.9 * dt * scale
        dt_new = min(max(dt_new, params.dt_min), params.dt_max)

        errs_msg = "err_u={:.2e}  err_p={:.2e}  err_c={:.2e}  err_mu={:.2e}".format(
                   err_u, err_p, err_c, err_mu)

        if local_error > 1.0:
            self.s.vec.data = self._s_save
            msg = "REJECTED  {:s}  dt_new={:.2e}".format(errs_msg, dt_new)
            print(msg)
            if self.log_file is not None:
                self.log_file.write(msg + "\n\n")
                self.log_file.flush()
            return False, dt_new, err_u, err_p, err_c, err_mu, total_its
        else:
            msg = "ACCEPTED  {:s}  dt_new={:.2e}".format(errs_msg, dt_new)
            print(msg)
            if self.log_file is not None:
                self.log_file.write(msg + "\n\n")
                self.log_file.flush()
            return True, dt_new, err_u, err_p, err_c, err_mu, total_its
