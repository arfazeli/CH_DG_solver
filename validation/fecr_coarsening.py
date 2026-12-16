"""Case 2: coarsening after spinodal decomposition, Fe-35Cr aged at 773 K.

Experiment (Xu et al., Metall. Mater. Trans. A 48 (2017), doi 10.1007/s11661-016-3800-4,
Table 2, SANS, d = 2 pi / Q_m): wavelength 3.0 +- 0.05 nm (1 h), 3.6 +- 0.03 nm (10 h),
5.6 +- 0.02 nm (100 h); fitted power law d ~ t^0.16.

The solver is non-dimensional (fixed double well, constant M), so a run gives l(t~). Map it with
one length scale L* and one time scale T*:  d(t) = L* l(t / T*).
  - verification: DG vs an independent Fourier-spectral CH solver, same initial field
  - validation:   fit L*, T* on the 1 h and 10 h points, predict 100 h; also a 3-point fit

    .venv/bin/python validation/fecr_coarsening.py spectral        # reference runs (minutes)
    .venv/bin/python validation/fecr_coarsening.py dg c0=0.5       # DG run (long)
    .venv/bin/python validation/fecr_coarsening.py dg c0=0.5 legacy  # ch.py's Newton stop rule
    .venv/bin/python validation/fecr_coarsening.py report
    .venv/bin/python validation/fecr_coarsening.py sensitivity     # noise / box-size spread (~15 min)

spectral, dg and report also take dim=2|3 and box=<side length>.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # common.py chdirs to repo root

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

LAM, M, W = 1e-2, 1.0, 100.0            # lam, mobility, f = W c^2 (1-c)^2 (as in weakform.py)
N = 256                                 # sampling / spectral grid per unit length
T_END = 2e-3
T_OUT = np.geomspace(1e-5, T_END, 40)   # output times
EXP_T = np.array([1.0, 10.0, 100.0])    # h
EXP_D = np.array([3.0, 3.6, 5.6])       # nm
EXP_ERR = np.array([0.05, 0.03, 0.02])


try:                                   # threaded FFT if scipy is installed; numpy otherwise
    import scipy.fft as _fft
    fftn, ifftn = (lambda a: _fft.fftn(a, workers=-1)), (lambda a: _fft.ifftn(a, workers=-1))
except ImportError:
    fftn, ifftn = np.fft.fftn, np.fft.ifftn


def wavenumbers(n, dim):
    """|k|^2 on an n^dim grid with spacing 1/N."""
    k = 2 * np.pi * np.fft.fftfreq(n, d=1.0 / N)
    return sum(a**2 for a in np.meshgrid(*[k] * dim, indexing="ij", sparse=True))


def initial_field(c0, seed=1, amp=0.02, box=1, dim=2):
    """Smooth random field on a cell-centre grid of [0, box]^dim (N per unit), modes k < 60 only."""
    n = round(N * box)
    g = np.random.default_rng(seed).standard_normal((n,) * dim)
    g = ifftn(fftn(g) * (wavenumbers(n, dim) < 60**2)).real
    if g.std() < 1e-8:
        raise ValueError(f"box={box} is too small: no noise mode with 0 < k < 60 fits in it")
    return c0 + amp * g / g.std()


def mirror(f):
    """Even extension in every direction: periodic field with Neumann symmetry on the box."""
    for ax in range(f.ndim):
        f = np.concatenate([f, np.flip(f, ax)], axis=ax)
    return f


def length_scale(c):
    """l = 2 pi / k1, k1 = first moment of the spherically averaged structure factor."""
    f = mirror(c - c.mean())
    S = np.abs(fftn(f)) ** 2
    kk = np.sqrt(wavenumbers(f.shape[0], f.ndim))
    mask = kk > 0
    return 2 * np.pi * S[mask].sum() / (kk[mask] * S[mask]).sum()


def plane(c):
    """2D frame for pictures: the field itself in 2D, the mid-plane z = box/2 in 3D."""
    return (c if c.ndim == 2 else c[:, :, c.shape[2] // 2]).astype(np.float32)


def spectral_run(c0, dt_max, tag, seed=1, amp=0.02, box=1, dim=2):
    """Linearly stabilised semi-implicit Fourier-spectral CH on the mirrored domain."""
    n = round(N * box)
    inner = (slice(0, n),) * dim
    c = mirror(initial_field(c0, seed, amp, box, dim))
    k2 = wavenumbers(2 * n, dim)
    S = 2 * W                                         # >= max f''/2 for c in [0,1]
    t, dt, out, frames, wall = 0.0, 1e-8, [], [], time.time()
    for t_out in T_OUT:
        while t < t_out - 1e-15:
            h = min(dt, t_out - t)
            fp = 2 * W * (c - 3 * c**2 + 2 * c**3)
            ch = (fftn(c) * (1 + h * M * S * k2) - h * M * k2 * fftn(fp)) \
                / (1 + h * M * S * k2 + h * M * LAM * k2**2)
            c = ifftn(ch).real
            t += h
            dt = min(dt * 1.02, dt_max)
        ci = c[inner]
        out.append((t, length_scale(ci), ci.min(), ci.max()))
        if tag:
            frames.append(plane(ci))
            if dim == 3:
                print(f"  t={t:.3e} l={out[-1][1]:.4f} wall={time.time() - wall:.0f}s", flush=True)
    if tag:
        np.savez(OUT / f"spectral_{tag}.npz", hist=np.array(out), frames=np.array(frames))
    return np.array(out)


def box_mesh(box, dim, maxh):
    from common import Mesh
    if dim == 2:
        from netgen.geom2d import SplineGeometry, unit_square
        if box == 1:
            return Mesh(unit_square.GenerateMesh(maxh=maxh))      # same mesh as the 2D runs
        geo = SplineGeometry()
        geo.AddRectangle((0, 0), (box, box))
        return Mesh(geo.GenerateMesh(maxh=maxh))
    from netgen.csg import CSGeometry, OrthoBrick, Pnt
    geo = CSGeometry()
    geo.Add(OrthoBrick(Pnt(0, 0, 0), Pnt(box, box, box)))
    return Mesh(geo.GenerateMesh(maxh=maxh))


def dg_run(c0, tag, legacy=False, maxh=0.02, dt_max=1e-6, box=1, dim=2):
    from common import DG, TaskManager, VoxelCoefficient, VTKOutput

    mesh = box_mesh(box, dim, maxh)
    dg = DG(mesh, order=2, tau=1e-8, lam=LAM, M=M)
    # VoxelCoefficient indexes data[iz, iy, ix]; cell-centre grid
    n = round(N * box)
    ic = initial_field(c0, box=box, dim=dim)
    dg.set_c(VoxelCoefficient((0,) * dim, (box,) * dim, np.ascontiguousarray(ic.T), linear=True))
    print(f"DG {tag}: dim={dim} box={box} maxh={maxh} ne={mesh.ne} ndof={dg.fes.ndof} legacy={legacy}",
          flush=True)

    xs = (np.arange(n) + 0.5) / N
    pts = mesh(*[a.ravel() for a in np.meshgrid(*[xs] * dim, indexing="ij")])

    def sample():
        return dg.c(pts).reshape((n,) * dim)

    from config import params
    vtk_dir = OUT / f"vtk_{tag}"; vtk_dir.mkdir(exist_ok=True)
    # ponytail: 3D VTK at subdivision 1 and every 4th output, else it runs to many GB
    vtk = VTKOutput(mesh, coefs=[dg.c], names=["c"], filename=str(vtk_dir / "c"),
                    subdivision=2 if dim == 2 else 1)
    t, dt, out, frames, wall = 0.0, 1e-8, [], [], time.time()
    with TaskManager():
        for i, t_out in enumerate(T_OUT):
            while t < t_out - 1e-15:
                params.tau = min(dt, t_out - t)
                dg.a, dg.b = __import__("weakform").build_weakform(dg.fes)  # tau is baked into a
                dg.mstar = dg.b.mat.CreateMatrix()
                save = dg.s.vec.CreateVector(); save.data = dg.s.vec
                try:
                    its = dg.step(legacy=legacy, rtol=1e-9)
                except (RuntimeError, FloatingPointError):
                    dg.s.vec.data = save
                    dt /= 2
                    print(f"  Newton failed, dt -> {dt:.2e}", flush=True)
                    continue
                t += params.tau
                dt = min(dt * (1.15 if its <= 4 else 1.0), max(dt_max, 0.01 * t))  # ponytail: dt ~ t once coarsening
            cs = sample()
            out.append((t, length_scale(cs), cs.min(), cs.max()))
            frames.append(plane(cs))
            if dim == 2 or i % 4 == 3 or i == len(T_OUT) - 1:
                vtk.Do(time=t)
            print(f"  t={t:.3e} dt={dt:.2e} l={out[-1][1]:.4f} c=[{cs.min():.3f},{cs.max():.3f}]"
                  f" wall={time.time() - wall:.0f}s", flush=True)
            np.savez(OUT / f"dg_{tag}.npz", hist=np.array(out), frames=np.array(frames))
    return np.array(out)


def fit(hist, use):
    """Fit d = L* l(t/T*) in log space, or return None if the history is too short."""
    span = EXP_T[-1] / EXP_T[0]
    if len(hist) < 2 or not 0 < hist[0, 0] * span <= hist[-1, 0]:
        return None
    lt, ll = np.log(hist[:, 0]), np.log(hist[:, 1])
    best = None
    for lT in np.linspace(lt[0] - np.log(EXP_T[0]), lt[-1] - np.log(EXP_T[-1]), 4000):
        lsim = np.interp(np.log(EXP_T) + lT, lt, ll)        # log l at mapped times
        lL = np.mean(np.log(EXP_D[use]) - lsim[use])
        r = np.sum((np.log(EXP_D[use]) - lL - lsim[use]) ** 2)
        if best is None or r < best[0]:
            best = (r, lL, lT, np.exp(lL + lsim))
    return best


def report(suffix=""):
    """suffix '' -> the 2D runs; e.g. '_3d_b0.5' -> the 3D runs with that box."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def mine(stem):
        rest = stem.split("_c0", 1)[1]
        return suffix in rest if suffix else not ("d_b" in rest)
    runs = {p.stem: np.load(p)["hist"] for p in sorted(OUT.glob("*_c0*.npz")) if mine(p.stem)
            and ("_dt" not in p.stem or p.stem.endswith(("dt1e-06", "dt6.25e-08")))}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, h in runs.items():
        ax[0].loglog(h[:, 0], h[:, 1], "-" if name.startswith("spectral") else "o", mfc="none",
                     ms=4, label=name)
    ax[0].set(xlabel="t (non-dim)", ylabel="l = 2pi/k1", title="Verification: DG vs spectral")
    ax[0].legend(fontsize=8)

    print(f"{'run':<28} {'pred 100h (nm)':>15} {'meas':>6} {'err %':>7} {'3pt rms log':>12} {'a_sim(1-100h)':>14}")
    for name, h in runs.items():
        r2 = fit(h, [0, 1])
        if r2 is None:
            print(f"{name}: skipped prediction (history must span at least a factor of 100 in time)")
            continue
        r3 = fit(h, [0, 1, 2])
        a_sim = np.log(r3[3][2] / r3[3][0]) / np.log(100)
        print(f"{name:<28} {r2[3][2]:15.2f} {EXP_D[2]:6.1f} {100 * (r2[3][2] / EXP_D[2] - 1):7.1f}"
              f" {np.sqrt(r3[0] / 3):12.3f} {a_sim:14.3f}")
        tt = h[:, 0] / np.exp(r3[2])
        ax[1].loglog(tt, np.exp(r3[1]) * h[:, 1], "-", label=f"{name} (3-pt fit)")
    ax[1].errorbar(EXP_T, EXP_D, EXP_ERR, fmt="ks", label="SANS, Fe-35Cr, 773 K")
    ax[1].set(xlim=(0.1, 1000), ylim=(1, 12), xlabel="aging time (h)", ylabel="wavelength (nm)",
              title="Validation vs Xu et al. (SANS)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"fecr_coarsening{suffix}.png", dpi=130)
    print(f"exp. exponent a' = {np.polyfit(np.log(EXP_T), np.log(EXP_D), 1)[0]:.3f} (paper: 0.16)")
    print(f"plot -> {OUT / f'fecr_coarsening{suffix}.png'}")

    # snapshot montage: each run's frames at 4 output times
    names = list(runs)
    idx = [8, 20, 30, len(T_OUT) - 1]
    fig, ax = plt.subplots(len(names), len(idx), figsize=(3 * len(idx), 3 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        d = np.load(OUT / f"{n}.npz")
        if "frames" not in d:
            continue
        for j, k in enumerate(idx):
            if k < len(d["frames"]):
                ax[i, j].imshow(d["frames"][k].T, origin="lower", cmap="RdBu_r", vmin=0, vmax=1)
                ax[i, j].set_title(f"{n}\nt={d['hist'][k, 0]:.1e}", fontsize=7)
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"fecr_snapshots{suffix}.png", dpi=110)
    print(f"snapshots -> {OUT / f'fecr_snapshots{suffix}.png'}")


def _sens_case(case):
    c0, amp, seed, box = case
    return case, spectral_run(c0, 1e-6, None, seed=seed, amp=amp, box=box)


def sensitivity():
    """Spread of the 100 h prediction over initial noise (amplitude, seed) and box size."""
    from multiprocessing import Pool
    cases = [(c0, a, s, 1) for c0 in (0.5, 0.35) for a in (0.005, 0.02, 0.05) for s in (1, 2, 3)]
    cases += [(c0, 0.02, s, 2) for c0 in (0.5, 0.35) for s in (1, 2)]
    with Pool(6) as pool:
        res = pool.map(_sens_case, cases)
    rows, hists = [], []
    for case, h in res:
        result = fit(h, [0, 1])
        if result is None:
            print(f"{case}: skipped prediction (history must span at least a factor of 100 in time)")
            continue
        rows.append((*case, result[3][2]))
        hists.append(h)
    np.savez(OUT / "sensitivity.npz", rows=np.array(rows).reshape(-1, 5), hists=np.array(hists, dtype=object))
    print(f"{'c0':>5} {'amp':>6} {'seed':>4} {'box':>3} {'pred 100h (nm)':>15}")
    for r in rows:
        print(f"{r[0]:5.2f} {r[1]:6.3f} {r[2]:4d} {r[3]:3d} {r[4]:15.2f}")
    for c0 in (0.5, 0.35):
        p = np.array([r[4] for r in rows if r[0] == c0])
        if not p.size:
            continue
        print(f"c0={c0}: 100 h = {p.mean():.2f} +- {p.std():.2f} nm (range {p.min():.2f}-{p.max():.2f}),"
              f" measured {EXP_D[2]}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    opt = dict(a.split("=") for a in args if "=" in a)
    dim, box = int(opt.get("dim", 2)), float(opt.get("box", 1))
    box = int(box) if box == int(box) else box
    sfx = "" if dim == 2 and box == 1 else f"_{dim}d_b{box}"
    if cmd == "spectral":
        c0s = [float(opt["c0"])] if "c0" in opt else [0.5, 0.35]
        dts = [float(opt["dt"])] if "dt" in opt else [1e-6, 2.5e-7, 6.25e-8]  # dt convergence
        for c0 in c0s:
            for dtm in dts:
                h = spectral_run(c0, dtm, f"c0{c0}{sfx}_dt{dtm:g}", box=box, dim=dim)
                print(f"spectral c0={c0} dtmax={dtm:g}: l(t_end)={h[-1, 1]:.4f} "
                      f"c=[{h[-1, 2]:.3f},{h[-1, 3]:.3f}]", flush=True)
    elif cmd == "dg":
        legacy = "legacy" in args
        c0 = float(opt.get("c0", 0.5))
        dg_run(c0, f"c0{c0}{sfx}" + ("_legacy" if legacy else ""), legacy=legacy,
               maxh=float(opt.get("maxh", 0.02)), box=box, dim=dim)
    elif cmd == "report":
        report(sfx)
    elif cmd == "sensitivity":
        sensitivity()
