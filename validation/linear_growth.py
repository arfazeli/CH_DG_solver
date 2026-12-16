"""Case 1: early-stage spinodal decomposition, Cahn linear theory.

Rundman & Hilliard (Acta Metall. 15, 1967, 1025) showed by SAXS on Al-22at.%Zn at 65 C
that early-stage growth follows Cahn's linear theory: each Fourier mode grows as exp(R(k) t)
with R(k)/k^2 linear in k^2. For the solver's equation

    c_t = M lap( f'(c) - lam lap c ),   f = 100 c^2 (1-c)^2,   f''(1/2) = -100,

the linearised rate about c0 = 1/2 is R(k) = M k^2 (100 - lam k^2).

Test: seed a single Neumann eigenmode cos(m pi x) cos(n pi y) of amplitude 1e-4, step,
project c onto the mode. Implicit Euler gives A_{j+1} = A_j / (1 - tau R_h), so
R_h = (1 - A_j/A_{j+1}) / tau is the semi-discrete (spatial-only) rate: no time error.

    .venv/bin/python validation/linear_growth.py          # 2D, ~9 min
    .venv/bin/python validation/linear_growth.py dim=3    # 3D on the unit cube, lam = 1
"""
import math
import sys

import numpy as np
from common import DG, OUT, Integrate, Mesh, TaskManager, cos, pi, x, y, z
from netgen.csg import unit_cube
from netgen.geom2d import unit_square

M, DELTA, ORDER = 1.0, 1e-4, 2
A_WELL = 100.0                                        # -f''(1/2)
DIM = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("dim=")), 2))
# 3D uses a larger lam so a coarse tet mesh resolves the unstable band (k_c = 10, k_m = 7.07)
LAM, TAU = (0.1, 5e-7) if DIM == 2 else (1.0, 1e-5)
GEO = unit_square if DIM == 2 else unit_cube
TAG = "" if DIM == 2 else "_3d"


def R_exact(k):
    return M * k**2 * (A_WELL - LAM * k**2)


def measure(mesh, mode, order=ORDER, steps=6):
    phi = 1
    for m, xi in zip(mode, (x, y, z)):
        phi = phi * cos(m * pi * xi)
    dg = DG(mesh, order=order, tau=TAU, lam=LAM, M=M)
    dg.set_c(0.5 + DELTA * phi)
    norm = Integrate(phi * phi, mesh, order=2 * order + 6)
    amp = lambda: Integrate((dg.c - 0.5) * phi, mesh, order=2 * order + 6) / norm
    A = [amp()]
    for _ in range(steps):
        dg.step()
        A.append(amp())
    A = np.array(A)
    Rh = (1 - A[:-1] / A[1:]) / TAU
    return Rh[-1], np.ptp(Rh) / max(abs(Rh[-1]), 1.0)  # rate, its drift over steps (nonlinearity)


def main():
    kc, km = math.sqrt(A_WELL / LAM), math.sqrt(A_WELL / (2 * LAM))
    print(f"dim = {DIM}   k_c = {kc:.3f}   k_m = {km:.3f}   R_max = {R_exact(km):.4e}")
    if DIM == 2:
        maxh = 0.03
        modes = [(m, 0) for m in range(1, 13)] + [(3, 4), (4, 3), (6, 8), (5, 5)]
        conv_mode, conv_h, conv_p = (7, 0), (0.1, 0.05, 0.025), (1, 2, 3)
    else:
        maxh = 0.1
        modes = [(1, 0, 0), (2, 0, 0), (1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (3, 0, 0),
                 (2, 2, 1), (3, 1, 1), (4, 0, 0)]
        conv_mode, conv_h, conv_p = (2, 1, 1), (0.25, 0.15, 0.1), (2,)
    rows = []
    with TaskManager():
        mesh = Mesh(GEO.GenerateMesh(maxh=maxh))
        print(f"mesh: {mesh.ne} elements, maxh {maxh}")
        print(f"\n{'mode':>10} {'k':>8} {'R_exact':>12} {'R_DG':>12} {'rel.err':>9} {'drift':>8}")
        for mode in modes:
            k = pi * math.hypot(*mode)
            Rh, drift = measure(mesh, mode)
            Re = R_exact(k)
            err = abs(Rh - Re) / R_exact(km)                # relative to R_max (R crosses 0 at k_c)
            rows.append((k, Re, Rh, err))
            print(f"{str(mode):>10} {k:8.3f} {Re:12.4e} {Rh:12.4e} {err:9.2e} {drift:8.1e}")

        # h-convergence near the fastest-growing mode
        kconv = pi * math.hypot(*conv_mode)
        print(f"\nh-convergence, mode {conv_mode} (k = {kconv:.2f} ~ k_m):")
        conv = []
        for order in conv_p:
            for h in conv_h:
                Rh, _ = measure(Mesh(GEO.GenerateMesh(maxh=h)), conv_mode, order=order, steps=2)
                e = abs(Rh - R_exact(kconv)) / R_exact(km)
                conv.append((order, h, e))
                print(f"  p={order} h={h:<6} rel.err={e:.3e}")

    np.savez(OUT / f"linear_growth{TAG}.npz", rows=np.array(rows), conv=np.array(conv))
    plot(rows, conv, km)

    worst = max(r[3] for r in rows)
    print(f"\nmax |R_DG - R_exact| / R_max = {worst:.2e}  ->  {'PASS' if worst < 1e-2 else 'FAIL'} (tol 1e-2)")
    return worst


def plot(rows, conv, km):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib not installed: skipping the plot (data is in the npz)")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = np.array(rows)
    kk = np.linspace(0.5, r[:, 0].max() * 1.05, 300)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].plot(kk, R_exact(kk), "k-", label="Cahn linear theory")
    ax[0].plot(r[:, 0], r[:, 2], "o", mfc="none", label="DG solver")
    ax[0].axhline(0, color="0.7", lw=0.8)
    ax[0].set(xlabel="k", ylabel="R(k)", title="Amplification factor")
    ax[0].legend()
    ax[1].plot(kk**2, R_exact(kk) / np.maximum(kk, 1e-9)**2, "k-", label="theory")
    ax[1].plot(r[:, 0]**2, r[:, 2] / r[:, 0]**2, "o", mfc="none", label="DG")
    ax[1].set(xlabel="k$^2$", ylabel="R/k$^2$", title="Cahn plot (Rundman & Hilliard form)")
    ax[1].legend()
    c = np.array(conv)
    for p in sorted(set(c[:, 0].astype(int))):
        s = c[c[:, 0] == p]
        ax[2].loglog(s[:, 1], s[:, 2], "o-", label=f"p={p}")
    ax[2].set(xlabel="maxh", ylabel="|R_DG - R| / R_max", title="h-convergence, k ~ k_m")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / f"linear_growth{TAG}.png", dpi=130)
    print(f"plot -> {OUT / f'linear_growth{TAG}.png'}")


if __name__ == "__main__":
    main()
