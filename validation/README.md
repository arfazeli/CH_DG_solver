# Cahn–Hilliard validation

These are checks on the pure CH solver: `weakform.py` with the convection velocity set to zero, DG order 2, implicit Euler. There are two separate questions. First, does the DG code solve the CH equation correctly? Second, does the CH model itself describe a real alloy? The first one has a clear answer: yes. The second one is still open.

| What | Compared with | Outcome |
|---|---|---|
| Early-stage growth rates | Cahn's linear theory (confirmed for Al–22Zn by Rundman & Hilliard, 1967) | matches to 0.8 % of the peak rate |
| Coarsening, DG vs spectral | an independent Fourier-spectral CH solver | agrees within 2–3 %, which is the spectral solver's own scatter |
| Coarsening vs experiment | SANS wavelengths, Fe–35Cr at 773 K (Xu et al., 2017) | model comparison, see below |

## Running

```bash
.venv/bin/python validation/linear_growth.py                     # case 1, about 9 min
.venv/bin/python validation/fecr_coarsening.py spectral          # spectral reference, about 15 min
.venv/bin/python validation/fecr_coarsening.py dg c0=0.5         # about 75 min each
.venv/bin/python validation/fecr_coarsening.py dg c0=0.35
.venv/bin/python validation/fecr_coarsening.py dg c0=0.5 legacy  # with ch.py's Newton stop rule
.venv/bin/python validation/fecr_coarsening.py sensitivity       # spread from noise and box size, about 20 min
.venv/bin/python validation/fecr_coarsening.py report
```

Results go to `validation/out/`, which git ignores. That folder holds npz histories and frames, VTK series (`vtk_*/c.pvd`) and the plots. The 3D runs are too big for a laptop, so `cluster/ch3d.sbatch` runs them on a SLURM cluster; its header has the submit commands.

## Case 1: growth rates

Around c = ½ the solver's equation linearises to R(k) = M k² (100 − λk²). We seed a single cosine mode with amplitude 1e-4, take a few time steps and project the solution back onto the mode. Inverting the implicit-Euler growth factor gives the rate with no time-stepping error, so whatever error remains is spatial. We use λ = 0.1 and maxh = 0.03.

The test covers 16 modes, growing and decaying, including diagonal ones on the unstructured mesh. The worst error is 0.8 % of the peak rate, at the highest decaying mode; near the fastest-growing mode it is 5e-6. At p = 2 the error falls from 3.8e-3 to 2.5e-6 as maxh goes from 0.1 to 0.025, and at p = 3 it reaches 5.6e-8. At p = 1 it stalls around 6e-4. We haven't looked into why, since the code runs at p = 2.

We couldn't get the actual Al–Zn data points (the paper is paywalled), so the plot shows the theory that the experiment confirmed and not the measurements themselves.

![linear growth](figures/linear_growth.png)

## Case 2: coarsening in Fe–35Cr

Xu et al. measured spinodal wavelengths of 3.0 nm after 1 h, 3.6 nm after 10 h and 5.6 nm after 100 h at 773 K (Table 2, d = 2π/Q_m). We start from c₀ plus a smooth random field on the unit square (maxh 0.02, λ = 1e-2). The length scale is ℓ = 2π/k₁, with k₁ the mean wavenumber of the structure factor. We don't know exactly where Fe–35Cr sits in the miscibility gap, so we ran c₀ = 0.5 and c₀ = 0.35.

**Solver check.** The DG and spectral solvers start from the same field. DG agrees with spectral to 2.2 % at c₀ = 0.5 and 3.0 % at c₀ = 0.35 up to t = 3e-4. The spectral solver itself moves by 3–4 % when we change its time step, because by late times only a handful of domains are left in the box. So DG sits inside the reference's own uncertainty. Switching to `ch.py`'s loose Newton stop (|w| ≤ 20) changes ℓ by less than 0.1 %.

**Model check.** The simulation has no physical units, so we fit one length scale and one time scale to the 1 h and 10 h points and then predict 100 h. The answer depends on the random starting field. Over 11 runs per composition (noise amplitude 0.005 to 0.05, three seeds, and a box with 4× the area) we get:

| c₀ | predicted at 100 h | measured |
|---|---|---|
| 0.5 | 6.4 ± 0.2 nm (6.1–6.7) | 5.6 nm |
| 0.35 | 5.9 ± 0.3 nm (5.3–6.6) | 5.6 nm |

At c₀ = 0.5 the model overshoots in every run. At c₀ = 0.35 the measurement falls inside the spread. DG and spectral give the same predictions, so this tells us about the CH model and not about the discretisation. Larger starting noise gives smaller predictions, and doubling the box changes nothing beyond the seed-to-seed scatter.

![coarsening](figures/fecr_coarsening.png)

This doesn't settle whether the model is right. We fit two scales to three points, the 1 h point falls right at the start of the run, and the model is a 2D polynomial double well with constant mobility, not Fe–Cr thermodynamics. In 2D, c₀ = 0.35 also forms droplets, whereas the real alloy is interconnected. The 3D runs on the cluster deal with the dimension issue. Getting rid of the fitted scales would take a CALPHAD free energy, a gradient coefficient and a mobility as inputs.

## Sources

- K. B. Rundman, J. E. Hilliard, *Acta Metall.* 15 (1967) 1025, doi:10.1016/0001-6160(67)90266-0
- X. Xu et al., "Structural characterization of phase separation in Fe-Cr: a current comparison of experimental methods", *Metall. Mater. Trans. A* (2017), doi:10.1007/s11661-016-3800-4
