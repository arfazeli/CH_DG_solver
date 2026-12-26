import csv

import ngsolve as ngs
import numpy as np
import pytest

from phasefield_dg import amr, io
from phasefield_dg.config import load_yaml
from phasefield_dg.models import get_model
from phasefield_dg.runner import run

from conftest import square_mesh

OPTIONS = dict(maxh=0.2, levels=2, theta=0.5, buffer=0.0)
BUBBLE = """
type: bubble
bubble_x: 0.5
bubble_y: 0.5
bubble_r: 0.25
eps_ch: 0.04
domain_width: 1
domain_height: 1
maxh: 0.2
amr: true
amr_every: 2
amr_theta: 0.5
"""
MODELS = {
    "CH": "model: CH\nvelocity: [200, 0]\ntau: 1e-4\npenalty_param: 4\n",
    "H": "model: H\nrho2: 1\neta2: 1e-5\ndt_init: 1e-3\nlimiter: true\n",
    "AGG": "model: AGG\nrho2: 10\ndt_init: 1e-3\n",
}


def _front(mesh, x0):
    c = ngs.GridFunction(ngs.L2(mesh, order=2))
    c.Set(1 / (1 + ngs.exp((ngs.x - x0) / 0.02)))
    return c


def _sizes(mesh):
    points, cells = amr._triangles(mesh)
    p = points[cells]
    return p.mean(axis=1), np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2).max(axis=1)


def _cfg(tmp_path, name, *overrides):
    path = tmp_path / f"{name}.yaml"
    path.write_text(BUBBLE + MODELS[name])
    return load_yaml(path, overrides)


def _rows(out):
    with (out / "log.csv").open() as f:
        return list(csv.DictReader(f))


def _state(out):
    path, _ = io.find_last_state(out / "sol")
    mesh = ngs.Mesh(path[:-4] + ".vol")
    s = ngs.GridFunction(get_model(load_yaml(out / "config.yaml")).spaces(mesh))
    io.load_state(s, path)
    return s


def test_cells_follow_the_front():
    base = square_mesh(0.2)
    mesh = base
    for x0 in (0.25, 0.75):
        mesh = amr.adapted_mesh(base, _front(mesh, x0), (0, 1), **OPTIONS)
        centre, size = _sizes(mesh)
        near = np.abs(centre[:, 0] - x0) < 0.03
        far = np.abs(centre[:, 0] - x0) > 0.4
        assert size[near].max() <= 0.1 < 0.15 < np.median(size[far])
    assert base.ne == square_mesh(0.2).ne  # the base mesh itself is not touched
    assert mesh.GetBoundaries() == base.GetBoundaries()


def test_flat_field_returns_to_base_mesh():
    base = square_mesh(0.2)
    fine = amr.adapted_mesh(base, _front(base, 0.5), (0, 1), **OPTIONS)
    c = ngs.GridFunction(ngs.L2(fine, order=2))
    c.Set(0.3)
    assert fine.ne > base.ne
    assert amr.adapted_mesh(base, c, (0, 1), **OPTIONS).ne == base.ne


def test_unchanged_mesh_is_not_rebuilt():
    base = square_mesh(0.2)
    fine = amr.adapted_mesh(base, _front(base, 0.5), (0, 1), **OPTIONS)
    c = _front(fine, 0.5)
    again = amr.adapted_mesh(base, c, (0, 1), **OPTIONS)
    if again is not None:
        c = _front(again, 0.5)
    assert amr.adapted_mesh(base, c, (0, 1), **OPTIONS) is None


def test_velocity_survives_saving_the_mesh(tmp_path):
    base = square_mesh(0.2)
    mesh = amr.adapted_mesh(base, _front(base, 0.5), (0, 1), **OPTIONS)
    mesh.ngmesh.Save(str(tmp_path / "mesh.vol"))
    u, v = (ngs.GridFunction(ngs.HDiv(m, order=2))
            for m in (mesh, ngs.Mesh(str(tmp_path / "mesh.vol"))))
    flow = ngs.CF((ngs.y**2, ngs.x * ngs.y))
    u.Set(flow)
    io.save_state(u, tmp_path, 0.0)
    io.load_state(v, io.state_path(tmp_path, 0.0))
    diff = v - flow
    assert ngs.Integrate(diff * diff, v.space.mesh)**0.5 < 1e-12


def test_buffer_and_phase_range():
    base = square_mesh(0.2)
    c = _front(base, 0.5)
    ne = amr.adapted_mesh(base, c, (0, 1), **OPTIONS).ne
    assert amr.adapted_mesh(base, c, (0, 1), **OPTIONS | {"buffer": 0.15}).ne > ne
    double = ngs.GridFunction(c.space)
    double.vec.data = 2 * c.vec
    assert amr.adapted_mesh(base, double, (-1, 1), **OPTIONS).ne == ne


@pytest.mark.parametrize("name", MODELS)
def test_transfer(tmp_path, name):
    model = get_model(_cfg(tmp_path, name))
    base = square_mesh(0.2)
    fine = amr.adapted_mesh(base, _front(base, 0.5), (0, 1), **OPTIONS)
    old, new = (ngs.GridFunction(model.spaces(m)) for m in (fine, base))
    for i, gf in enumerate(old.components):
        gf.Set(ngs.exp(ngs.x + i * ngs.y) if gf.dim == 1 else
               ngs.CF((ngs.sin(ngs.pi * ngs.x) * ngs.y, ngs.sin(ngs.pi * ngs.y) * ngs.x)))
    ngs.Projector(old.space.FreeDofs(), True).Project(old.vec)
    amr.transfer(old, new, model.c_index)
    for i, (a, b) in enumerate(zip(old.components, new.components)):
        diff = a - b
        error = ngs.Integrate(ngs.InnerProduct(diff, diff), fine)**0.5
        assert error < 0.02 * ngs.Integrate(ngs.InnerProduct(a, a), fine)**0.5, i
    k = model.c_index
    assert ngs.Integrate(new.components[k], base) == pytest.approx(
        ngs.Integrate(old.components[k], fine), rel=1e-13)
    fixed = ~np.array(list(new.space.FreeDofs()), dtype=bool)
    assert not new.vec.FV().NumPy()[fixed].any()


@pytest.mark.parametrize("name", MODELS)
def test_run_conserves_mass_and_restarts(tmp_path, name):
    whole, split = tmp_path / "whole", tmp_path / "split"
    run(_cfg(tmp_path, name), out_dir=whole, max_steps=6)
    rows = _rows(whole)
    cells = [int(r["cells"]) for r in rows]
    assert [r["accepted"] for r in rows] == ["1"] * 6
    assert min(cells) > io.load_mesh(whole).ne  # the bubble was resolved before the first step
    if name == "CH":
        assert len(set(cells)) > 1
    mass = np.array([float(r["mass"]) for r in rows])
    np.testing.assert_allclose(mass, mass[0], rtol=0, atol=1e-10)

    run(_cfg(tmp_path, name), out_dir=split, max_steps=3)
    run(_cfg(tmp_path, name, "restart=true"), out_dir=split, max_steps=3)
    assert [int(r["cells"]) for r in _rows(split)] == cells
    for a, b in zip(_state(whole).components, _state(split).components):
        a, b = a.vec.FV().NumPy(), b.vec.FV().NumPy()
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-7 * np.abs(a).max())


def test_post_reads_each_state_on_its_mesh(tmp_path):
    cfg = _cfg(tmp_path, "CH")
    out = tmp_path / "run"
    run(cfg, out_dir=out, max_steps=4)
    io.sol_to_vtu(out, get_model(cfg), mesh=io.load_mesh(out), subdivision=0)
    assert (out / "transient.pvd").read_text().count("<DataSet ") == 4
    written = [int(p.read_text(errors="ignore").split('NumberOfCells="')[1].split('"')[0])
               for p in sorted((out / "vtu").glob("*.vtu"))]
    assert written == [int(r["cells"]) for r in _rows(out)]


@pytest.mark.parametrize("setting", ["amr_levels=0", "amr_every=0", "amr_theta=0",
                                     "amr_buffer=-1", "amr_theta=.nan"])
def test_bad_settings(tmp_path, setting):
    with pytest.raises(ValueError, match="amr_"):
        run(_cfg(tmp_path, "CH", setting), out_dir=tmp_path / "run", max_steps=1)
