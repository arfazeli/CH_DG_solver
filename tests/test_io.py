import re

import numpy as np
import ngsolve as ngs
import pytest
from netgen.geom2d import unit_square

from phasefield_dg import io
from phasefield_dg.config import Config, PhysicsConfig
from phasefield_dg.models import CHModel, ModelH


@pytest.fixture(scope="module")
def mesh():
    return ngs.Mesh(unit_square.GenerateMesh(maxh=0.25))


def _model(name):
    phys = PhysicsConfig(model=name)
    phys.rho2, phys.eta2 = phys.rho1, phys.eta1
    return {"CH": CHModel, "H": ModelH}[name](Config(physics=phys))


def _random_state(mesh, model, seed=0):
    s = ngs.GridFunction(model.spaces(mesh))
    s.vec.FV().NumPy()[:] = np.random.default_rng(seed).standard_normal(len(s.vec))
    return s


@pytest.mark.parametrize("name", ["CH", "H"])
def test_save_load_round_trip(tmp_path, mesh, name):
    model = _model(name)
    s = _random_state(mesh, model)
    path = io.save_state(s, tmp_path, 0.125)
    assert path == io.state_path(tmp_path, 0.125)
    s2 = ngs.GridFunction(s.space)
    io.load_state(s2, path)
    assert np.array_equal(s.vec.FV().NumPy(), s2.vec.FV().NumPy())


def test_find_last_state(tmp_path, mesh):
    s = _random_state(mesh, _model("CH"))
    for t in (0.0, 1e-5, 0.0001, 2e-5):
        io.save_state(s, tmp_path, t)
    path, t = io.find_last_state(tmp_path)
    assert t == 0.0001 and path == io.state_path(tmp_path, 0.0001)


def test_find_last_state_empty(tmp_path):
    with pytest.raises(FileNotFoundError, match="no .sol"):
        io.find_last_state(tmp_path)


def _array_components(vtu):
    text = open(vtu, errors="ignore").read()
    return dict((n, int(c)) for n, c in re.findall(
        r'<DataArray[^>]*Name="([^"]+)"[^>]*NumberOfComponents="(\d+)"', text)) | {
        n: 1 for n in re.findall(r'<DataArray[^>]*Name="([^"]+)"(?![^>]*NumberOfComponents)', text)}


@pytest.mark.parametrize("name", ["CH", "H"])
def test_write_vtk(tmp_path, mesh, name):
    model = _model(name)
    vtu = io.write_vtk(mesh, _random_state(mesh, model), model, tmp_path / "snap")
    assert vtu == str(tmp_path / "snap.vtu")
    assert (tmp_path / "snap.vtu").stat().st_size > 0
    comps = _array_components(vtu)
    assert set(model.components) <= set(comps)
    if name == "H":
        assert comps["u"] == 3


def test_sol_to_vtu(tmp_path, mesh):
    model = _model("H")
    io.save_mesh(mesh, tmp_path)
    times = [0.0, 1e-5, 0.0001]
    for i, t in enumerate(times):
        io.save_state(_random_state(mesh, model, seed=i), tmp_path / "sol", t)
    pvd = io.sol_to_vtu(tmp_path, model)
    assert len(list((tmp_path / "vtu").glob("*.vtu"))) == 3
    text = open(pvd).read()
    assert [float(t) for t in re.findall(r'timestep="([^"]+)"', text)] == times
    for f in re.findall(r'file="([^"]+)"', text):
        assert (tmp_path / f).is_file()


def test_mesh_round_trip(tmp_path, mesh):
    io.save_mesh(mesh, tmp_path)
    m2 = io.load_mesh(tmp_path)
    assert m2.ne == mesh.ne
    # .vol is text with 16 decimals, so coordinates come back to within ~1 ulp
    np.testing.assert_allclose([v.point for v in m2.vertices],
                               [v.point for v in mesh.vertices], rtol=0, atol=1e-15)
