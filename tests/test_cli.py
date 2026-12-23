import csv
import subprocess
import sys
from pathlib import Path

import ngsolve as ngs
import numpy as np
import pytest

from phasefield_dg import io
from phasefield_dg.config import load_yaml
from phasefield_dg.models import get_model

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "cases"
CH = CASES / "spinodal_ch.yaml"
AGG = CASES / "bubble_agg.yaml"

sys.path.insert(0, str(ROOT / "tests/regression"))
import make_snapshots as ms  # noqa: E402


def _cli(*args, error=None):
    result = subprocess.run([sys.executable, "-m", "phasefield_dg", *map(str, args)],
                            cwd=ROOT, capture_output=True, text=True)
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode > 0 and error in result.stderr, result.stderr
        assert "Traceback" not in result.stderr


def _rows(out):
    with (out / "log.csv").open() as f:
        return list(csv.DictReader(f))


def _last(out):
    model = get_model(load_yaml(out / "config.yaml"))
    path = Path(io.find_last_state(out / "sol")[0])
    own_mesh = path.with_suffix(".vol")
    mesh = ngs.Mesh(str(own_mesh)) if own_mesh.exists() else io.load_mesh(out)
    s = ngs.GridFunction(model.spaces(mesh))
    io.load_state(s, path)
    return s


def _assert_close(a, ref, rtol=1e-9):
    np.testing.assert_allclose(a, ref, rtol=0, atol=rtol * np.abs(ref).max())


@pytest.mark.parametrize("case,h,n", [(CH, 0.1, 5), (AGG, 0.005, 3)])
def test_cli_matches_reference(tmp_path, case, h, n):
    ref_path = ms.HERE / "ch_random.npz"
    if case == AGG:
        ref_path = tmp_path / "ref.npz"
        ms.run_case("chns_agg_bubble_generated", ref_path)
    tmp_path = tmp_path / "run"
    _cli("run", case, "--out", tmp_path, "--max-steps", n,
         "--set", f"discretisation.maxh={h}", "save_every=4")
    assert len(_rows(tmp_path)) == n
    s = _last(tmp_path)
    with np.load(ref_path) as ref:
        if case == CH:
            for gf, name in zip(s.components, ("c", "mu")):
                _assert_close(gf.vec.FV().NumPy(), ref[name])
        else:
            _assert_close(s.vec.FV().NumPy(), ref["s"])
            hist = [[float(row[k]) for k in ("dt", "accepted", "dt_new")]
                    for row in _rows(tmp_path)]
            _assert_close(np.array(hist), ref["dt_hist"])


@pytest.mark.parametrize("name,h", [("spinodal_ch", 0.25), ("bubble_agg", 0.005),
                                    ("perturbed_interface_h", 0.2), ("block_agg", 0.2),
                                    ("spinodal_amr", 0.2)])
def test_cases(tmp_path, name, h):
    case = CASES / f"{name}.yaml"
    cfg = load_yaml(case)
    _cli("run", case, "--out", tmp_path, "--max-steps", 2, "--set", f"maxh={h}")
    rows = _rows(tmp_path)
    assert [int(r["accepted"]) for r in rows] == [1, 1] and float(rows[-1]["t"]) > 0
    assert np.isfinite(_last(tmp_path).vec.FV().NumPy()).all()
    assert load_yaml(tmp_path / "config.yaml").physics == cfg.physics


@pytest.mark.parametrize("setting,message", [("amr_levels=two", "amr_levels"),
                                               ("bogus=1", "unknown config key"),
                                               ("physics.maxh=1", "physics.maxh"),
                                               ("adaptive=maybe", "adaptive")])
def test_bad_case(tmp_path, setting, message):
    _cli("run", CH, "--out", tmp_path, "--max-steps", 1, "--set", setting, error=message)
    assert not list(tmp_path.iterdir())


def test_restart_and_post(tmp_path):
    args = ("run", CH, "--out", tmp_path, "--max-steps", 2, "--set")
    _cli(*args, "maxh=0.25", "vtk_every=2")
    assert len(list((tmp_path / "vtu").glob("*.vtu"))) == 1
    saved = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    _cli(*args, "maxh=0.2", error="not empty")
    assert all(p.read_bytes() == data for p, data in saved.items())
    _cli(*args, "restart=true", "maxh=0.2", "tau=0.5")
    rows = _rows(tmp_path)
    assert [int(r["accepted"]) for r in rows] == [1] * 4
    np.testing.assert_allclose([float(r["t"]) for r in rows], np.arange(1, 5)*1e-6, rtol=1e-12)
    assert all(p.read_bytes() == data for p, data in saved.items() if p.name != "log.csv")
    _cli("post", tmp_path, "--subdivision", 1)
    assert (tmp_path / "transient.pvd").read_text().count("<DataSet ") == 4
    assert len(list((tmp_path / "vtu").glob("*.vtu"))) == 4


def test_subnanosecond_checkpoint_times(tmp_path):
    args = ("run", CH, "--out", tmp_path, "--max-steps", 2, "--set",
            "maxh=0.25", "tau=5e-10", "vtk_every=1")
    _cli(*args)
    _cli(*args, "restart=true")
    times = [float(row["t"]) for row in _rows(tmp_path)]
    assert len(set(times)) == 4
    assert io.find_last_state(tmp_path / "sol")[1] == times[-1]
    assert len(list((tmp_path / "sol").glob("*.sol"))) == 4
    assert len(list((tmp_path / "vtu").glob("*.vtu"))) == 4
    _cli("post", tmp_path)
    from xml.etree import ElementTree
    data = ElementTree.parse(tmp_path / "transient.pvd").iter("DataSet")
    assert [float(elem.attrib["timestep"]) for elem in data] == times


def test_restart_preserves_discretisation(tmp_path):
    args = ("run", CH, "--out", tmp_path, "--max-steps", 1, "--set", "maxh=0.25")
    _cli(*args)
    for key in ("limiter=true", "penalty_param=9", "eps_p=0.01", "amr=true"):
        _cli(*args, "restart=true", key, error="discretisation")
    assert len(_rows(tmp_path)) == 1


def test_incomplete_checkpoint_is_not_published(tmp_path):
    from phasefield_dg.runner import _save

    class InterruptedSave:
        def Save(self, path):
            Path(path).write_bytes(b"partial")
            raise OSError("interrupted")

    with pytest.raises(OSError, match="interrupted"):
        _save(InterruptedSave(), tmp_path, 0.1)
    assert not list((tmp_path / "sol").glob("*.sol"))


@pytest.mark.parametrize("tail", [b"", b"0.0000,"])
def test_interrupted_adaptive_restart(tmp_path, tail):
    args = ("run", AGG, "--max-steps", 4, "--set", "maxh=0.01", "dt_init=3e-6",
            "save_every=2", "vtk_every=4")
    _cli(*args, "--out", tmp_path)
    expected = _last(tmp_path).vec.FV().NumPy().copy()
    rows = _rows(tmp_path)
    assert [row["accepted"] for row in rows] == ["1"] * 4
    # Simulate interruption after step 3, before the next checkpoint.
    Path(io.find_last_state(tmp_path / "sol")[0]).unlink()
    frame, = (tmp_path / "vtu").glob("*.vtu")
    frame.unlink()
    log = tmp_path / "log.csv"
    interrupted = b"".join(log.read_bytes().splitlines(keepends=True)[:4]) + tail
    log.write_bytes(interrupted)
    _cli("run", tmp_path / "config.yaml", "--max-steps", 2, "--set", "restart=true")
    assert _rows(tmp_path) == rows
    assert frame.exists()  # restored accepted-step count
    np.testing.assert_allclose(_last(tmp_path).vec.FV().NumPy(), expected, rtol=1e-12)
    backup, = tmp_path.glob("log.csv.*.bak")
    assert backup.read_bytes() == interrupted


def test_adaptive_restart(tmp_path):
    args = ("run", AGG, "--max-steps", 2, "--set", "maxh=0.01", "dt_init=3e-6")
    _cli(*args, "--out", tmp_path / "split")
    previous = _rows(tmp_path / "split")[-1]
    _cli(*args, "restart=true", "dt_init=0.001", "--out", tmp_path / "split")
    rows = _rows(tmp_path / "split")
    assert rows[2]["dt"] == previous["dt_new"]
    assert float(rows[2]["t"]) == float(previous["t"]) + float(rows[2]["dt"])
    _cli("run", AGG, "--out", tmp_path / "whole", "--max-steps", 4, "--set", "maxh=0.01", "dt_init=3e-6")
    expected, actual = _last(tmp_path / "whole"), _last(tmp_path / "split")
    np.testing.assert_allclose(actual.vec.FV().NumPy(), expected.vec.FV().NumPy(), rtol=1e-12)


def test_failed_fixed_step(tmp_path):
    args = ("run", CH, "--max-steps", 1, "--set", "maxh=0.25")
    _cli(*args, "--out", tmp_path)
    state = _last(tmp_path)
    _cli(*args, "restart=true", "newton_maxits=1", "newton_tol=1e-30",
         "--out", tmp_path, error="Newton")
    assert int(_rows(tmp_path)[-1]["accepted"]) == 0
    np.testing.assert_array_equal(_last(tmp_path).vec.FV().NumPy(), state.vec.FV().NumPy())


def test_threads_and_end_time(tmp_path, monkeypatch, caplog):
    from phasefield_dg.runner import run

    path = tmp_path / "legacy.yaml"
    path.write_text("model: CH\ntend: 1.5e-6\nmaxh: 0.2\ntype: random\nnewton_tol: 20\n")
    with caplog.at_level("INFO"):
        cfg = load_yaml(path)
    assert cfg.time_stepping.t_final == 1.5e-6 and "tend" in caplog.text
    calls = []
    monkeypatch.setenv("NGS_NUM_THREADS", "3")
    monkeypatch.setattr(ngs, "SetNumThreads", calls.append)
    result = run(cfg, out_dir=tmp_path / "run")
    assert calls == [3]
    assert (result.t, result.steps, result.rejects, result.newton_failures) == (1.5e-6, 2, 0, 0)


def test_rejected_bubble_stops_at_minimum(tmp_path):
    _cli("run", AGG, "--out", tmp_path, "--max-steps", 2,
         "--set", "maxh=0.01", "dt_min=7e-5", error="dt_min")
    rows = _rows(tmp_path)
    assert [int(r["accepted"]) for r in rows] == [0, 0]
    assert rows[0]["dt_new"] == rows[1]["dt"]
    assert io.find_last_state(tmp_path / "sol")[1] == 0.0


def test_fixed_end_does_not_take_roundoff_step(tmp_path):
    _cli("run", CH, "--out", tmp_path, "--set", "maxh=0.25", "t_final=5e-6")
    rows = _rows(tmp_path)
    assert len(rows) == 5 and float(rows[-1]["t"]) == 5e-6


def test_partial_last_step_keeps_fixed_tau_on_restart(tmp_path):
    _cli("run", CH, "--out", tmp_path, "--set", "maxh=0.25", "t_final=1.5e-6")
    _cli("run", CH, "--out", tmp_path, "--set", "restart=true", "t_final=2.5e-6")
    rows = _rows(tmp_path)
    assert len(rows) == 3 and float(rows[-1]["dt"]) == 1e-6
