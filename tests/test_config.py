import logging

import pytest

from phasefield_dg.config import Config, load_yaml

# flat file as used by the original CH solver
FLAT_YAML = """\
order: 2
initial_roughness: 20.0
tau: 1.0e-6
tend: 3
lamdba: 1.0e-2
M: 1
vtkoutput: true
solver: "Newton"
amr: false
t_final: 1
save_every: 1
"""


def _write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_flat_yaml_loads(tmp_path):
    c = load_yaml(_write(tmp_path, FLAT_YAML))
    assert c.discretisation.order == 2
    assert c.physics.initial_roughness == 20.0
    assert c.time_stepping.tau == 1.0e-6
    assert c.time_stepping.tend == 3.0 and isinstance(c.time_stepping.tend, float)
    assert c.physics.lambda_ch == 1.0e-2
    assert c.physics.M_mob == 1.0
    assert c.output.vtkoutput is True
    assert c.time_stepping.solver == "Newton"
    assert c.discretisation.amr is False
    assert c.time_stepping.t_final == 1.0
    assert c.time_stepping.save_every == 1


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="bogus_key"):
        load_yaml(_write(tmp_path, "order: 2\nbogus_key: 1\n"))


def test_missing_key_takes_default(tmp_path):
    c = load_yaml(_write(tmp_path, "order: 3\n"))
    assert c.discretisation.order == 3
    d = Config()
    assert c.physics == d.physics
    assert c.time_stepping == d.time_stepping
    assert c.runtime.num_threads == 16


def test_legacy_aliases(tmp_path, caplog):
    text = "lamdba: 0.5\nM: 2.0\nIC_TYPE: spinodal\nIC_SPINODAL_SEED: 7\nIC_n1: 3\n"
    with caplog.at_level(logging.DEBUG, logger="phasefield_dg.config"):
        c = load_yaml(_write(tmp_path, text))
    assert c.physics.lambda_ch == 0.5
    assert c.physics.M_mob == 2.0
    assert c.initial_condition.type == "spinodal"
    assert c.initial_condition.spinodal_seed == 7
    assert c.initial_condition.n1 == 3
    assert all(r.levelno == logging.DEBUG for r in caplog.records)
    assert any("lamdba" in r.getMessage() for r in caplog.records)


def test_nested_sections_and_float_strings(tmp_path):
    c = load_yaml(_write(tmp_path, "physics:\n  eta1: 1e-5\n  model: H\nruntime:\n  num_threads: 4\n"))
    assert c.physics.eta1 == 1e-5 and c.physics.model == "H"
    assert c.runtime.num_threads == 4


def test_bad_type_raises(tmp_path):
    with pytest.raises(ValueError, match="order"):
        load_yaml(_write(tmp_path, "order: two\n"))
