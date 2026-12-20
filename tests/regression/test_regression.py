"""Compare fresh solver runs against the golden snapshots in this directory.

Regenerate goldens (only on purpose):  python tests/regression/make_snapshots.py
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_snapshots as ms  # noqa: E402


@pytest.mark.parametrize("name", ms.CASES)
def test_matches_golden(name, tmp_path):
    if name.startswith("chns") and not os.environ.get("CHNS_SRC"):
        pytest.fail("CHNS_SRC must point at a CHNS_DG_solver checkout")
    out = tmp_path / (name + ".npz")
    ms.run_case(name, out)
    assert ms.max_rel_diff(out, ms.HERE / (name + ".npz")) <= ms.RTOL


@pytest.mark.parametrize("name", ms.PKG_CASES)
def test_package_matches_golden(name, tmp_path):
    if name.startswith("pkgstep_chns") and not os.environ.get("CHNS_SRC"):
        pytest.fail("CHNS_SRC must point at a CHNS_DG_solver checkout")
    out = tmp_path / (name + ".npz")
    ms.run_case(name, out)
    assert ms.max_rel_diff(out, ms.HERE / (ms.PKG_CASES[name] + ".npz")) <= ms.RTOL
