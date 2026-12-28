from __future__ import annotations

import gzip

import pytest

from milp_tuner.data.metadata_extractor import extract_metadata

TOY_MPS = """\
NAME          TOY
OBJSENSE
 MIN
ROWS
 N  OBJ
 G  C1
 E  C2
COLUMNS
    X         OBJ       1       C1        1
    Y         OBJ       2       C1        1
    Y         C2        1
RHS
    RHS1      C1        1       C2        0
BOUNDS
 BV BND       X
 BV BND       Y
ENDATA
"""


def test_extract_metadata_from_mps(tmp_path):
    path = tmp_path / "toy.mps"
    path.write_text(TOY_MPS, encoding="utf-8")
    features = extract_metadata(str(path))
    assert features["name"] == "toy"
    assert features["num_vars"] == 2
    assert features["num_binary"] == 2
    assert features["num_integer"] == 0
    assert features["num_continuous"] == 0
    assert features["num_constraints"] == 2
    assert features["num_nonzeros"] == 3
    assert features["matrix_density"] == pytest.approx(0.75)
    assert features["obj_sense"] == "min"
    assert features["num_eq_constraints"] == 1


def test_extract_metadata_from_gzip(tmp_path):
    path = tmp_path / "toy.mps.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(TOY_MPS)
    features = extract_metadata(str(path))
    assert features["num_vars"] == 2
    assert features["num_constraints"] == 2


def test_missing_instance_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_metadata(str(tmp_path / "missing.mps"))
