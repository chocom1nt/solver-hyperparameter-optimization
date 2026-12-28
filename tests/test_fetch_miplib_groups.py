"""Tests for robust MIPLIB family-table retrieval and parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.fetch_miplib_groups import (
    _read_local_html,
    parse_groups_from_html,
    save_groups,
)


HTML = """\
<html>
  <body>
    <table>
      <thead>
        <tr><th>Instance</th><th>Variables</th><th>Group</th></tr>
      </thead>
      <tbody>
        <tr><td>50v-10</td><td>2013</td><td>\u2013</td></tr>
        <tr><td>drayage-25-23</td><td>11090</td><td>drayage</td></tr>
      </tbody>
    </table>
  </body>
</html>
""".encode("utf-8")


def test_parse_groups_handles_ungrouped_instances():
    result = parse_groups_from_html(HTML)

    assert list(result.columns) == ["name", "family"]
    assert result.to_dict(orient="records") == [
        {"name": "50v-10", "family": "50v-10"},
        {"name": "drayage-25-23", "family": "drayage"},
    ]


def test_parse_groups_strips_mps_extensions():
    html = HTML.replace(b"50v-10", b"50v-10.mps.gz")
    result = parse_groups_from_html(html)
    assert result.iloc[0]["name"] == "50v-10"


def test_parse_groups_rejects_duplicate_instances():
    html = HTML.replace(
        b"</tbody>",
        b"<tr><td>50v-10</td><td>1</td><td>family</td></tr></tbody>",
    )
    with pytest.raises(RuntimeError, match="duplicate instance names"):
        parse_groups_from_html(html)


def test_parse_groups_reports_missing_columns():
    html = b"<table><tr><th>Name</th><th>Category</th></tr></table>"
    with pytest.raises(RuntimeError, match="Instance and Group"):
        parse_groups_from_html(html)


def test_local_html_and_output_sidecar(tmp_path: Path):
    input_path = tmp_path / "set_benchmark.html"
    input_path.write_bytes(HTML)

    result = parse_groups_from_html(_read_local_html(input_path))
    output_path = tmp_path / "miplib2017_groups.csv"
    save_groups(result, output_path, str(input_path))

    saved = pd.read_csv(output_path)
    metadata = json.loads(output_path.with_suffix(".json").read_text("utf-8"))
    assert len(saved) == 2
    assert metadata["rows"] == 2
    assert metadata["source_file"] == str(input_path)


def test_local_html_requires_existing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        _read_local_html(tmp_path / "missing.html")


def test_ssl_context_keeps_certificate_verification_enabled():
    import ssl

    from scripts.fetch_miplib_groups import build_ssl_context

    context = build_ssl_context()
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_ssl_context_rejects_missing_custom_ca_bundle(tmp_path: Path):
    from scripts.fetch_miplib_groups import build_ssl_context

    with pytest.raises(FileNotFoundError, match="CA bundle does not exist"):
        build_ssl_context(tmp_path / "missing-ca.pem")
