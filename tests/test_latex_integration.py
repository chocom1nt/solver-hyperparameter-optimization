from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from scripts import build_latex


def test_build_report_uses_full_entrypoint_and_copies_pdf(tmp_path, monkeypatch):
    tex_root = tmp_path / "tex"
    tex_root.mkdir()
    output = tmp_path / "artifacts" / "report.pdf"
    monkeypatch.setattr(build_latex, "TEX_ROOT", tex_root)
    monkeypatch.setattr(build_latex.shutil, "which", lambda _: "/usr/bin/fake-tool")
    calls = []

    def fake_run(command, *, cwd, check, **kwargs):
        calls.append((command, cwd, check))
        (Path(cwd) / "main.pdf").write_bytes(b"%PDF-1.7\nminimal test pdf")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(build_latex.subprocess, "run", fake_run)

    result = build_latex.build_report(output, run_overfull=False)

    assert result == output.resolve()
    assert result.read_bytes().startswith(b"%PDF-1.7")
    assert len(calls) == 5
    assert calls[0][0][:2] == ["latexmk", "-C"]
    assert calls[1][0][0] == "lualatex"
    assert "-interaction=nonstopmode" in calls[1][0]
    assert calls[2][0] == ["biber", "main"]
    assert calls[3][0][0] == "lualatex"
    assert calls[4][0][-1] == "main.tex"
    assert calls[1][1] == tex_root
    assert calls[1][2] is True


def test_build_report_uses_body_entrypoint_without_frontmatter(tmp_path, monkeypatch):
    tex_root = tmp_path / "tex"
    tex_root.mkdir()
    output = tmp_path / "body.pdf"
    monkeypatch.setattr(build_latex, "TEX_ROOT", tex_root)
    monkeypatch.setattr(build_latex.shutil, "which", lambda _: "/usr/bin/fake-tool")
    calls = []

    def fake_run(command, *, cwd, check, **kwargs):
        calls.append(command)
        (Path(cwd) / "main-no-frontmatter.pdf").write_bytes(b"%PDF-1.7\nbody only")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(build_latex.subprocess, "run", fake_run)
    result = build_latex.build_report(
        output, include_frontmatter=False, run_overfull=False
    )

    assert result == output.resolve()
    assert result.read_bytes().startswith(b"%PDF-1.7")
    assert calls[1][0] == "lualatex"
    assert calls[2] == ["biber", "main-no-frontmatter"]
    assert calls[4][-1] == "main-no-frontmatter.tex"


def test_build_report_fails_when_latexmk_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(build_latex.shutil, "which", lambda name: None)
    try:
        build_latex.build_report(tmp_path / "report.pdf", run_overfull=False)
    except RuntimeError as exc:
        assert "latexmk" in str(exc)
    else:
        raise AssertionError("Expected a helpful error if LaTeX tools are unavailable")


def test_overfull_config_uses_supported_build_engine():
    config_path = build_latex.TEX_ROOT / "overfull.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["main"] == "main.tex"
    assert config["build"]["engine"] in {"auto", "local", "docker"}
