"""Build the Russian coursework report with LuaLaTeX and Biber."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX_ROOT = ROOT / "docs" / "latex" / "thesis"
DEFAULT_OUTPUT = ROOT / "artifacts" / "pdf" / "coursework-report.pdf"


def build_report(
    output: Path = DEFAULT_OUTPUT,
    *,
    include_frontmatter: bool = True,
    from_toc: bool = False,
    run_overfull: bool = True,
) -> Path:
    """Compile either the complete document or the main text without front matter."""
    required_tools = ("latexmk", "lualatex", "biber")
    missing = [tool for tool in required_tools if not shutil.which(tool)]
    if missing:
        raise RuntimeError(
            "Не найдены необходимые инструменты: " + ", ".join(missing)
            + ". Установите TeX Live с LuaLaTeX, latexmk и Biber."
        )

    if from_toc and include_frontmatter:
        raise ValueError("from_toc нельзя совмещать с include_frontmatter")
    source_name = (
        "main.tex" if include_frontmatter
        else "main-from-toc.tex" if from_toc
        else "main-no-frontmatter.tex"
    )
    job_name = Path(source_name).stem
    # Remove stale auxiliary files so old citations or labels cannot leak into a rebuild.
    clean_command = ["latexmk", "-C", source_name]
    # The cleanup command prints latexmk's default DVI target even though it
    # does not compile anything. Keep that housekeeping output out of the log.
    subprocess.run(
        clean_command,
        cwd=TEX_ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

    # Use a fixed compilation sequence instead of latexmk's automatic rerun
    # detection. The number of passes is deterministic and prevents a stale
    # auxiliary file from triggering an unnecessarily long rebuild.
    lualatex = [
        "lualatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        "-synctex=0",
        source_name,
    ]
    commands = [
        (lualatex, TEX_ROOT / f"{job_name}.log"),
        (["biber", job_name], TEX_ROOT / f"{job_name}.blg"),
        (lualatex, TEX_ROOT / f"{job_name}.log"),
        (lualatex, TEX_ROOT / f"{job_name}.log"),
    ]
    for command, log_path in commands:
        print("$ " + " ".join(command), flush=True)
        try:
            subprocess.run(command, cwd=TEX_ROOT, check=True)
        except subprocess.CalledProcessError:
            if log_path.is_file():
                log_lines = log_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                print(
                    f"\n--- Последние 80 строк {log_path.name} ---",
                    file=sys.stderr,
                )
                print("\n".join(log_lines[-80:]), file=sys.stderr)
                print(f"--- конец {log_path.name} ---", file=sys.stderr)
            raise

    built_pdf = TEX_ROOT / f"{job_name}.pdf"
    if not built_pdf.is_file():
        raise FileNotFoundError(f"LaTeX не создал PDF: {built_pdf}")

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_pdf, output)

    # The checked-in Overfull configuration targets the full document build.
    if run_overfull and include_frontmatter and shutil.which("overfull"):
        check = ["overfull", "check"]
        print("$ " + " ".join(check))
        subprocess.run(check, cwd=TEX_ROOT, check=True)
    elif run_overfull and include_frontmatter:
        print(
            "Overfull CLI не установлен; сборка выполнена через latexmk. "
            "При необходимости выполните `overfull check` в docs/latex/thesis."
        )

    print(f"PDF создан: {output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--from-toc",
        action="store_true",
        help="собрать документ начиная с оглавления, без титула, задания и аннотации",
    )
    parser.add_argument(
        "--no-frontmatter",
        action="store_true",
        help="собрать только основной текст: без титула, листов задания, содержания и аннотации",
    )
    parser.add_argument(
        "--both",
        action="store_true",
        help="собрать обе версии PDF: полную и без вступительных листов",
    )
    parser.add_argument(
        "--no-overfull",
        action="store_true",
        help="не запускать Overfull после компиляции полной версии",
    )
    args = parser.parse_args()

    try:
        if args.both and (args.no_frontmatter or args.from_toc):
            parser.error("--both нельзя использовать вместе с --no-frontmatter")
        if args.both:
            full_path = args.output
            body_path = args.output.with_name(
                f"{args.output.stem}-no-frontmatter{args.output.suffix}"
            )
            build_report(full_path, include_frontmatter=True, run_overfull=not args.no_overfull)
            build_report(body_path, include_frontmatter=False, run_overfull=False)
        else:
            build_report(
                args.output,
                include_frontmatter=not (args.no_frontmatter or args.from_toc),
                from_toc=args.from_toc,
                run_overfull=not args.no_overfull,
            )
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
