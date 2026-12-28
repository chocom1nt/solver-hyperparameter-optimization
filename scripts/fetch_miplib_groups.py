"""Fetch the MIPLIB 2017 Benchmark Set instance-family labels.

The script prefers the operating system certificate store through ``truststore``.
It never disables TLS certificate verification. If the network uses a custom
certificate authority, pass its PEM bundle with ``--ca-bundle`` or set
``MIPLIB_CA_BUNDLE`` / ``SSL_CERT_FILE``.

If direct HTTPS access is unavailable, save the official page in a browser and
pass it with ``--html-file``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import ssl
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://miplib.zib.de/set_benchmark.html"
USER_AGENT = "MILP-Solver-Tuner/1.0 (research metadata fetcher)"
DEFAULT_TIMEOUT = 30


def build_ssl_context(ca_bundle: Path | None = None) -> ssl.SSLContext:
    """Build a verified TLS context using a custom or native trust store."""
    configured_bundle = ca_bundle or _environment_ca_bundle()
    if configured_bundle is not None:
        if not configured_bundle.is_file():
            raise FileNotFoundError(
                f"CA bundle does not exist or is not a file: {configured_bundle}"
            )
        # NOTE: An explicit CA bundle is useful behind enterprise TLS proxies.
        return ssl.create_default_context(cafile=str(configured_bundle))

    try:
        import truststore

        # NOTE: truststore reads the OS trust store (Windows CryptoAPI on Windows).
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        # NOTE: Keep normal certificate verification as a safe fallback.
        return ssl.create_default_context()


def _environment_ca_bundle() -> Path | None:
    """Return an explicitly configured PEM bundle, if any."""
    value = os.environ.get("MIPLIB_CA_BUNDLE")
    if value:
        return Path(value).expanduser().resolve()

    value = os.environ.get("SSL_CERT_FILE")
    if value:
        return Path(value).expanduser().resolve()

    return None


def fetch_html(
    url: str = URL,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    ca_bundle: Path | None = None,
) -> bytes:
    """Download the page with certificate verification enabled."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    context = build_ssl_context(ca_bundle)

    try:
        with urllib.request.urlopen(
            request,
            context=context,
            timeout=timeout,
        ) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"MIPLIB returned HTTP {exc.code} ({exc.reason}) for {url}"
        ) from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, ssl.SSLCertVerificationError):
            raise RuntimeError(_certificate_error_message(url, reason)) from exc
        raise RuntimeError(
            f"Could not download {url}: {reason}. Check your internet connection "
            "or use --html-file with a locally saved copy of the page."
        ) from exc
    except ssl.SSLCertVerificationError as exc:
        raise RuntimeError(_certificate_error_message(url, exc)) from exc


def _certificate_error_message(url: str, error: Exception) -> str:
    """Return actionable guidance for TLS certificate-chain failures."""
    return (
        f"TLS certificate verification failed while accessing {url}: {error}\n\n"
        "Recommended fixes (in this order):\n"
        "  1. Update the OS root certificates / Windows certificate store.\n"
        "  2. Install truststore: python -m pip install truststore\n"
        "  3. If your network uses an enterprise proxy, export its trusted CA "
        "certificate to PEM and pass --ca-bundle C:\\path\\to\\ca.pem.\n"
        "  4. Alternatively, save the page in your browser and pass --html-file "
        "C:\\path\\to\\set_benchmark.html.\n\n"
        "TLS verification is intentionally not disabled."
    )


def _flatten_column(column: object) -> str:
    """Flatten regular or MultiIndex pandas column labels."""
    if isinstance(column, tuple):
        parts = [str(part).strip() for part in column if str(part).strip()]
        return " ".join(parts).strip().lower()
    return str(column).strip().lower()


def parse_groups_from_html(html_content: bytes | str) -> pd.DataFrame:
    """Parse the Instance and Group columns from the official HTML table."""
    if isinstance(html_content, str):
        html_content = html_content.encode("utf-8")

    try:
        # Decode explicitly: BytesIO may be guessed as a legacy Windows
        # encoding by the HTML parser, corrupting Unicode group labels.
        decoded_html = html_content.decode("utf-8-sig")
        tables = pd.read_html(io.StringIO(decoded_html))
    except (ValueError, ImportError) as exc:
        raise RuntimeError(
            "Could not parse the downloaded HTML table. Make sure lxml is "
            "installed and that the saved page is the MIPLIB Benchmark Set page."
        ) from exc

    table: pd.DataFrame | None = None
    instance_col: object | None = None
    group_col: object | None = None

    for candidate in tables:
        normalized_columns = {
            column: _flatten_column(column) for column in candidate.columns
        }
        candidate_instance = next(
            (
                column
                for column, normalized in normalized_columns.items()
                if "instance" in normalized
            ),
            None,
        )
        candidate_group = next(
            (
                column
                for column, normalized in normalized_columns.items()
                if "group" in normalized
            ),
            None,
        )
        if candidate_instance is not None and candidate_group is not None:
            table = candidate.copy()
            instance_col = candidate_instance
            group_col = candidate_group
            break

    if table is None or instance_col is None or group_col is None:
        raise RuntimeError(
            "Could not find a MIPLIB table containing both Instance and Group columns. "
            "The website layout may have changed."
        )

    result = pd.DataFrame(
        {
            "name": table[instance_col].astype(str).str.strip(),
            "family": table[group_col].astype(str).str.strip(),
        }
    )
    result["name"] = result["name"].str.replace(
        r"\.mps(?:\.gz)?$", "", regex=True, case=False
    )
    result = result[result["name"].ne("") & result["name"].ne("nan")].copy()

    # NOTE: An ungrouped instance is treated as its own singleton family.
    missing_groups = {"–", "—", "-", "nan", "none", ""}
    missing_mask = result["family"].str.lower().isin(missing_groups)
    result.loc[missing_mask, "family"] = result.loc[missing_mask, "name"]

    # FIXME: Duplicate instance names would make grouped data splits ambiguous.
    duplicates = result["name"].duplicated(keep=False)
    if duplicates.any():
        duplicate_names = sorted(result.loc[duplicates, "name"].unique())
        raise RuntimeError(
            "The MIPLIB HTML table contains duplicate instance names: "
            + ", ".join(duplicate_names[:10])
        )

    return result.reset_index(drop=True)


def _read_local_html(path: Path) -> bytes:
    """Read an HTML snapshot saved by the user in a browser."""
    if not path.is_file():
        raise FileNotFoundError(f"HTML file not found: {path}")
    return path.read_bytes()


def save_groups(result: pd.DataFrame, output: Path, source: str) -> None:
    """Save the group CSV and a small provenance sidecar JSON."""
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8")

    metadata = {
        "source_url": URL if source == "download" else None,
        "source_file": source if source != "download" else None,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(result),
        "columns": ["name", "family"],
        "missing_group_policy": "ungrouped instances are singleton families",
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/metadata/miplib2017_groups.csv",
        help="Output CSV path (default: data/metadata/miplib2017_groups.csv)",
    )
    parser.add_argument(
        "--html-file",
        type=Path,
        help="Parse a locally saved MIPLIB HTML page instead of downloading it.",
    )
    parser.add_argument(
        "--ca-bundle",
        type=Path,
        help="PEM file containing trusted CA certificates (for example, proxy CA).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"HTTPS timeout in seconds (default: {DEFAULT_TIMEOUT}).",
    )
    return parser.parse_args()


def main() -> int:
    """Download or parse the MIPLIB family table and save it locally."""
    args = parse_args()
    if args.timeout <= 0:
        print("ERROR: --timeout must be positive.", file=sys.stderr)
        return 2

    try:
        if args.html_file:
            html_content = _read_local_html(args.html_file)
            source = str(args.html_file.resolve())
        else:
            html_content = fetch_html(
                timeout=args.timeout,
                ca_bundle=args.ca_bundle,
            )
            source = "download"

        result = parse_groups_from_html(html_content)
        save_groups(result, args.output, source)
    except (FileNotFoundError, RuntimeError, OSError, ssl.SSLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Saved {len(result)} family labels to {args.output}")
    if len(result) != 240:
        print(
            "WARNING: Expected 240 Benchmark Set v2 instances, "
            f"but parsed {len(result)} rows. Check the source page/version."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
