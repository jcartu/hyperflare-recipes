# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed validation of `pyproject.toml` and `uv.lock` invariants for hyperflare-recipes."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import parse_qs, urlsplit

TRACKED_REPOS = (
    ("flashinfer-python", "https://github.com/local-inference-lab/flashinfer.git"),
    ("ignition", "https://github.com/NVIDIA/hyperflare-inference.git"),
)
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
MIN_CUBLAS = (13, 6, 1, 10)
EXPECTED_CUTLASS_DSL = "4.8.1"


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for token in version.split("."):
        digits = re.match(r"^(\d+)", token)
        if not digits:
            break
        parts.append(int(digits.group(1)))
    return tuple(parts)


def locked_packages_for_repo(lock: dict, url: str) -> list[tuple[str, str, str]]:
    """Return `[(pkg_name, git_url, sha), ...]` for every locked package sourced from `url`."""
    found: list[tuple[str, str, str]] = []
    for pkg in lock.get("package", []):
        git_url = pkg.get("source", {}).get("git", "")
        if not git_url or "#" not in git_url:
            continue
        base = git_url.split("#", 1)[0].split("?", 1)[0]
        if base == url:
            found.append((str(pkg.get("name", "")), git_url, git_url.rsplit("#", 1)[1]))
    return found


def validate_repo(root: Path, *, check_uv: bool = True) -> list[str]:
    errors: list[str] = []
    pyproject_path = root / "pyproject.toml"
    lock_path = root / "uv.lock"

    if not pyproject_path.is_file():
        return [f"missing {pyproject_path}"]
    if not lock_path.is_file():
        return [f"missing {lock_path}"]

    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))

    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    for pkg_name, url in TRACKED_REPOS:
        src = sources.get(pkg_name, {})
        if src.get("git") != url or src.get("branch") != "main":
            errors.append(
                f"[tool.uv.sources].{pkg_name} must track {url} branch='main', got {src!r}"
            )
        for forbidden in ("rev", "tag", "path"):
            if forbidden in src:
                errors.append(
                    f"[tool.uv.sources].{pkg_name} must not set {forbidden!r} "
                    "(pin commits in uv.lock only)"
                )

        locked = locked_packages_for_repo(lock, url)
        if not any(name == pkg_name for name, _, _ in locked):
            errors.append(f"uv.lock is missing {pkg_name} sourced from {url}")
            continue

        shas = {sha for _, _, sha in locked}
        if len(shas) != 1:
            desc = ", ".join(f"{name}={sha}" for name, _, sha in sorted(locked))
            errors.append(f"split Git revisions in uv.lock for {url}: {desc}")
        else:
            sha = next(iter(shas))
            if not HEX40_RE.match(sha):
                errors.append(f"uv.lock commit for {pkg_name} is not a 40-hex SHA: {sha!r}")

        for name, git_url, _ in sorted(locked):
            qs = parse_qs(urlsplit(git_url).query)
            if qs.get("branch") != ["main"] or "rev" in qs or "tag" in qs:
                errors.append(
                    f"uv.lock entry {name} must track branch=main (not a transitive rev= pin): "
                    f"{git_url!r}"
                )

    flare_locked = locked_packages_for_repo(lock, "https://github.com/NVIDIA/hyperflare-inference.git")
    flare_names = {name for name, _, _ in flare_locked}
    for required_pkg in ("ignition", "flare-heliopause"):
        if required_pkg not in flare_names:
            errors.append(
                f"uv.lock must lock {required_pkg} from NVIDIA/hyperflare-inference.git"
            )

    overrides = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    if not any(
        "nvidia-cublas>=13.6.1.10" in item and "sys_platform == 'linux'" in item
        for item in overrides
    ):
        errors.append(
            "[tool.uv].override-dependencies must include Linux-scoped nvidia-cublas>=13.6.1.10"
        )

    packages = lock.get("package", [])
    cublas_pkgs = [p for p in packages if p.get("name") == "nvidia-cublas"]
    if not cublas_pkgs:
        errors.append("uv.lock is missing nvidia-cublas")
    else:
        for pkg in cublas_pkgs:
            ver = str(pkg.get("version", ""))
            if _version_tuple(ver) < MIN_CUBLAS:
                errors.append(f"uv.lock nvidia-cublas version {ver!r} is below 13.6.1.10")

    cutlass_pkgs = [p for p in packages if p.get("name") == "nvidia-cutlass-dsl"]
    if len(cutlass_pkgs) != 1 or cutlass_pkgs[0].get("version") != EXPECTED_CUTLASS_DSL:
        found = [p.get("version") for p in cutlass_pkgs]
        errors.append(
            f"uv.lock nvidia-cutlass-dsl must resolve to {EXPECTED_CUTLASS_DSL}, found {found!r}"
        )

    if check_uv:
        proc = subprocess.run(
            ["uv", "lock", "--check", "--offline"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            errors.append(f"uv lock --check --offline failed: {detail}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--skip-uv-check", action="store_true")
    args = parser.parse_args(argv)
    errors = validate_repo(args.root, check_uv=not args.skip_uv_check)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Verified uv.lock and pyproject.toml invariants in {args.root}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
