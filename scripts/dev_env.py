# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Local environment helper for locked sync, multi-worktree linking, inspection, and safe upgrades."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BUILD_ENV = {"BUILD_NVEP": "0", "FLASHINFER_BUILD_NO_PIP": "1"}


def _env() -> dict[str, str]:
    return dict(os.environ, **BUILD_ENV)


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, env=_env(), check=True)


def _venv_python() -> Path:
    return ROOT / ".venv" / "bin" / "python"


def _cmd_sync() -> None:
    _run(["uv", "sync", "--locked", "--extra", "test"])


def _cmd_link(
    *,
    flashinfer: Path | None,
    flare: Path | None,
    qualification: bool,
    skip_sync: bool,
) -> None:
    if not skip_sync:
        _cmd_sync()
    py = str(_venv_python())
    if flashinfer is not None:
        target = flashinfer.resolve()
        if not (target / "pyproject.toml").is_file():
            raise FileNotFoundError(f"FlashInfer checkout missing pyproject.toml: {target}")
        _run(["uv", "pip", "install", "--python", py, "--no-deps", "-e", str(target)])
    if flare is not None:
        target = flare.resolve()
        heliopause = target / "heliopause"
        if not (target / "pyproject.toml").is_file() or not (heliopause / "pyproject.toml").is_file():
            raise FileNotFoundError(f"Flare checkout missing pyproject.toml or heliopause/: {target}")
        hp_cmd = ["uv", "pip", "install", "--python", py, "--no-deps", "--reinstall"]
        if qualification:
            hp_cmd.extend(["--config-settings", "build-args=--features=qualification"])
        hp_cmd.append(str(heliopause))
        _run(hp_cmd)
        _run(["uv", "pip", "install", "--python", py, "--no-deps", "-e", str(target)])
    _cmd_status()


def _cmd_upgrade(*, flashinfer: bool, flare: bool, sync_after: bool) -> None:
    if not flashinfer and not flare:
        flashinfer = True
        flare = True
    cmd = ["uv", "lock"]
    if flashinfer:
        cmd.extend(["--upgrade-package", "flashinfer-python"])
    if flare:
        # Always upgrade ignition and flare-heliopause together so uv advances their shared SHA.
        cmd.extend(["--upgrade-package", "ignition", "--upgrade-package", "flare-heliopause"])
    _run(cmd)
    _run([sys.executable, str(ROOT / "tools" / "check_lockfile.py")])
    if sync_after:
        _cmd_sync()


def _git_summary(path: Path) -> str:
    try:
        inside = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if inside != "true":
            return ""
        head = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return f" [{branch}@{head}{'*' if dirty else ''}]"
    except subprocess.CalledProcessError:
        return ""


def _cmd_status() -> None:
    py = _venv_python()
    if not py.is_file():
        print("No .venv found; run `python3 scripts/dev_env.py sync`.")
        return
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked: dict[str, str] = {}
    for pkg in lock.get("package", []):
        name = pkg.get("name")
        if name in ("ignition", "flare-heliopause", "flashinfer-python"):
            git_url = pkg.get("source", {}).get("git", "")
            if "#" in git_url:
                locked[name] = git_url.rsplit("#", 1)[1][:12]
    probe = (
        "import importlib.metadata as m, json\n"
        "for name in ('hyperflare-recipes', 'ignition', 'flare-heliopause', 'flashinfer-python'):\n"
        "  try:\n"
        "    d = m.distribution(name)\n"
        "    raw = d.read_text('direct_url.json')\n"
        "    print(json.dumps({'name': name, 'version': d.version, 'direct_url': json.loads(raw) if raw else None}))\n"
        "  except m.PackageNotFoundError:\n"
        "    print(json.dumps({'name': name, 'missing': True}))\n"
    )
    out = subprocess.check_output([str(py), "-c", probe], cwd=ROOT, text=True)
    for line in out.splitlines():
        info = json.loads(line)
        name = info["name"]
        if info.get("missing"):
            print(f"{name:22s} MISSING")
            continue
        du = info.get("direct_url") or {}
        url = du.get("url", "")
        if "vcs_info" in du:
            commit = du["vcs_info"].get("commit_id", "")[:12]
            lock_sha = locked.get(name, "")
            match = "matches uv.lock" if lock_sha and commit == lock_sha else f"lock={lock_sha}"
            print(f"{name:22s} git      {commit} ({match})")
        elif "dir_info" in du:
            mode = "editable" if du["dir_info"].get("editable") else "local"
            local_path = Path(url.removeprefix("file://")) if url.startswith("file://") else None
            git_info = _git_summary(local_path) if local_path and local_path.exists() else ""
            print(f"{name:22s} {mode:8s} {url}{git_info}")
        else:
            print(f"{name:22s} wheel    {info.get('version')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("sync", help="Restore exact locked .venv from uv.lock")

    p_link = sub.add_parser(
        "link", help="Overlay editable sibling checkouts/worktrees on top of locked .venv"
    )
    p_link.add_argument("--flashinfer", type=Path, default=None)
    p_link.add_argument("--flare", type=Path, default=None)
    p_link.add_argument("--qualification", action="store_true")
    p_link.add_argument("--no-sync", action="store_true")

    sub.add_parser("status", help="Inspect installed package origins vs uv.lock")

    p_up = sub.add_parser("upgrade", help="Advance tracked Git pins in uv.lock and validate")
    p_up.add_argument("--flashinfer", action="store_true")
    p_up.add_argument("--flare", action="store_true")
    p_up.add_argument("--no-sync", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "sync":
            _cmd_sync()
        elif args.command == "link":
            _cmd_link(
                flashinfer=args.flashinfer,
                flare=args.flare,
                qualification=args.qualification,
                skip_sync=args.no_sync,
            )
        elif args.command == "status":
            _cmd_status()
        elif args.command == "upgrade":
            _cmd_upgrade(
                flashinfer=args.flashinfer,
                flare=args.flare,
                sync_after=not args.no_sync,
            )
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"dev_env failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
