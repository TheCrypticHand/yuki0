from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_BANNED = (
    "/ag" + "ent",
    "/home/" + "ubuntu",
    "tmp-" + "26bf",
    "cursor.com/" + "agents",
)
_SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
_SCAN_SUFFIXES = {".py", ".md", ".ps1", ".sh", ".toml", ".txt", ".yml", ".yaml", "Dockerfile"}


def test_source_has_no_machine_specific_paths() -> None:
    offenders: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if path.suffix not in _SCAN_SUFFIXES and path.name not in _SCAN_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        for banned in _BANNED:
            if banned in text:
                offenders.append(f"{path.relative_to(ROOT)} contains {banned}")
    assert offenders == []


def test_setup_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(ROOT / "setup.sh")], check=True)


def test_powershell_script_avoids_pwsh7_operators() -> None:
    text = (ROOT / "setup.ps1").read_text(encoding="utf-8")
    assert "&&" not in text
    assert "||" not in text


def test_cli_help() -> None:
    modules = [
        "lmkit.hardware",
        "from_scratch.train",
        "from_scratch.generate",
        "open_base.abliterate",
        "open_base.qlora",
        "open_base.chat",
    ]
    for module in modules:
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "usage" in result.stdout.lower()
