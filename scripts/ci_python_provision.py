"""Windows CI Python bootstrap and isolated environment provisioning."""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

REQUIRED_IMPORTS = (
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic_settings",
    "ollama",
    "yaml",
    "dotenv",
    "jinja2",
    "streamlit",
    "plotly",
    "httpx",
    "aiosqlite",
)


class ProvisioningError(RuntimeError):
    """A Python installation or CI environment could not be provisioned."""


def _run_checked(
    command: Sequence[str],
    *,
    run: Callable = subprocess.run,
    cwd: Optional[Path] = None,
) -> subprocess.CompletedProcess:
    try:
        result = run(list(command), cwd=cwd, capture_output=True, text=True)
    except OSError as exc:
        raise ProvisioningError(f"Could not run {command[0]}: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ProvisioningError(
            f"Command failed with exit code {result.returncode}: {' '.join(map(str, command))}"
            + (f" ({detail})" if detail else "")
        )
    return result


def verify_python_312(executable: Path, *, run: Callable = subprocess.run) -> str:
    executable = Path(executable)
    if not executable.is_file():
        raise ProvisioningError(f"Python executable does not exist: {executable}")
    result = _run_checked([str(executable), "--version"], run=run)
    output = " ".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    if not re.search(r"(?:^|\b)Python\s+3\.12(?:\.\d+)?(?:\b|$)", output):
        raise ProvisioningError(
            f"Expected Python 3.12 at {executable}, received: {output or '<no version output>'}"
        )
    return str(executable)


def resolve_bootstrap_python(
    local_app_data: Optional[str], *, run: Callable = subprocess.run
) -> Path:
    if not local_app_data:
        raise ProvisioningError("LOCALAPPDATA is not defined for the runner account.")
    executable = Path(local_app_data) / "Programs" / "Python" / "Python312" / "python.exe"
    verify_python_312(executable, run=run)
    return executable


def select_diagnostic_interpreter(
    venv_python: Path,
    bootstrap_python: Optional[Path],
    *,
    bootstrap_verified: bool,
) -> Optional[Path]:
    """Prefer the run's venv; otherwise use only a previously verified bootstrap."""
    venv_python = Path(venv_python)
    if venv_python.is_file():
        return venv_python
    if bootstrap_verified and bootstrap_python:
        bootstrap_python = Path(bootstrap_python)
        if bootstrap_python.is_file():
            return bootstrap_python
    return None


def provision_venv(
    bootstrap_python: Path,
    venv_path: Path,
    requirements_path: Path,
    github_path: Path,
    *,
    run: Callable = subprocess.run,
) -> Path:
    bootstrap_python = Path(verify_python_312(bootstrap_python, run=run))
    venv_path = Path(venv_path)
    if venv_path.is_symlink() or venv_path.is_file():
        venv_path.unlink()
    elif venv_path.exists():
        shutil.rmtree(venv_path)

    _run_checked([str(bootstrap_python), "-m", "venv", str(venv_path)], run=run)
    venv_python = venv_path / "Scripts" / "python.exe"
    verify_python_312(venv_python, run=run)

    # Publish the venv path before pip work so later diagnostics can select it
    # even when dependency installation fails.
    github_path = Path(github_path)
    with github_path.open("a", encoding="utf-8", newline="") as stream:
        stream.write(str((venv_path / "Scripts").resolve()) + os.linesep)

    _run_checked(
        [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"], run=run
    )
    _run_checked(
        [str(venv_python), "-m", "pip", "install", "-r", str(requirements_path)],
        run=run,
    )
    imports = ", ".join(REQUIRED_IMPORTS)
    _run_checked(
        [str(venv_python), "-c", f"import {imports}"], run=run
    )
    return venv_python


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--venv", type=Path, default=Path(".ci_venv"))
    parser.add_argument("--requirements", type=Path, default=Path("requirements.txt"))
    parser.add_argument("--github-path", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        provision_venv(
            args.bootstrap, args.venv, args.requirements, args.github_path
        )
    except ProvisioningError as exc:
        print(f"[INFRASTRUCTURE ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
