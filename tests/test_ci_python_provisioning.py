import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from scripts.ci_python_provision import (
    ProvisioningError,
    REQUIRED_IMPORTS,
    provision_venv,
    resolve_bootstrap_python,
    select_diagnostic_interpreter,
    verify_python_312,
)


class TestCIPythonProvisioning(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.local_app_data = self.root / "LocalAppData"
        self.bootstrap = (
            self.local_app_data / "Programs" / "Python" / "Python312" / "python.exe"
        )
        self.bootstrap.parent.mkdir(parents=True)
        self.bootstrap.write_bytes(b"fake executable placeholder")
        self.venv = self.root / ".ci_venv"
        self.requirements = self.root / "requirements.txt"
        self.requirements.write_text("ollama\n", encoding="utf-8")
        self.github_path = self.root / "GITHUB_PATH"
        self.github_path.write_text("", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def completed(command, code=0, out="", err=""):
        return subprocess.CompletedProcess(command, code, out, err)

    def fake_runner(self, *, version="Python 3.12.3", fail_requirements=False, on_call=None):
        calls = []
        def run(command, **kwargs):
            calls.append(list(command))
            if on_call:
                on_call(list(command))
            if command[-1:] == ["--version"]:
                return self.completed(command, out=version + "\n")
            if command[1:3] == ["-m", "venv"]:
                target = Path(command[3])
                python = target / "Scripts" / "python.exe"
                python.parent.mkdir(parents=True, exist_ok=True)
                python.write_bytes(b"fake venv python")
            if fail_requirements and "-r" in command:
                return self.completed(command, code=1, err="simulated pip failure")
            return self.completed(command)
        return calls, run

    def test_missing_bootstrap_executable_fails(self):
        self.bootstrap.unlink()
        with self.assertRaisesRegex(ProvisioningError, "does not exist"):
            resolve_bootstrap_python(str(self.local_app_data), run=Mock())

    def test_incorrect_python_version_fails(self):
        runner = lambda command, **kwargs: self.completed(command, out="Python 3.11.9\n")
        with self.assertRaisesRegex(ProvisioningError, "Expected Python 3.12"):
            resolve_bootstrap_python(str(self.local_app_data), run=runner)

    def test_successful_python_312_bootstrap(self):
        calls, runner = self.fake_runner(version="Python 3.12.3")
        resolved = resolve_bootstrap_python(str(self.local_app_data), run=runner)
        self.assertEqual(resolved, self.bootstrap)
        self.assertEqual(calls, [[str(self.bootstrap), "--version"]])
        self.assertEqual(verify_python_312(self.bootstrap, run=runner), str(self.bootstrap))

    def test_venv_is_created_fresh_and_stale_contents_are_removed(self):
        self.venv.mkdir()
        (self.venv / "stale-package.marker").write_text("old", encoding="utf-8")
        calls, runner = self.fake_runner()
        venv_python = provision_venv(
            self.bootstrap, self.venv, self.requirements, self.github_path, run=runner
        )
        self.assertTrue(venv_python.is_file())
        self.assertFalse((self.venv / "stale-package.marker").exists())
        self.assertEqual(calls[1][1:3], ["-m", "venv"])

    def test_stale_venv_removed_before_new_venv_command(self):
        self.venv.mkdir()
        marker = self.venv / "old-package"
        marker.write_text("stale", encoding="utf-8")
        observed = []
        calls, runner = self.fake_runner(on_call=lambda cmd: observed.append(marker.exists()))
        provision_venv(self.bootstrap, self.venv, self.requirements, self.github_path, run=runner)
        self.assertFalse(observed[1])

    def test_github_path_is_written_before_dependency_installation(self):
        def observe(command):
            if "pip" in command and "install" in command:
                path_entries = self.github_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(path_entries, [str((self.venv / "Scripts").resolve())])
        calls, runner = self.fake_runner(on_call=observe)
        provision_venv(self.bootstrap, self.venv, self.requirements, self.github_path, run=runner)
        self.assertTrue(any("-r" in cmd for cmd in calls))

    def test_import_verification_runs_after_requirements_install(self):
        calls, runner = self.fake_runner()
        provision_venv(self.bootstrap, self.venv, self.requirements, self.github_path, run=runner)
        requirements_index = next(i for i, cmd in enumerate(calls) if "-r" in cmd)
        import_index = next(i for i, cmd in enumerate(calls) if "-c" in cmd)
        self.assertGreater(import_index, requirements_index)
        import_statement = calls[import_index][-1]
        for package in REQUIRED_IMPORTS:
            self.assertIn(package, import_statement)

    def test_dependency_free_diagnostic_summary_cli(self):
        import os
        import sys
        import subprocess
        summary_file = self.root / "step-summary.md"
        code = r"""
import builtins, runpy, sys
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "app" or name.startswith("app.") or name == "ollama":
        raise AssertionError("project dependency imported: " + name)
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
sys.argv = ["ci_workflow_diagnostics.py", "summary"]
runpy.run_module("scripts.ci_workflow_diagnostics", run_name="__main__")
"""
        env = dict(os.environ)
        env.update({
            "PYTHONPATH": str(Path.cwd()),
            "GITHUB_STEP_SUMMARY": str(summary_file),
            "CANDIDATE_JSON": str(self.root / "no-candidate.json"),
            "REGRESSION_JSON": str(self.root / "no-regression.json"),
            "PREFLIGHT_OUTCOME": "failure",
            "HEALTH_OUTCOME": "",
            "EVAL_EXIT": "",
            "POST_OUTCOME": "",
            "GATE_EXIT": "",
        })
        result = subprocess.run(
            [sys.executable, "-S", "-c", code], cwd=Path.cwd(), env=env,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("INFRASTRUCTURE_OR_COMPATIBILITY_ERROR", summary_file.read_text(encoding="utf-8"))

    def test_dependency_install_failure_is_infrastructure_error(self):
        calls, runner = self.fake_runner(fail_requirements=True)
        with self.assertRaisesRegex(ProvisioningError, "simulated pip failure"):
            provision_venv(self.bootstrap, self.venv, self.requirements, self.github_path, run=runner)
        self.assertTrue(self.github_path.read_text(encoding="utf-8").strip())
        self.assertFalse(any("-c" in cmd for cmd in calls))

    def test_provisioning_failure_maps_to_infrastructure_exit_two(self):
        from unittest.mock import patch
        with patch("scripts.ci_python_provision.provision_venv", side_effect=ProvisioningError("failure")):
            self.assertEqual(
                __import__("scripts.ci_python_provision", fromlist=["main"]).main(
                    ["--bootstrap", str(self.bootstrap), "--github-path", str(self.github_path)]
                ),
                2,
            )

    def test_diagnostic_falls_back_to_verified_bootstrap_without_venv(self):
        selected = select_diagnostic_interpreter(
            self.venv / "Scripts" / "python.exe", self.bootstrap, bootstrap_verified=True
        )
        self.assertEqual(selected, self.bootstrap)

    def test_diagnostic_prefers_venv_when_available(self):
        venv_python = self.venv / "Scripts" / "python.exe"
        venv_python.parent.mkdir(parents=True)
        venv_python.write_bytes(b"venv")
        selected = select_diagnostic_interpreter(
            venv_python, self.bootstrap, bootstrap_verified=True
        )
        self.assertEqual(selected, venv_python)

    def test_unverified_bootstrap_is_never_selected(self):
        selected = select_diagnostic_interpreter(
            self.venv / "Scripts" / "python.exe", self.bootstrap, bootstrap_verified=False
        )
        self.assertIsNone(selected)

    def test_exit_code_semantics_remain_zero_one_and_two(self):
        from scripts.ci_workflow_checks import resolve_workflow_exit_code
        self.assertEqual(resolve_workflow_exit_code(True, True, 0, True, 0)["exit_code"], 0)
        self.assertEqual(resolve_workflow_exit_code(True, True, 0, True, 1)["exit_code"], 1)
        self.assertEqual(resolve_workflow_exit_code(False, False, None, False, None)["exit_code"], 2)

    def test_required_dependency_import_list_matches_requirements(self):
        expected = {
            "fastapi", "uvicorn", "pydantic", "pydantic_settings", "ollama", "yaml",
            "dotenv", "jinja2", "streamlit", "plotly", "httpx", "aiosqlite",
        }
        self.assertEqual(set(REQUIRED_IMPORTS), expected)


if __name__ == "__main__":
    unittest.main()
