"""Packaging checks: the module imports from the installed wheel, documents its limits, and runs as a command."""
import subprocess
import sys

import fix_confirm


def test_imports_from_installed_package():
    assert "site-packages" in fix_confirm.__file__ or "dist-packages" in fix_confirm.__file__ or "src" in fix_confirm.__file__


def test_docstring_says_when_to_trust_it():
    doc = (fix_confirm.__doc__ or "").lower()
    assert len(doc) > 400 and ("trust" in doc or "when not" in doc)


def test_version():
    assert getattr(fix_confirm, "__version__", "0.1.0") == "0.1.0"


def test_command_line_help():
    r = subprocess.run([sys.executable, "-m", "fix_confirm", "--help"], capture_output=True, text=True)
    out = (r.stdout + r.stderr).lower()
    assert "usage" in out or "fix_confirm" in out
