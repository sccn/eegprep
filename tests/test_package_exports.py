"""Tests for the public eegprep package export surface."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import re
import subprocess
import sys
import textwrap


import eegprep
from eegprep.functions import guifunc, miscfunc, sigprocfunc, statistics
from eegprep.functions.sigprocfunc.icadefs import ICADefaults


PUBLIC_CONSTANTS = {
    "__version__",
    "EEG_OPTIONS",
    "EXTENSION_API_VERSION",
    "EXTENSION_COMPATIBILITY_POLICY",
    "EXTENSION_NAMING_PREFIX",
    "EXTENSION_TRUST_MESSAGE",
}


def test_icadefs_returns_module_specific_defaults() -> None:
    assert isinstance(eegprep.icadefs(), ICADefaults)
    assert "ICADefaults" not in eegprep.__all__


def test_public_exports_resolve_with_docstrings() -> None:
    for package in (eegprep, guifunc, miscfunc, sigprocfunc, statistics):
        for name in package.__all__:
            if (
                package is guifunc
                and name in {"EEGPrepMainWindow", "build_main_window"}
                and find_spec("PySide6") is None
            ):
                continue
            value = getattr(package, name)
            if name not in PUBLIC_CONSTANTS:
                assert (value.__doc__ or "").strip(), f"{package.__name__}.{name}"


def test_api_autosummary_covers_lazy_exports() -> None:
    api = Path(__file__).resolve().parents[1] / "docs/source/api"
    documented = set()
    for page in api.glob("*.rst"):
        for block in page.read_text(encoding="utf-8").split(".. autosummary::")[1:]:
            entries = re.split(r"(?m)^\S", block, maxsplit=1)[0]
            documented.update(re.findall(r"(?m)^   eegprep\.(\w+)$", entries))
    missing = eegprep._LAZY_EXPORTS.keys() - PUBLIC_CONSTANTS - documented
    assert not missing


def test_disp_prints_only_the_value(capsys) -> None:
    eegprep.disp("trial 3")
    assert capsys.readouterr().out == "trial 3\n"


def test_lazy_exports_stay_sorted() -> None:
    assert list(eegprep._LAZY_EXPORTS) == sorted(eegprep._LAZY_EXPORTS, key=str.lower)


def test_eegrej_export_matches_eeglab_low_level_function() -> None:
    from eegprep.functions.popfunc.eeg_eegrej import eeg_eegrej
    from eegprep.functions.popfunc.eeg_multieegplot import eeg_multieegplot
    from eegprep.functions.sigprocfunc.eegplot import eegplot as sigproc_eegplot
    from eegprep.functions.sigprocfunc.eegrej import eegrej as sigproc_eegrej
    from eegprep.functions.sigprocfunc.rmbase import rmbase as sigproc_rmbase

    assert eegprep.eegplot is sigproc_eegplot
    assert eegprep.eeg_multieegplot is eeg_multieegplot
    assert eegprep.eegrej is sigproc_eegrej
    assert eegprep.eeg_eegrej is eeg_eegrej
    assert eegprep.eegrej is not eegprep.eeg_eegrej
    assert eegprep.rmbase is sigproc_rmbase


def test_import_eegprep_is_lightweight() -> None:
    code = textwrap.dedent(
        """
        import sys
        import eegprep

        blocked = ["PySide6", "torch", "mne"]
        print(",".join(name for name in blocked if name in sys.modules))
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == ""
