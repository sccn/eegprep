"""EEGLAB-style ``pop_zapline_plus`` wrapper."""

from __future__ import annotations

import logging
from typing import Any

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.miscfunc.value_parsing import parse_key_value_args
from eegprep.plugins.firfilt._pop_common import bool_value, history_command, vector_or_none

from .zapline_plus import zapline_plus

logger = logging.getLogger(__name__)

# MATLAB option names; EEGLAB parses them case-insensitively.
OPTION_NAMES = (
    "noisefreqs",
    "fixedNremove",
    "minfreq",
    "maxfreq",
    "detectionWinsize",
    "coarseFreqDetectPowerDiff",
    "coarseFreqDetectLowerPowerDiff",
    "searchIndividualNoise",
    "freqDetectMultFine",
    "maxProportionAboveUpper",
    "maxProportionBelowLower",
    "adaptiveNremove",
    "noiseCompDetectSigma",
    "adaptiveSigma",
    "minsigma",
    "maxsigma",
    "chunkLength",
    "winSizeCompleteSpectrum",
    "detailedFreqBoundsUpper",
    "detailedFreqBoundsLower",
    "nkeep",
    "segmentLength",
    "minChunkLength",
    "prominenceQuantile",
    "saveSpectra",
    "extra_pass_db",  # EEGPrep extension, not a MATLAB option
)
# Figure options of the MATLAB plugin; accepted for history compatibility, no figure is drawn.
PLOT_OPTION_NAMES = ("plotResults", "figBase", "figPos", "overwritePlot")
_CANONICAL = {name.lower(): name for name in OPTION_NAMES + PLOT_OPTION_NAMES}
# Chunk length that makes one chunk of any recording, as the MATLAB dialog sets it.
SINGLE_CHUNK_LENGTH = 1e9


def pop_zapline_plus(
    EEG: Any,
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
):
    """Remove line noise with Zapline-plus.

    The report is stored in ``EEG['etc']['zapline']``; see :func:`eegprep.zapline_plus`.

    Args:
        EEG: Continuous EEG dataset, or a list of datasets to process with the same options.
        *args: Zapline-plus options as EEGLAB key/value pairs with the MATLAB
            names (case-insensitive), for example ``'noisefreqs', 'line'``.
        gui: Show the dialog when true, skip it when false. ``None`` shows it
            only when no options are given.
        renderer: Dialog renderer passed to ``inputgui``; ``None`` uses the
            default Qt renderer.
        return_com: Return ``(EEG, command)`` with the EEGLAB history command when true.
        **kwargs: The same options as Python keywords.

    Returns:
        The cleaned dataset (or list of datasets), or ``(EEG, command)`` when
        ``return_com`` is true. A canceled dialog returns the input and an empty command.
    """
    if EEG is None:
        raise ValueError("Cannot process empty dataset")
    options = _canonical_options(parse_key_value_args(args, kwargs, lowercase_keys=False))
    if gui is None:
        gui = not options
    if gui:
        result = _run_gui(renderer=renderer)
        if result is None:
            return (EEG, "") if return_com else EEG
        options.update(result)
    if isinstance(EEG, list):
        output = [pop_zapline_plus(item, gui=False, **options) for item in EEG]
        command = history_command("pop_zapline_plus", options)
        return (output, command) if return_com else output

    run_options = {key: value for key, value in options.items() if key not in PLOT_OPTION_NAMES}
    if bool_value(options.get("plotResults")):
        logger.info("pop_zapline_plus(): result figures are not drawn in EEGPrep; see EEG['etc']['zapline'].")
    EEG, _ = zapline_plus(EEG, **run_options)
    command = history_command("pop_zapline_plus", options)
    return (EEG, command) if return_com else EEG


def _canonical_options(options: dict[str, Any]) -> dict[str, Any]:
    canonical = {}
    for key, value in options.items():
        name = _CANONICAL.get(str(key).lower())
        if name is None:
            raise ValueError(f"pop_zapline_plus(): unknown option {key!r}")
        canonical[name] = value
    return canonical


def pop_zapline_plus_dialog_spec() -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_zapline_plus``."""
    return DialogSpec(
        title="Process data with Zapline-plus",
        function_name="pop_zapline_plus",
        eeglab_source="plugins/zapline-plus/pop_zapline_plus.m",
        geometry=((2, 0.5), (2, 0.5), (1,), (1,), (2, 0.5), (1,)),
        geomvert=(1, 1, 1, 1, 1, 1),
        layout="supergui",
        help_text="pophelp('pop_zapline_plus')",
        controls=(
            ControlSpec(
                "text",
                'Enter line noise frequency ("line" searches for 50/60 Hz line noise, empty is auto detection 17-99 Hz):',
            ),
            ControlSpec("edit", tag="freq", value="line"),
            ControlSpec("text", "Enter auto noise detector threshold (lower detects more, recommended 3 to 10):"),
            ControlSpec("edit", tag="detectorthreshold", value="4"),
            ControlSpec("checkbox", "Divide data in chunks", tag="chunks", value=True),
            ControlSpec(
                "checkbox",
                "Automatically detect the number of noise components",
                tag="autodetect",
                value=True,
                # MATLAB cb_auto: the count is disabled while checked, and set to '' or '3' (below).
                callback=CallbackSpec(
                    "toggle_enabled",
                    params={"source": "autodetect", "targets": ("comptext", "comp"), "invert": True},
                ),
            ),
            ControlSpec("text", "Or enter the number of components:", tag="comptext", enabled=False),
            ControlSpec(
                "edit",
                tag="comp",
                value="",
                enabled=False,
                callback=CallbackSpec(
                    "toggle_checked_text", {"source": "autodetect", "target": "comp", "checked": "", "unchecked": "3"}
                ),
            ),
            ControlSpec("checkbox", "Plot results", tag="plot", value=True),
        ),
    )


def _run_gui(*, renderer: Any | None = None) -> dict[str, Any] | None:
    result = inputgui(pop_zapline_plus_dialog_spec(), renderer=renderer)
    if result is None:
        return None
    return dialog_options(result)


def dialog_options(result: dict[str, Any]) -> dict[str, Any]:
    """Translate dialog values into options, as the MATLAB ``pop_zapline_plus`` does."""
    freq = str(result.get("freq", "")).strip()
    # An empty field is kept as [] (automatic detection), so the history shows 'noisefreqs', [] as in MATLAB.
    options: dict[str, Any] = {"noisefreqs": "line" if freq == "line" else vector_or_none(freq) or []}
    threshold = vector_or_none(result.get("detectorthreshold"))
    if threshold:
        options["coarseFreqDetectPowerDiff"] = threshold[0]
    options["chunkLength"] = 0 if bool_value(result.get("chunks")) else SINGLE_CHUNK_LENGTH
    if bool_value(result.get("autodetect")):
        options.update(adaptiveNremove=1, fixedNremove=1)
    else:
        comp = vector_or_none(result.get("comp"))
        if not comp:
            raise ValueError("Enter the number of components to remove")
        options.update(adaptiveNremove=0, fixedNremove=int(comp[0]))
    if not bool_value(result.get("plot")):
        options["plotResults"] = 0
    return options
