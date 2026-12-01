"""EEGLAB-style pop_firwsord wrapper."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.plugins.firfilt._filtering import WINDOW_TYPES
from eegprep.plugins.firfilt._pop_common import numeric_or_none, value_history_command
from eegprep.plugins.firfilt.firwsord import WINDOW_DEVIATIONS, firwsord


def pop_firwsord(
    wtype: Any = None,
    fs: Any = None,
    df: Any = None,
    dev: Any = None,
    *,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_dev: bool = False,
    return_com: bool = False,
):
    """Estimate a windowed-sinc FIR order."""
    wtype = str(wtype or "hamming").lower()
    fs = numeric_or_none(fs)
    fs = 2 if fs is None else fs
    df = numeric_or_none(df)
    dev = numeric_or_none(dev)
    if gui is None:
        gui = df is None or (wtype == "kaiser" and dev is None)
    if gui:
        result = inputgui(pop_firwsord_dialog_spec(wtype, fs, df, dev), renderer=renderer)
        if result is None:
            empty = (None, None) if return_dev else None
            return (empty, "") if return_com else empty
        fs = result.get("fs")
        wtype = WINDOW_TYPES[int(result.get("wtype", 3)) - 1]
        df = result.get("df")
        dev = result.get("dev")
    if fs is None or str(fs).strip() == "":
        fs = 2
    parsed_df = numeric_or_none(df)
    if parsed_df is None:
        raise ValueError("Not enough input arguments.")
    parsed_fs = float(fs)
    parsed_wtype = str(wtype).lower()
    parsed_dev = numeric_or_none(dev)
    order, out_dev = firwsord(parsed_wtype, parsed_fs, parsed_df, parsed_dev)
    output = (int(order), out_dev) if return_dev else int(order)
    values = [parsed_wtype, parsed_fs, parsed_df] + ([] if parsed_dev is None else [parsed_dev])
    command = value_history_command("pop_firwsord", values, assignment="m")
    return (output, command) if return_com else output


def pop_firwsord_dialog_spec(
    wtype: str = "hamming", fs: float = 2, df: float | None = None, dev: float | None = None
) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_firwsord``."""
    index = WINDOW_TYPES.index(wtype)
    if dev is None and wtype != "kaiser":
        dev = WINDOW_DEVIATIONS[index]
    ripple_values = tuple(f"{value:g}" for value in WINDOW_DEVIATIONS) + ("" if dev is None else f"{dev:g}",)
    return DialogSpec(
        title="Estimate filter order -- pop_firwsord()",
        function_name="pop_firwsord",
        eeglab_source="plugins/firfilt/pop_firwsord.m",
        geometry=((1, 1), (1, 1), (1, 1), (1, 1)),
        geomvert=(1, 1, 1, 1),
        layout="supergui",
        help_text="pophelp('pop_firwsord')",
        controls=(
            ControlSpec("text", "Sampling frequency:"),
            ControlSpec("edit", tag="fs", value=f"{fs:g}"),
            ControlSpec("text", "Window type:"),
            ControlSpec(
                "popupmenu",
                "|".join(WINDOW_TYPES),
                tag="wtype",
                value=index + 1,
                callback=CallbackSpec(
                    "toggle_index_enabled",
                    params={
                        "source": "wtype",
                        "enabled_index": 5,
                        "targets": ("dev", "dev_label"),
                    },
                ),
            ),
            ControlSpec("text", "Transition bandwidth (Hz):"),
            ControlSpec("edit", tag="df", value="" if df is None else f"{df:g}"),
            ControlSpec("text", "Max passband deviation/ripple:", tag="dev_label"),
            ControlSpec(
                "edit",
                tag="dev",
                value="",
                callback=CallbackSpec(
                    "choice_text",
                    params={
                        "source": "wtype",
                        "target": "dev",
                        "texts": ripple_values,
                        "initialize": True,
                    },
                ),
            ),
        ),
    )
