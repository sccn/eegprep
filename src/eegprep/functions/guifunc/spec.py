"""Renderer-independent GUI specifications.

These dataclasses intentionally mirror EEGLAB's inputgui/supergui model at the
spec layer while keeping Python callbacks explicit and testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Defaults of supergui.m ('borders', 'spacing') and of inputgui.m ('minwidth').
BORDERS = (0.05, 0.04, 0.07, 0.06)
SPACING = (0.02, 0.01)
INPUTGUI_MINWIDTH = 200

# MATLAB geom cell: column count, row count, (column, row), (width, height).
GeomCell = tuple[float, float, tuple[float, float], tuple[float, float]]


def field_text(value: Any) -> str:
    """Render MATLAB field text as stripped, nonempty lines for a dialog."""
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        if value.ndim == 2 and value.dtype.kind in "US":
            value = ["".join(str(part) for part in row) for row in value]
        else:
            value = value.tolist()
    if isinstance(value, (list, tuple)):
        return "\n".join(text for part in value if (text := field_text(part)))
    return str(value).strip()


@dataclass(frozen=True)
class CallbackSpec:
    """Declarative callback metadata for a GUI control.

    ``submit_dialog`` accepts the dialog and records the button pressed, optionally after validation and confirmation.
    ``run_dialog_action`` calls ``params['action'](values, update)`` with the
    tagged form values on button clicks, list row changes or completed edits.
    ``update({tag: value}, {tag: enabled})`` takes 1-based list rows and an
    optional second mapping to enable or disable controls. Actions can
    refresh the form immediately or after a child window accepts changes.
    ``study_pages`` calls ``params['turn'](values, step)`` on page button clicks
    and writes the returned ``{tag: {"string", "value", "count"}}`` entries back.
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    matlab_callback: str | None = None


@dataclass(frozen=True)
class ControlSpec:
    """Single EEGLAB-like GUI control."""

    style: str
    string: str = ""
    tag: str | None = None
    value: Any = None
    callback: CallbackSpec | None = None
    tooltip: str | None = None
    enabled: bool = True
    # MATLAB uicontrol 'Visible' property: a hidden control keeps its geometry cell and its value.
    visible: bool = True
    font_weight: str | None = None
    wrap: bool = False
    # Some EEGLAB dialogs change an edit box to static text after supergui measures it.
    display_as_text: bool = False
    # MATLAB uicontrol HorizontalAlignment for edit boxes ('left' or 'center'). MATLAB centers by default.
    horizontal_alignment: str = "center"
    # False for a control whose MATLAB uilist entry does not have 'string' as its second property:
    # supergui.m then leaves the control out of the figure width (layout="supergui").
    fit_width: bool = True
    vertshift: bool = False
    vertexpand: float = 1.0


@dataclass(frozen=True)
class DialogSpec:
    """Complete EEGLAB-like dialog specification."""

    title: str
    controls: tuple[ControlSpec, ...]
    geometry: tuple[Any, ...]
    function_name: str
    eeglab_source: str
    # "supergui" places every control where EEGLAB's supergui.m and inputgui.m place it, from the same
    # geometry, geomvert, borders, spacing and minwidth (guifunc/supergui.py). It does not read ``size``,
    # ``button_size``, ``cancel_first``, ``content_margins``, ``row_spacing``, ``scrollable``,
    # ``horizontal_scroll``, ``weighted_columns``, ``fit_weighted_labels`` nor ``column_spacing``.
    # "qt" is the earlier layout, which sizes rows by their content, kept for the dialogs not moved yet.
    layout: str = "qt"
    geom: tuple[GeomCell, ...] = ()
    borders: tuple[float, float, float, float] = BORDERS
    spacing: tuple[float, float] = SPACING
    minwidth: int = INPUTGUI_MINWIDTH
    # inputgui.m 'skipline' and 'addbuttons': an empty row, then the row of Help, Cancel and Ok.
    skipline: bool = True
    addbuttons: bool = True
    # (width, height). The rows set the height: a preset height, scaled as the rows are, is only a floor
    # (never above the screen), and a height of None keeps the height the content needs. A window with a
    # text editor ignores the preset height and opens at the height of its text (qt._apply_spec_size).
    size: tuple[int, int | None] | None = None
    help_text: str | None = None
    help_label: str = "Help"
    show_help_button: bool = True
    ok_label: str = "Ok"
    cancel_label: str = "Cancel"
    button_size: tuple[int, int] | None = None
    cancel_first: bool = False
    extra_stylesheet: str | None = None
    known_differences: tuple[str, ...] = ()
    content_margins: tuple[int, int, int, int] = (42, 17, 42, 13)
    row_spacing: int = 4
    geomvert: tuple[float, ...] | None = None
    scrollable: bool = False
    horizontal_scroll: bool = True
    # Size every control by its geometry weight alone, as EEGLAB's supergui does,
    # instead of by its content.
    weighted_columns: bool = False
    # Widen a weighted_columns window beyond ``size`` when a wider font would cut a label.
    fit_weighted_labels: bool = False
    validate: Any = None
    # Explicit pixel gap, or the supergui proportion in weighted rows and 4 px otherwise.
    column_spacing: int | None = None


def controls_by_tag(spec: DialogSpec) -> dict[str, ControlSpec]:
    """Return tagged controls keyed by EEGLAB-style tag."""
    return {control.tag: control for control in spec.controls if control.tag}
