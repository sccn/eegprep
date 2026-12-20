"""Draw one recorded dialog geometry with EEGPrep's ``inputgui`` and ``supergui``, with no data.

The Python counterpart of ``matlab/draw_geometry.m``: it reads the same JSON case (the geometry and the
uicontrol list that an EEGLAB pop function passes to ``inputgui``), draws the dialog, and writes the window
as ``<outprefix>.png`` and the pixel position of every control as ``<outprefix>.json``.

    python tools/gui_geometry/draw_geometry.py tools/gui_geometry/cases/pop_reref.json out/pop_reref
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PySide6 import QtWidgets

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec

_LIST_STYLES = {"popupmenu", "listbox"}
_WIDGET_STYLES = {
    QtWidgets.QLabel: "text",
    QtWidgets.QLineEdit: "edit",
    QtWidgets.QPushButton: "pushbutton",
    QtWidgets.QCheckBox: "checkbox",
    QtWidgets.QComboBox: "popupmenu",
    QtWidgets.QListWidget: "listbox",
}


def control_spec(entry: list[Any]) -> ControlSpec:
    """Convert one MATLAB ``uilist`` entry, a flat list of property names and values."""
    properties = {str(entry[index]).lower(): entry[index + 1] for index in range(0, len(entry), 2)}
    if not entry:
        return ControlSpec("spacer")
    style = properties["style"].lower()
    # MATLAB accepts a style shortened to its first letters: pop_importpres.m writes 'list' for a list box
    style = next((name for name in _WIDGET_STYLES.values() if name.startswith(style)), style)
    string = properties.get("string", "")
    if isinstance(string, list):
        string = ("|" if style in _LIST_STYLES else "\n").join(string)
    value = properties.get("value")
    if style == "edit":
        string, value = "", string
    return ControlSpec(
        style,
        string=string,
        tag=properties.get("tag") or None,
        value=None if value == [] else value,
        enabled=properties.get("enable", "on") == "on",
        visible=properties.get("visible", "on") == "on",
        font_weight=properties.get("fontweight"),
        tooltip=properties.get("tooltipstring") or properties.get("tooltip") or None,
        horizontal_alignment=properties.get("horizontalalignment", "center"),
        fit_width=len(entry) > 2 and str(entry[2]).lower() == "string",
    )


def dialog_spec(record: dict[str, Any], layout: str = "supergui") -> DialogSpec:
    """Return the dialog specification of a case recorded by ``matlab/record_geometry.m``."""
    return DialogSpec(
        title=record["title"],
        function_name=record["name"],
        eeglab_source=record["source"],
        layout=layout,
        geometry=tuple(tuple(row) if isinstance(row, list) else (row,) for row in record["geometry"]),
        geomvert=tuple(record["geomvert"]) or None,
        controls=tuple(control_spec(entry) for entry in record["uilist"]),
        help_text=f"pophelp('{record['name']}')" if record["helpcom"] else None,
    )


def control_positions(dialog: Any) -> list[dict[str, Any]]:
    """Style, text and pixel rectangle (from the top left of the window) of every visible control."""
    controls = []
    layout = dialog.layout()
    if layout.count() and layout.itemAt(0).widget() is not None and layout.itemAt(0).layout() is None:
        widgets = [layout.itemAt(index).widget() for index in range(layout.count())]
    else:
        widgets = dialog.findChildren(QtWidgets.QWidget)
    for widget in widgets:
        style = next((name for kind, name in _WIDGET_STYLES.items() if isinstance(widget, kind)), None)
        if style is None or not widget.isVisibleTo(dialog) or widget.window() is not dialog:
            continue
        if isinstance(widget, QtWidgets.QComboBox):
            text = widget.currentText()
        elif isinstance(widget, QtWidgets.QListWidget):
            text = "|".join(widget.item(row).text() for row in range(widget.count()))
        else:
            text = widget.text()
        corner = widget.mapTo(dialog, widget.rect().topLeft())
        controls.append(
            {
                "style": style,
                "string": text,
                "tag": widget.objectName(),
                "rect": [corner.x(), corner.y(), widget.width(), widget.height()],
            }
        )
    return controls


def draw(casefile: Path, outprefix: Path, layout: str = "supergui") -> None:
    """Draw one case and write its image and control positions."""
    record = json.loads(casefile.read_text())
    app, dialog, _widgets = inputgui(dialog_spec(record, layout), mode="plot")
    app.processEvents()
    outprefix.parent.mkdir(parents=True, exist_ok=True)
    # not with_suffix: the name of a variant has a dot (pop_rmbase.continuous)
    dialog.grab().save(f"{outprefix}.png")
    result = {
        "name": record["name"],
        "figure": {"width": dialog.width(), "height": dialog.height()},
        "font": QtWidgets.QLabel.fontInfo(dialog.findChild(QtWidgets.QPushButton)).family(),
        "controls": control_positions(dialog),
    }
    Path(f"{outprefix}.json").write_text(json.dumps(result, indent=2) + "\n")
    dialog.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw one recorded dialog geometry with EEGPrep's inputgui and supergui."
    )
    parser.add_argument("casefile", type=Path)
    parser.add_argument("outprefix", type=Path)
    parser.add_argument("--layout", default="supergui", choices=("supergui", "qt"))
    args = parser.parse_args()
    draw(args.casefile, args.outprefix, args.layout)


if __name__ == "__main__":
    main()
