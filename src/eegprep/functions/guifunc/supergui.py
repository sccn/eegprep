"""Port of the geometry of EEGLAB's ``supergui.m`` and ``inputgui.m``.

:func:`supergui_layout` takes the parameters EEGLAB's ``supergui`` takes (``geomhoriz``, ``geomvert``,
``borders``, ``spacing``, ``minwidth``) and returns the figure size and the position of every control in
pixels, computed the way MATLAB computes them. It knows nothing about Qt: the renderer supplies the text
extent of each control and places the widgets (``guifunc/qt.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import sys
from typing import Any

from .spec import BORDERS, INPUTGUI_MINWIDTH, SPACING, DialogSpec, GeomCell

# Size in pixels of the MATLAB figure that supergui.m fills before it rescales it.
FIGURE_SIZE = (560, 420)
# supergui.m scales the figure height by 0.9, by 1.5 more on a Mac and by 1.08 more on Windows.
HEIGHT_FACTOR = {"linux": 0.9, "darwin": 0.9 * 1.5, "win32": 0.9 * 1.08}
# adjustbuttons of inputgui.m: pixels between two buttons, around the row, and around a button label.
BUTTON_GAP = 8
BUTTON_MARGIN = 10
BUTTON_MINWIDTH = 80
BUTTON_LABEL_PADDING = 20
# Styles supergui.m leaves out of the figure width and of the figure height.
_NO_WIDTH_STYLES = {"edit", "pushbutton", "textarea"}
_NO_HEIGHT_STYLES = {"listbox", "popupmenu", "textarea"}


@dataclass(frozen=True)
class SuperguiControl:
    """What ``supergui.m`` reads from one ``uilist`` entry to place it.

    ``style`` is ``None`` for an empty entry (``{}``). ``extent`` is the width and height in pixels of the
    text of the control (MATLAB's ``Extent``). ``fit_width`` is False for an entry whose second property is
    not ``'string'``: supergui.m then leaves the control out of the figure width.
    """

    style: str | None
    extent: tuple[float, float] = (0.0, 0.0)
    fit_width: bool = True
    vertshift: bool = False
    vertexpand: float = 1.0


def button_text(text: str) -> str:
    """Label of a pushbutton as supergui.m shows it: a capital first letter, the rest in lower case.

    supergui.m lines 387-394 rewrite a label whose first letter is not upper case, or whose second letter
    is not lower case (``STATS`` excepted); MATLAB's ``&&`` binds tighter than its ``||``. MATLAB reads a
    label with line breaks back as a char matrix, one row per line, and indexes it column first, so its
    second letter is the first letter of the second line.
    """
    lines = text.split("\n")
    second = lines[1][:1] if len(lines) > 1 else text[1:2]
    if len(text) > 1 and (text[0].upper() != text[0] or (second.lower() != second and text.upper() != "STATS")):
        text = text.lower()
        return text[0].upper() + text[1:]
    return text


@dataclass(frozen=True)
class SuperguiLayout:
    """Figure size and control rectangles in pixels, origin at the top left of the figure."""

    width: float
    height: float
    rects: tuple[tuple[float, float, float, float] | None, ...]


def geomhoriz_to_geom(
    geomhoriz: Sequence[Sequence[float]], geomvert: Sequence[float] | None = None
) -> list[tuple[int, float, tuple[float, float], tuple[float, float]]]:
    """Convert rows of relative widths to ``{ncols nrows [x y] [width height]}`` cells, as supergui.m does."""
    geomvert = [1.0] * len(geomhoriz) if not geomvert else list(geomvert)
    sumvert = float(sum(geomvert))
    geom = []
    incy = 0.0
    for row, height in zip(geomhoriz, geomvert, strict=True):
        ratio = len(row) / sum(row)
        incx = 0.0
        for weight in row:
            geom.append((len(row), sumvert, (incx, incy), (weight * ratio, height)))
            incx += weight * ratio
        incy += height
    return geom


def getcoord(
    geom1: float,
    geom2: float,
    coord1: tuple[float, float],
    sz: tuple[float, float],
    borders: Sequence[float],
    spacing: Sequence[float],
) -> tuple[float, float, float, float]:
    """Normalized ``[posx posy width height]`` of a cell, origin at the bottom left (getcoord of supergui.m)."""
    left, right = borders[0] - spacing[0], borders[1] - spacing[0]
    top, bottom = borders[2] - spacing[1], borders[3] - spacing[1]
    posx2 = (coord1[0] + sz[0]) / geom1
    posy = coord1[1] / geom2
    posy2 = (coord1[1] + sz[1]) / geom2
    posx = coord1[0] / geom1 + spacing[0] / 2
    width = max(posx2 - posx - spacing[0], 0.001)
    height = max(posy2 - posy - spacing[1], 0.001)
    posy = max(0.0, 1 - posy2) + spacing[1] / 2
    return (
        posx * (1 - left - right) + left,
        posy * (1 - top - bottom) + bottom,
        width * (1 - left - right),
        height * (1 - top - bottom),
    )


def supergui_layout(
    geomhoriz: Sequence[Sequence[float]],
    controls: Sequence[SuperguiControl],
    *,
    geomvert: Sequence[float] | None = None,
    geom: Sequence[GeomCell] = (),
    borders: Sequence[float] = BORDERS,
    spacing: Sequence[float] = SPACING,
    minwidth: float = INPUTGUI_MINWIDTH,
    adjust_button_width: bool = False,
    buttons: Sequence[tuple[int, bool]] = (),
    platform: str = sys.platform,
) -> SuperguiLayout:
    """Place the controls of a dialog as EEGLAB's ``supergui`` and ``inputgui`` do.

    Args:
        geomhoriz: Relative widths of the controls of each row, as MATLAB's ``'geomhoriz'``.
        controls: One entry per geometry cell, in row order.
        geomvert: Relative height of each row, all 1 by default.
        geom: Explicit cells from MATLAB’s geom option, including controls spanning several rows.
        borders: ``[left right top bottom]`` borders in normalized units.
        spacing: ``[horizontal vertical]`` spacing in normalized units.
        minwidth: Smallest figure width in pixels.
        adjust_button_width: Include pushbutton widths when scaling the figure width (``'adjustbuttonwidth', 'on'``).
        buttons: ``(index, align_left)`` of the Help, Cancel and Ok buttons that ``inputgui`` adds, in row
            order. They get the width of their label, at least 80 pixels, and the figure widens to hold them.
        platform: ``sys.platform`` value that selects the height factor of supergui.m.

    Returns:
        The figure size and one rectangle ``(x, y, width, height)`` per control, in pixels from the top
        left, or ``None`` for an empty entry.
    """
    if not geom:
        geom = geomhoriz_to_geom(geomhoriz, geomvert)
        maxhoriz = max(len(row) for row in geomhoriz)
        sumvert = geom[0][1]
        borders = [
            borders[0] / maxhoriz * 5,
            borders[1] / maxhoriz * 5,
            borders[2] / sumvert * 10,
            borders[3] / sumvert * 10,
        ]
        spacing = [spacing[0] / maxhoriz * 5, spacing[1] / sumvert * 10]
    if len(geom) != len(controls):
        raise ValueError(f"geometry has {len(geom)} cells for {len(controls)} controls")

    # normalized positions in the default figure, and the factors that make every text visible
    no_width_styles = _NO_WIDTH_STYLES - {"pushbutton"} if adjust_button_width else _NO_WIDTH_STYLES
    positions: list[list[float] | None] = []
    factmultx = factmulty = 0.0
    for cell, control in zip(geom, controls, strict=True):
        if control.style is None:
            positions.append(None)
            continue
        posx, posy, width, height = getcoord(*cell, borders, spacing)
        if control.style == "text":
            posy += height / 5
        if control.style == "link2lines":
            # The four decorative strokes defined by supergui.m span two adjacent rows.
            positions.append([posx - width / 2, posy + 0.05 * height, width, 1.45 * height + 0.005])
            continue
        offset = 0.5 if control.vertshift else control.vertexpand - 1
        positions.append([posx, posy - offset * height, width, control.vertexpand * height])
        ratio = control.extent[0] / (width * FIGURE_SIZE[0])
        if control.style not in no_width_styles and control.fit_width and ratio < 3:
            factmultx = max(factmultx, ratio)
        if control.style not in _NO_HEIGHT_STYLES:
            factmulty = max(factmulty, control.extent[1] / (height * FIGURE_SIZE[1]))
    factmultx = max(factmultx * 1.1, 0.1)
    figure_width = max(FIGURE_SIZE[0] * factmultx, minwidth)
    figure_height = FIGURE_SIZE[1] * factmulty * HEIGHT_FACTOR.get(platform, HEIGHT_FACTOR["linux"])
    if figure_height <= 0:
        heights = ", ".join(
            f"{index + 1} ({control.style}): {control.extent[1]:g}"
            for index, control in enumerate(controls)
            if control.style not in (None, "link2lines", *_NO_HEIGHT_STYLES)
        )
        raise ValueError(
            "supergui_layout: no control has a text of positive height to size the figure "
            f"(text heights {heights}); check that the dialog font exists and that its style sheet sets font-size"
        )

    # a text takes the height of its extent and moves 4 pixels down
    for position, control in zip(positions, controls, strict=True):
        if position is not None and control.style == "text":
            position[1] -= 4 / figure_height
            position[3] = control.extent[1] / figure_height

    if buttons:
        figure_width = _adjustbuttons(positions, controls, buttons, figure_width)

    rects = tuple(
        None
        if position is None
        else (
            position[0] * figure_width,
            (1 - position[1] - position[3]) * figure_height,
            position[2] * figure_width,
            position[3] * figure_height,
        )
        for position in positions
    )
    return SuperguiLayout(figure_width, figure_height, rects)


def inputgui_layout(
    geometry: Sequence[Sequence[float]],
    controls: Sequence[SuperguiControl],
    buttons: tuple[SuperguiControl | None, SuperguiControl, SuperguiControl] | None,
    *,
    geomvert: Sequence[float] | None = None,
    geom: Sequence[GeomCell] = (),
    skipline: bool = True,
    borders: Sequence[float] = BORDERS,
    spacing: Sequence[float] = SPACING,
    minwidth: float = INPUTGUI_MINWIDTH,
    platform: str = sys.platform,
) -> SuperguiLayout:
    """Place the controls of a dialog and its Help, Cancel and Ok buttons as EEGLAB's ``inputgui`` does.

    As inputgui.m, this adds an empty row (``skipline``), then a row of four cells that holds ``buttons``
    (Help or ``None``, Cancel, Ok; ``None`` for no row of buttons, MATLAB's ``'addbuttons', 'off'``) in its
    first, third and fourth cells. The rectangles returned cover ``controls``, then the cells added.
    """
    if geom:
        # inputgui.m extends the grid height before adding its empty row and button cells.
        rows = geom[0][1]
        extra = int(skipline) + int(buttons is not None)
        geom = [(columns, height + extra, point, span) for columns, height, point, span in geom]
        if skipline:
            geom.append((1, rows + extra, (0, rows - 1), (1, 1)))
        if buttons is not None:
            geom.extend((4, rows + extra, (column, rows + extra - 1), (1, 1)) for column in range(4))
    geometry = [list(row) for row in geometry]
    controls = list(controls)
    if skipline:
        geometry.append([1.0])
        controls.append(SuperguiControl(None))
    button_cells: list[tuple[int, bool]] = []
    if buttons is not None:
        help_button, cancel_button, ok_button = buttons
        geometry.append([1.0, 1.0, 1.0, 1.0])
        first = len(controls)
        controls.extend([help_button or SuperguiControl(None), SuperguiControl(None), cancel_button, ok_button])
        button_cells = [(first + cell, cell == 0) for cell in (0, 2, 3) if controls[first + cell].style is not None]
    if geomvert:
        geomvert = list(geomvert) + [1.0] * (len(geometry) - len(geomvert))
    return supergui_layout(
        geometry,
        controls,
        geomvert=geomvert,
        geom=geom,
        borders=borders,
        spacing=spacing,
        minwidth=minwidth,
        buttons=button_cells,
        platform=platform,
    )


def _adjustbuttons(
    positions: list[list[float] | None],
    controls: Sequence[SuperguiControl],
    buttons: Sequence[tuple[int, bool]],
    figure_width: float,
) -> float:
    """Give the Help, Cancel and Ok buttons the width of their label (adjustbuttons of inputgui.m).

    Returns the figure width, wider when the row of buttons does not fit. The other controls keep their
    normalized positions, so they widen with the figure.
    """
    widths = [max(BUTTON_MINWIDTH, controls[index].extent[0] + BUTTON_LABEL_PADDING) for index, _left in buttons]
    last = positions[buttons[-1][0]]
    margin_right = max(BUTTON_MARGIN, figure_width * (1 - last[0] - last[2]))
    first_left = next((positions[index] for index, left in buttons if left), None)
    margin_left = margin_right if first_left is None else max(BUTTON_MARGIN, figure_width * first_left[0])
    figure_width = max(figure_width, sum(widths) + (len(widths) - 1) * BUTTON_GAP + margin_left + margin_right)

    posleft = margin_left
    for (index, left), width in zip(buttons, widths, strict=True):
        if left:
            positions[index][0] = posleft / figure_width
            positions[index][2] = width / figure_width
            posleft += width + BUTTON_GAP
    posright = figure_width - margin_right
    for (index, left), width in zip(reversed(buttons), reversed(widths), strict=True):
        if not left:
            positions[index][0] = (posright - width) / figure_width
            positions[index][2] = width / figure_width
            posright -= width + BUTTON_GAP
    return figure_width


def supergui(
    spec: DialogSpec,
    initial_values: Mapping[str, Any] | None = None,
    renderer: Any | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build a dialog without entering its modal event loop.

    This is EEGPrep's declarative counterpart to EEGLAB's low-level
    ``supergui`` builder. The returned tuple contains the application, dialog,
    and tagged widgets. Use :func:`inputgui` for the usual modal workflow.
    """
    if not isinstance(spec, DialogSpec):
        raise TypeError("supergui requires a DialogSpec")
    if renderer is None:
        from .qt import QtDialogRenderer

        renderer = QtDialogRenderer()
    build_dialog = getattr(renderer, "build_dialog", None)
    if build_dialog is None:
        raise TypeError("supergui renderer must provide build_dialog()")
    return build_dialog(spec, initial_values=initial_values)
