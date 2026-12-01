"""Compare the control positions of EEGPrep's drawing of a dialog geometry with MATLAB's.

Both ``draw_geometry`` scripts write the pixel rectangle of every control. This script pairs the controls
of each case in order and reports, in pixels: the difference in window size, in the left edge of the edit
boxes (their vertical alignment), in row positions and in control heights.

    python tools/gui_geometry/compare_positions.py out/matlab out/python
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def matlab_rects(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Visible MATLAB controls with their rectangle measured from the top left of the figure.

    MATLAB counts pixels from 1 and from the bottom of the figure.
    """
    height = result["figure"]["height"]
    controls = []
    for control in result["controls"]:
        if control["visible"] != "on":
            continue
        x, y, width, control_height = control["position"]
        controls.append(
            {"style": control["style"], "rect": [x - 1, height - (y - 1) - control_height, width, control_height]}
        )
    return controls


def compare_case(matlab: dict[str, Any], python: dict[str, Any]) -> dict[str, Any]:
    """Return the largest differences in pixels between the two drawings of one case."""
    reference = matlab_rects(matlab)
    drawn = python["controls"]
    if [control["style"] for control in reference] != [control["style"] for control in drawn]:
        return {"name": python["name"], "same_controls": False}
    pairs = list(zip(reference, drawn, strict=True))
    edits = [(ref["rect"], got["rect"]) for ref, got in pairs if ref["style"] == "edit"]

    def worst(index: int, rects: list[tuple[list[float], list[float]]]) -> float:
        return max((abs(ref[index] - got[index]) for ref, got in rects), default=0.0)

    everything = [(ref["rect"], got["rect"]) for ref, got in pairs]
    return {
        "name": python["name"],
        "same_controls": True,
        "width": python["figure"]["width"] - matlab["figure"]["width"],
        "height": python["figure"]["height"] - matlab["figure"]["height"],
        "edit_left": worst(0, edits),
        "left": worst(0, everything),
        "top": worst(1, everything),
        "control_width": worst(2, everything),
        "control_height": worst(3, everything),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the control positions of EEGPrep's drawing of a dialog geometry with MATLAB's."
    )
    parser.add_argument("matlab_dir", type=Path)
    parser.add_argument("python_dir", type=Path)
    args = parser.parse_args()
    print(f"{'case':24s} {'width':>7s} {'height':>7s} {'edit x':>7s} {'x':>7s} {'y':>7s} {'ctl w':>7s} {'ctl h':>7s}")
    for matlab_file in sorted(args.matlab_dir.glob("*.json")):
        python_file = args.python_dir / matlab_file.name
        result = compare_case(json.loads(matlab_file.read_text()), json.loads(python_file.read_text()))
        if not result["same_controls"]:
            print(f"{result['name']:24s} controls differ")
            continue
        keys = ("width", "height", "edit_left", "left", "top", "control_width", "control_height")
        print(f"{result['name']:24s} " + " ".join(f"{result[key]:7.1f}" for key in keys))


if __name__ == "__main__":
    main()
