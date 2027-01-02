"""Read Neuroscan channel layouts."""

from __future__ import annotations

from math import atan2, degrees, hypot
from pathlib import Path
from typing import Any

from eegprep.functions.sigprocfunc.convertlocs import convertlocs
from eegprep.functions.sigprocfunc.loadtxt import loadtxt
from eegprep.functions.sigprocfunc.readneurodat import readneurodat


def readneurolocs(filename: str | Path) -> list[dict[str, Any]]:
    """Read a page 0 ASC layout or a polar or Cartesian DAT file.

    Legacy method 2 layouts requiring caliblocs or adjustlocs are unsupported.
    """
    path = Path(filename)
    if path.suffix.lower() == ".asc":
        locations = _read_display_page(path)
        if locations:
            return locations
    try:
        return readneurodat(path)[0]
    except ValueError:
        pass

    table = loadtxt(path, convert="off", verbose="off", blankcell="off")
    if table.ndim != 2 or table.shape[1] not in (4, 5):
        raise ValueError("No import method worked")
    locations = []
    for row in table:
        try:
            y, x, z = map(float, row[-3:])
        except ValueError as exc:
            raise ValueError("No import method worked") from exc
        loc = {"labels": row[0], "X": x, "Y": -y, "Z": z}
        if len(row) == 5:
            loc["type"] = int(row[1]) if row[1].isdigit() else row[1]
        locations.append(loc)
    return convertlocs(locations, "cart2all")


def _read_display_page(path: Path) -> list[dict[str, Any]]:
    labels = []
    positions = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("#"):
            number, label, *_ = line[1:].split()
            labels.append((int(number), label))
        else:
            fields = line.split()
            if len(fields) >= 4 and fields[0] == "0":
                # The display origin is the upper left, with the nose at the top.
                positions[int(fields[1])] = float(fields[2]) - 0.5, 0.5 - float(fields[3])

    locations = []
    for number, label in labels:
        if number not in positions:
            raise ValueError("Channel without position on display page 0")
        x, y = positions[number]
        locations.append({"labels": label, "theta": degrees(atan2(x, y)), "radius": hypot(x, y)})
    return convertlocs(locations, "topo2all")
