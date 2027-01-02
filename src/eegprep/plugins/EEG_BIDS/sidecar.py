"""Decode BIDS TSV and JSON sidecars."""

from __future__ import annotations

from io import StringIO
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from eegprep.functions.adminfunc.eeg_checkset import _matlab_num2str

if TYPE_CHECKING:
    import pandas as pd


def decode_bids_text(payload: bytes, *, suffix: str) -> str:
    """Decode one BIDS sidecar.

    UTF-8 is tried first and a leading UTF-8 BOM is removed. A ``.tsv`` file
    that is not valid UTF-8 is decoded as Latin-1, so each byte keeps its
    Unicode code point. The micro-sign byte ``0xB5`` stays µ, and ``0x80``
    stays U+0080. JSON that is not UTF-8 raises ``UnicodeDecodeError``.
    """
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        if not _is_tsv(suffix):
            raise
        return payload.decode("latin-1")


def read_bids_text(path: str | Path) -> str:
    """Read a BIDS sidecar as text."""
    file_path = Path(path)
    suffix = ".tsv" if _is_tsv(file_path.name) else file_path.suffix
    return decode_bids_text(file_path.read_bytes(), suffix=suffix)


def read_bids_table(
    path: str | Path, *, text_columns: tuple[str, ...] = (), dtype: dict[str, type] | None = None
) -> pd.DataFrame:
    """Return a BIDS TSV as a table.

    The file is decoded with :func:`decode_bids_text`. Columns in
    ``text_columns`` preserve strings such as ``01`` and ``n/a`` as written.
    Absent columns are ignored. In other columns, ``n/a`` is missing data.
    ``dtype`` sets the type of columns in which ``n/a`` stays missing data.
    """
    import pandas as pd

    return pd.read_csv(
        StringIO(read_bids_text(path)),
        sep="\t",
        na_values="n/a",
        dtype=dtype,
        converters=dict.fromkeys(text_columns, str),
    )


def _format_mixed_cell(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped.isascii() or "_" in stripped or stripped.lower().lstrip("+-") == "infinity":
        return value
    try:
        number = float(stripped)
    except ValueError:
        return value
    return value if math.isnan(number) else _matlab_num2str(number)


def read_bids_events(path: str | Path, *, dtype: dict[str, type] | None = None) -> pd.DataFrame:
    """Read an events TSV, formatting numeric entries in mixed columns as text."""
    table = read_bids_table(path, dtype=dtype)
    for name in table.columns:
        # bids_loadfile.m importtsv applies num2str after loadtxt parses numeric cells.
        if name not in (dtype or ()) and any(isinstance(value, str) for value in table[name]):
            table[name] = table[name].astype(object).map(_format_mixed_cell)
    return table


def read_bids_json(path: str | Path) -> dict[str, Any]:
    """Return one BIDS JSON object."""
    value = json.loads(decode_bids_text(Path(path).read_bytes(), suffix=".json"))
    if not isinstance(value, dict):
        raise ValueError(f"BIDS JSON sidecar must contain an object: {path}")
    return value


def _is_tsv(suffix: str) -> bool:
    return suffix.lower().endswith(".tsv")
