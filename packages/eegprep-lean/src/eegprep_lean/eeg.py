"""A :class:`~eegprep_lean.Window` as an EEGLAB-compatible dictionary.

The key set is that of eegprep's ``eeg_emptyset()``, written out here literally because
this distribution must not import eegprep: it is the one that stays small, and eegprep
will depend on it. ``test_eeg.py`` checks the list against eegprep's own so that a key
added there is a failing test here.

Only the fields a reader can know are filled. Events and the rest keep their empty-set
defaults, which is what ``eeg_checkset`` expects of a freshly read recording. Channel
locations are filled from the electrode positions a store declares, when the window carries
them (see :mod:`eegprep_lean.locations`), and are labels alone otherwise.
"""

from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

from . import __version__
from .channels import stored_channel_type
from .locations import NOSE_DIRECTION, chanlocs_from_electrodes
from .window import Window

#: Marks the API that wrote ``etc["nemar"]``, next to the package version. The version field
#: is not bumped when this API is added, so the 0.5.0 that predates it and the one that has
#: it would otherwise record the same reader. ``recording-v2`` is the first that fills
#: ``chanlocs`` from a store's electrode positions and records what it did in
#: ``etc["nemar"]["locations"]``.
API_MARKER = "recording-v2"

#: Microvolts per one of each voltage unit a channel group can declare. Anything else is
#: not a voltage, or not one this table knows, and converting it would be a guess.
#:
#: Microvolts has three spellings, all the same unit: ascii ``uV``, the micro sign U+00B5
#: that the archive's own index uses for most stores, and the Greek small letter mu U+03BC
#: that some tools write. They are escaped here because the three look alike on screen.
_MICROVOLTS_PER = {"V": 1e6, "mV": 1e3, "uV": 1.0, "\u00b5V": 1.0, "\u03bcV": 1.0}

#: What a file writes, in any letter case, when it has no unit to state. Wider than the words
#: that ``stored_channel_type`` reads as no type, and kept apart so that types do not change.
_NO_UNIT = frozenset({"", "n/a", "na", "n.a.", "nan", "none", "null", "unknown", "-"})

#: A voltage, whether or not the table above can read it: ``V`` or ``volt(s)``, alone or after
#: one SI prefix, as a letter or as a word, and with or without words that qualify it (``rms``,
#: ``[RMS]``, ``DC``, ``peak-to-peak``). Case is ignored, and so is space between the parts. A digit
#: or an operator makes it another unit (``uV^2``, ``V/m``). A question mark or any run of characters outside ascii also
#: counts as the prefix: either mu, and what a micro sign decoded with the wrong encoding becomes.
#: It serves only to refuse a unit. Nothing is converted by it.
_VOLTAGE_LIKE = re.compile(
    "(?:[qryzafpnumcdhkgte]|[?]|[^\\x00-\\x7f]+"
    "|quecto|ronto|yocto|zepto|atto|femto|pico|nano|micro|milli|centi|deci"
    "|deca|hecto|kilo|mega|giga|tera|peta|exa|zetta|yotta|ronna|quetta)?"
    "\\s*(?:v|volts?)(?:rms|pp|dc|ac)?(?:[\\s()\\[\\]{},_-]+[a-z]+)*",
    re.IGNORECASE,
)

#: What an estimate chooses among, the spread of ordinary EEG it compares each with, and the
#: spreads it accepts, in microvolts. The units are a factor of 1000 apart, so the closest
#: one gives 0.63 to 632 microvolts unless the samples are too small in volts or too large
#: in microvolts, as raw converter counts are.
_ESTIMATED_UNITS = ("V", "mV", "uV")
_TYPICAL_SPREAD_UV = 20.0
_PLAUSIBLE_SPREAD_UV = (0.6, 600.0)

#: Scales a median absolute deviation to the standard deviation of Gaussian samples.
_MAD_TO_STD = 1.4826

#: How many one-second segments the estimate copies and sorts at a time.
_SECONDS_AT_ONCE = 64


class _EstimateRefused(ValueError):
    """No unit can be estimated from the channels without one."""


def microvolts_per(unit: str | None) -> float:
    """The factor taking ``unit`` to microvolts, or a ``ValueError`` naming what is accepted."""
    if unit not in _MICROVOLTS_PER:
        raise ValueError(
            f"cannot treat unit {unit!r} as a voltage: only V, mV and uV (also spelled with U+00B5 or "
            "U+03BC) are accepted, "
            "and a window whose channels do not share one unit has none (unit is None)"
        )
    return _MICROVOLTS_PER[unit]


def _looks_like_a_voltage(unit: str) -> bool:
    # As stated and with compatibility characters replaced (U+33B7 is a one-character mV). Both,
    # because the replacement also splits up some characters that a wrong decoding leaves.
    spellings = (unit, unicodedata.normalize("NFKC", unit))
    return any(_VOLTAGE_LIKE.fullmatch(text.strip("[](){}. \t\r\n")) for text in spellings)


def _states_no_unit(unit: str | None) -> bool:
    # nA is nanoampere, the one unit that a missing-unit word spells in another letter case.
    return unit is None or (unit.strip() != "nA" and unit.strip().lower() in _NO_UNIT)


def _segment_medians(segments: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The median of each row's ``counts`` finite samples, the rest being NaN. Sorts the rows in place."""
    segments.sort(axis=1)  # NaN goes last
    rows = np.arange(len(segments))
    return (segments[rows, (counts - 1) // 2] + segments[rows, counts // 2]) / 2


def _full_seconds(n_samples: int, rate: float) -> int:
    # The tolerance is for a whole number of seconds that divides to just under it.
    return math.floor(n_samples / rate + 1e-9)


def _robust_spread(row: np.ndarray, rate: float) -> float | None:
    """The typical spread of a channel within one second, or None without one to measure.

    Each full second's spread is 1.4826 times the median absolute deviation of its finite
    samples from their own median, and the channel's is the median of those, over the seconds
    with at least half their samples finite. A spread over the whole channel would measure slow
    drift, which can be large enough to look like the next unit.

    A second starts at its first sample by the clock and has ``floor(rate)`` samples, so a
    rate that is not whole neither counts a partial second nor drifts away from the clock.
    """
    n_seconds = _full_seconds(row.size, rate)
    second = math.floor(rate)
    spreads = []
    # A few seconds at a time, so the working copy stays small whatever the recording's length:
    # max_bytes in load_recording counts what to_eeg holds.
    for first in range(0, n_seconds, _SECONDS_AT_ONCE):
        last = min(first + _SECONDS_AT_ONCE, n_seconds)
        starts = np.ceil(np.arange(first, last) * rate - 1e-6).astype(np.intp)
        # Above 1000 Hz, _full_seconds can accept a last second that ends one sample past the row.
        starts = np.minimum(starts, row.size - second)
        segments = row[starts[:, None] + np.arange(second)].astype(np.float64)
        finite = np.isfinite(segments)
        counts = np.count_nonzero(finite, axis=1)
        segments[~finite] = np.nan
        segments -= _segment_medians(segments, counts)[:, None]
        np.abs(segments, out=segments)
        spreads.append(_MAD_TO_STD * _segment_medians(segments, counts)[2 * counts >= second])
    measured = np.concatenate(spreads)
    return float(np.median(measured)) if measured.size else None


def _estimate_unit(window: Window, labels: tuple[str, ...], rows: list[int]) -> dict:
    """The one unit of ``rows``, from how large their signal is: ``unit``, ``spread_uv``, ``channels_used``."""
    if window.rate < 2:
        raise _EstimateRefused(
            f"to_eeg cannot estimate a unit at {window.rate:g} Hz: it needs at least two samples a second"
        )
    n_samples = window.data.shape[1]
    if _full_seconds(n_samples, window.rate) < 1:
        raise _EstimateRefused(
            f"to_eeg cannot estimate a unit: it needs one full second of samples, {math.ceil(window.rate)} at "
            f"{window.rate:g} Hz, and the window has {n_samples}"
        )
    measured = [(labels[row], _robust_spread(window.data[row], window.rate)) for row in rows]
    spreads = [spread for _, spread in measured if spread]
    if not spreads:
        unmeasured = ", ".join(label for label, spread in measured if spread is None)
        flat = ", ".join(label for label, spread in measured if spread == 0)
        reasons = [
            f"{why}: {names}" for why, names in (("too few finite samples", unmeasured), ("flat", flat)) if names
        ]
        raise _EstimateRefused(
            "to_eeg cannot estimate a unit, because no channel without one has a signal to measure "
            f"({'; '.join(reasons)})"
        )
    spread = float(np.median(spreads))
    unit = min(
        _ESTIMATED_UNITS, key=lambda name: abs(math.log(spread) + math.log(_MICROVOLTS_PER[name] / _TYPICAL_SPREAD_UV))
    )
    spread_uv = spread * _MICROVOLTS_PER[unit]
    low, high = _PLAUSIBLE_SPREAD_UV
    if not low <= spread_uv <= high:
        raise _EstimateRefused(
            f"to_eeg cannot estimate a unit: the closest, {unit}, gives a spread of {spread_uv:.3g} microvolts, "
            f"outside {low:g} to {high:g}, for {', '.join(label for label, _ in measured)}"
        )
    return {"unit": unit, "spread_uv": spread_uv, "channels_used": len(spreads)}


def _unit_factors(
    window: Window, labels: tuple[str, ...], types: list[str] | None, estimate_units: bool
) -> tuple[list[float | None], dict | None]:
    """Each row's factor to microvolts (None leaves it unscaled), and the record of them.

    The record is None when every row states the same voltage unit.
    """
    if window.units is not None and len(window.units) != len(labels):
        raise ValueError(
            f"to_eeg found {len(window.units)} entries in Window.units for {len(labels)} channels. "
            "Set Window.units to one unit per channel, or leave units unset."
        )
    # A unit the rows share speaks for all of them, so a caller who sets it is obeyed. One that
    # states nothing (None, or the ``n/a`` of a group whose rows all say so) leaves it to
    # ``units``. With neither, every row states no unit.
    shared_states_none = _states_no_unit(window.unit)
    stated = window.units if shared_states_none and window.units is not None else (window.unit,) * len(labels)
    factors = [_MICROVOLTS_PER.get(unit) for unit in stated]
    sources = ["none" if factor is None else "stated" for factor in factors]
    record = {}

    eeg_rows = [row for row in range(len(labels)) if types is None or types[row].upper() in ("", "EEG")]
    unknown = [row for row in eeg_rows if _states_no_unit(stated[row])]
    unread = [row for row in eeg_rows if factors[row] is None and _looks_like_a_voltage(stated[row] or "")]
    if unread:
        names = ", ".join(f"{labels[row]} ({stated[row]!r})" for row in unread)
        raise ValueError(
            f"to_eeg cannot read the voltage unit stated on EEG or untyped channels: {names}. "
            "Only V, mV and uV (also spelled with U+00B5 or U+03BC) are accepted."
        )
    if unknown:
        names = ", ".join(labels[row] for row in unknown)
        if not estimate_units:
            raise ValueError(
                f"to_eeg found no unit on EEG or untyped channels: {names}. "
                "State it in Window.units, or pass estimate_units=True to estimate one from their amplitude."
            )
        try:
            record["estimate"] = _estimate_unit(window, labels, unknown)
        except _EstimateRefused:
            # Without a stated voltage among them, the scale of the EEG itself would be unknown.
            if all(factors[row] is None for row in eeg_rows):
                raise
            for row in unknown:
                sources[row] = "estimate_refused"
        else:
            for row in unknown:
                factors[row] = _MICROVOLTS_PER[record["estimate"]["unit"]]
                sources[row] = "estimated"

    if all(factor is None for factor in factors):
        raise ValueError(
            "to_eeg found no channel in a voltage unit (V, mV or uV); "
            f"the units stated are {sorted(set(map(str, stated)))}"
        )
    if len(set(stated)) == 1 and not unknown:
        return factors, None
    record["channels"] = [
        {"label": label, "stated": unit, "factor": factor, "source": source}
        for label, unit, factor, source in zip(labels, stated, factors, sources, strict=True)
    ]
    return factors, record


def _stored_types(window: Window, n_channels: int) -> list[str] | None:
    """The type of each row as ``chanlocs`` stores it, or None for a window that has none."""
    if window.types is None:
        return None
    if len(window.types) != n_channels:
        raise ValueError(
            f"to_eeg found {len(window.types)} entries in Window.types for {n_channels} channels. "
            "Set Window.types to one string per channel, or leave types unset."
        )
    for channel_type in window.types:
        if not isinstance(channel_type, str):
            raise ValueError(
                f"to_eeg found channel type {channel_type!r}, which is not text. "
                "Set each Window.types entry to a string such as 'EEG', 'EOG', or 'ECG'."
            )
    return [stored_channel_type(channel_type) for channel_type in window.types]


def require_physical(window: Window) -> tuple[str, ...]:
    """The window's labels, after checking it holds physical values that are named.

    Stored counts are in no unit, and unlabeled channels would have to be named by index,
    which makes a later mix-up between channels harder to see. Both are refused.
    """
    if not window.physical:
        raise ValueError("window holds stored counts (physical=False), which are not in any unit")
    if window.labels is None:
        raise ValueError("window has no channel labels for every row, and channels are not named by index")
    return window.labels


def _emptyset() -> dict:
    """The key set and defaults of eegprep's ``eeg_emptyset()``."""
    return {
        "setname": "",
        "filename": "",
        "filepath": "",
        "subject": "",
        "group": "",
        "condition": "",
        "session": [],
        "comments": "",
        "nbchan": 0,
        "trials": 0,
        "pnts": 0,
        "srate": 0,
        "xmin": 0,
        "xmax": 0,
        "times": np.array([]),
        "data": np.array([]),
        "chanlocs": [],
        "urchanlocs": [],
        "ref": "common",
        "event": [],
        "urevent": [],
        "eventdescription": [],
        "epoch": [],
        "epochdescription": [],
        "history": "",
        "saved": "yes",
        "run": [],
        "icaact": np.array([]),
        "icawinv": np.array([]),
        "icasphere": np.array([]),
        "icaweights": np.array([]),
        "icachansind": np.array([]),
        "chaninfo": {},
        "reject": {},
        "stats": {},
        "specdata": [],
        "specicaact": [],
        "splinefile": "",
        "icasplinefile": "",
        "dipfit": {},
        "datfile": "",
        "roi": {},
        "etc": {},
    }


def to_eeg(window: Window, *, dataset_id: str, store: str, index_digest: str, estimate_units: bool = False) -> dict:
    """Turn a window into an EEGLAB-style EEG dictionary that ``eeg_checkset`` accepts.

    ``data`` is channels by samples, float64, in microvolts: each channel that states V, mV
    or uV is converted by its own unit. A channel that states another unit (``Boolean``,
    ``DegC``, ``%``) keeps its values as they are, except that a voltage spelled another way
    (``nV``, ``uv``, ``uVrms``, ``[mV]``) on a channel typed EEG, or untyped, raises
    ``ValueError`` naming the channel and the unit. A window in which no channel is a
    voltage raises ``ValueError`` too.

    ``times`` is in milliseconds and ``xmin`` is 0 whatever the window's ``start_sample``,
    as EEGLAB reads a continuous recording. ``etc["nemar"]`` records where the data came
    from: dataset, store, the SHA-256 of the index it was read against (``index_digest``,
    from :func:`~eegprep_lean.index_sha256`) and this reader's version.

    A channel can also state no unit: None, blank, ``n/a``, ``nan``, ``none``, ``unknown`` or
    the like. In a window with neither ``unit`` nor ``units`` set, no channel states one. Such
    a channel keeps its values when its type is not EEG. When it is typed EEG, or untyped,
    ``to_eeg`` raises ``ValueError`` naming it, unless ``estimate_units`` is set.

    With ``estimate_units`` those channels share one estimate. The spread of each full second
    of a channel is 1.4826 times the median absolute deviation from that second's median, and
    the channel's spread is the median over its seconds with at least half their samples
    finite. The estimate is the unit among V, mV and uV that puts the median over the
    channels, flat ones left out, nearest 20 microvolts on a log scale. The estimate is
    refused when that spread is outside 0.6 to 600 microvolts, when the window is shorter
    than one second, or when no channel has a signal to measure. The channels then keep
    their values if another EEG or untyped channel states V, mV or uV, and ``to_eeg``
    raises ``ValueError`` if none does. The estimate trusts ``Window.types``, and EEG whose
    true spread is outside that range is refused or read as the next unit, so check it
    against what is known about the recording.

    ``etc["nemar"]["units"]`` is there when the channels state different units or an estimate
    ran. Its ``channels`` has, for each channel, ``label``, ``stated``, ``factor`` (None when
    the values were kept) and ``source`` (``stated``, ``estimated``, ``estimate_refused`` or
    ``none``). After an estimate, its ``estimate`` has the ``unit``, the ``spread_uv`` and
    ``channels_used``.

    When ``window.electrodes`` holds the store's electrode positions, each channel with an
    entry for exactly its label gets ``X``, ``Y``, ``Z`` in millimeters in EEGLAB's ALS
    frame, and the angles ``sph_theta``, ``sph_phi``, ``sph_radius``, ``theta`` and
    ``radius``, as eegprep's BIDS import would give it from the same ``electrodes.tsv``. A
    unit or coordinate system outside the BIDS appendix fills nothing, and is never guessed.
    ``etc["nemar"]["locations"]`` says what the store stated, how many channels were
    located and, when none was, why. Without ``window.electrodes`` the channels keep their
    labels alone and there is no such record.

    When ``window.types`` is set, each ``chanlocs`` entry gets that channel's stored type.
    A window with ``types`` left unset has no ``type`` field. A count that does not match
    the channels, or an entry that is not text, raises ``ValueError``.
    """
    labels = require_physical(window)
    if window.data.ndim != 2 or window.data.shape[0] != len(labels):
        raise ValueError(
            f"to_eeg found Window.data of shape {window.data.shape} for {len(labels)} labels. "
            "It must be channels by samples, with one row per label."
        )
    types = _stored_types(window, len(labels))
    factors, units_record = _unit_factors(window, labels, types, estimate_units)
    # One new float64 array, whatever the window's dtype or unit: a row that needs no
    # conversion is multiplied by 1.0, so the dictionary never aliases the window.
    column = np.array([1.0 if factor is None else factor for factor in factors])[:, None]
    data = np.multiply(window.data, column, dtype=np.float64)
    nbchan, pnts = data.shape
    srate = float(window.rate)

    nemar = {
        "dataset_id": dataset_id,
        "store": store,
        "index_sha256": index_digest,
        "reader": f"eegprep-lean@{__version__} {API_MARKER}",
    }
    if units_record is not None:
        nemar["units"] = units_record
    chanlocs = [{"labels": label} for label in labels]
    chaninfo = {}
    if window.electrodes is not None:
        chanlocs, nemar["locations"] = chanlocs_from_electrodes(labels, window.electrodes)
        if nemar["locations"]["located"]:
            chaninfo["nosedir"] = NOSE_DIRECTION
    if types is not None:
        for chanloc, channel_type in zip(chanlocs, types, strict=True):
            chanloc["type"] = channel_type

    eeg = _emptyset()
    eeg.update(
        setname=f"{dataset_id}/{store}",
        nbchan=nbchan,
        trials=1,
        pnts=pnts,
        srate=srate,
        xmin=0.0,
        xmax=(pnts - 1) / srate,
        times=np.arange(pnts) / srate * 1000.0,
        data=data,
        chanlocs=chanlocs,
        chaninfo=chaninfo,
        etc={"nemar": nemar},
    )
    return eeg
