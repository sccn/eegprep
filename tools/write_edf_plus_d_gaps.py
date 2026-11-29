"""Write ``tests/data/edf_plus_d_gaps.edf``, a small EDF+D recording with three gaps.

The file is the example of the boundary events of EDF+D files (EEGPrep issue
865 and the EEGLAB issue on ``pop_biosig``). It is written byte by byte from
the EDF+ specification (https://www.edfplus.info/specs/edfplus.html), with no
library, so that every value is known:

- 3 channels at 50 Hz and one ``EDF Annotations`` channel, 8 records of 1 s.
- Records start at 0, 1, 3, 4, 5.25, 6.25, 7.25 and 10.25 s: 1 s is missing
  before the third record, 0.25 s (12.5 samples) before the fifth and 2 s
  before the eighth.
- ``ramp`` counts the recorded samples from 1 to 400, ``time`` is the true
  time of each sample in hundredths of a second (it jumps at each gap) and
  ``sine`` is a 2 Hz sine of the true time. One physical unit is one digital
  unit, so the values read are these integers.
- Two annotations: ``stim`` at 3.5 s and ``resp`` at 5.75 s for 0.2 s.

``edf_plus_d_gaps(bdf=True)`` returns the same recording as a BDF+D file
(24-bit samples), written with ``--bdf``.

Usage: ``python tools/write_edf_plus_d_gaps.py [--bdf] [output file]``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


RATE = 50
RECORD_STARTS = (0, 1, 3, 4, 5.25, 6.25, 7.25, 10.25)
ANNOTATIONS = {2: b"+3.5\x14stim\x14\x00", 4: b"+5.75\x150.2\x14resp\x14\x00"}
ANNOTATION_SAMPLES = 30
LABELS = ("ramp", "time", "sine", "EDF Annotations")


def edf_plus_d_gaps(bdf: bool = False) -> bytes:
    """Return the bytes of the example file, or of its BDF+D twin (24-bit samples) when ``bdf`` is true."""
    count = len(LABELS)
    labels = [label.replace("EDF", "BDF") if bdf else label for label in LABELS]
    samples = [RATE, RATE, RATE, ANNOTATION_SAMPLES]

    def field(values: list[str], width: int) -> bytes:
        return b"".join(value.ljust(width).encode("ascii") for value in values)

    header = (b"\xffBIOSEMI" if bdf else field(["0"], 8)) + field(["X X X X"], 80)
    header += field(["Startdate 29-NOV-2026 X X EEGPrep_gap_example"], 80)
    header += field(["29.11.26", "09.00.00", str(256 * (count + 1))], 8) + field(["BDF+D" if bdf else "EDF+D"], 44)
    header += field([str(len(RECORD_STARTS)), "1"], 8) + field([str(count)], 4)
    signals = count - 1
    header += field(labels, 16) + field([""] * count, 80) + field(["uV"] * signals + [""], 8)
    for limit in ("-32768", "32767", "-32768", "32767"):
        header += field([limit] * count, 8)
    header += field([""] * count, 80) + field([str(n) for n in samples], 8) + field([""] * count, 32)

    records = []
    for index, start in enumerate(RECORD_STARTS):
        seconds = start + np.arange(RATE) / RATE
        ramp = index * RATE + np.arange(1, RATE + 1)
        time = np.round(seconds * 100)
        sine = np.round(1000 * np.sin(2 * np.pi * 2 * seconds))
        stamp = b"+%s\x14\x14\x00" % f"{start:g}".encode("ascii") + ANNOTATIONS.get(index, b"")
        values = np.concatenate([ramp, time, sine])
        if bdf:
            words = values.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
            records.append(words.tobytes())
        else:
            records.append(values.astype("<i2").tobytes())
        records.append(stamp.ljust(ANNOTATION_SAMPLES * (3 if bdf else 2), b"\x00"))
    return header + b"".join(records)


if __name__ == "__main__":
    arguments = [argument for argument in sys.argv[1:] if argument != "--bdf"]
    bdf = "--bdf" in sys.argv[1:]
    name = "bdf_plus_d_gaps.bdf" if bdf else "edf_plus_d_gaps.edf"
    target = Path(arguments[0]) if arguments else Path(__file__).resolve().parents[1] / "tests" / "data" / name
    target.write_bytes(edf_plus_d_gaps(bdf=bdf))
    print(f"{target}: {target.stat().st_size} bytes")
