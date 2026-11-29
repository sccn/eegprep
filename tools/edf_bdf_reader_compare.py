#!/usr/bin/env python3
"""Compare two EDF/BDF readers with EEGLAB's ``pop_biosig`` on a collection of files.

Reader A is ``neo.rawio.edfrawio.EDFRawIO`` as the EEG-BIDS import used it
before pull request 492 (it reads through pyedflib). Reader B is the NumPy
reader ``eegprep.plugins.EEG_BIDS.edf_bdf.read_edf_bdf``. Neither is given
BioSig or MNE. The reference is EEGLAB's ``pop_biosig(file)`` in MATLAB, saved
by ``tools/edf_bdf_reader_compare.m``.

Usage::

    matlab -batch "edf_bdf_reader_compare('manifest.tsv', 'out')"
    python tools/edf_bdf_reader_compare.py manifest.tsv out

``manifest.tsv`` has one ``id<TAB>path[<TAB>source]`` line per file. The script
writes ``results.json``, ``table.md`` and ``histogram.png`` into ``out``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io


def inspect_header(path: Path) -> dict[str, Any]:
    """Describe the file from its header alone, independently of both readers."""
    with path.open("rb") as stream:
        fixed = stream.read(256)
        bdf = fixed[:8] == b"\xffBIOSEMI"
        count = int(fixed[252:256])
        raw = stream.read(256 * count)
        body = stream.read()
    widths = (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)
    columns, offset = [], 0
    for width in widths:
        columns.append(
            [raw[offset + i * width : offset + (i + 1) * width].decode("latin-1").strip() for i in range(count)]
        )
        offset += width * count
    labels = columns[0]
    per_record = [int(value) for value in columns[8]]
    duration = float(fixed[244:252])
    reserved = fixed[192:197].decode("latin-1").strip()
    kind = reserved if reserved[:3] in {"EDF", "BDF"} else ("BDF" if bdf else "EDF")
    annotation = ("BDF" if bdf else "EDF") + " Annotations"
    sample_bytes = 3 if bdf else 2
    record_bytes = sum(per_record) * sample_bytes
    records = len(body) // record_bytes if record_bytes else 0
    gaps = 0
    if annotation in labels and records:
        index = labels.index(annotation)
        start = sum(per_record[:index]) * sample_bytes
        onsets = []
        for record in range(records):
            tal = body[record * record_bytes + start : record * record_bytes + start + per_record[index] * sample_bytes]
            try:
                onsets.append(float(tal.split(b"\x14", 1)[0].split(b"\x15")[0]))
            except ValueError:
                onsets.append(np.nan)
        signal_rates = [n for label, n in zip(labels, per_record) if label != annotation]
        tolerance = 0.5 * duration / max(signal_rates) if signal_rates and duration else 0
        gaps = int(np.sum(np.abs(np.diff(onsets) - duration) > tolerance))
    signal_counts = sorted({n for label, n in zip(labels, per_record) if label != annotation})
    return {
        "kind": kind,
        "channels": count,
        "records": records,
        "record_duration": duration,
        "rates": [n / duration if duration else float("nan") for n in signal_counts],
        "annotation_channels": labels.count(annotation),
        "status_channel": "Status" in labels,
        "gaps": gaps,
    }


def read_neo(path: Path) -> dict[str, Any]:
    """Reader A: neo's EDFRawIO, used as ``raw.py`` did before pull request 492."""
    from neo.rawio.edfrawio import EDFRawIO

    io = EDFRawIO(str(path))
    io.parse_header()
    streams = io.signal_streams_count()
    if not streams:
        raise ValueError("no signal stream")
    if io.segment_count(0) > 1:
        raise NotImplementedError("more than one segment")
    n_channels = io.signal_channels_count(0)
    n_samples = io.get_signal_size(0, 0, 0)
    indexes = list(range(n_channels))
    # The original raw.py gave no stream index, which neo refuses when channels have different
    # sampling rates. The first stream is asked for here, so that neo reads what it can.
    raw = io.get_analogsignal_chunk(
        block_index=0, seg_index=0, stream_index=0, channel_indexes=indexes, i_start=None, i_stop=None
    )
    data = io.rescale_signal_raw_to_float(raw, dtype="float32", stream_index=0, channel_indexes=indexes)
    srate = float(io.get_signal_sampling_rate(0))
    t0 = io.get_signal_t_start(block_index=0, seg_index=0, stream_index=0) + getattr(io, "_global_time", 0.0)
    times = t0 + np.arange(n_samples, dtype=float) / srate
    stream_id = io.header["signal_streams"][0]["id"]
    channels = io.header["signal_channels"]
    labels = [str(name) for name in channels["name"][channels["stream_id"] == stream_id]]
    types, latencies = [], []
    for channel in range(io.event_channels_count()):
        stamps, _durations, texts = io.get_event_timestamps(
            block_index=0, seg_index=0, event_channel_index=channel, t_start=None, t_stop=None
        )
        stamps = io.rescale_event_timestamp(stamps)
        # 1-based sample indices, same rule as the original raw.py.
        latencies.extend((np.searchsorted(times, stamps) + 1).tolist())
        types.extend(str(text) for text in texts)
    io.close()
    return {
        "data": np.asarray(data).T,
        "srate": srate,
        "labels": labels,
        "types": types,
        "latencies": latencies,
        "note": f"{streams} streams, first one kept" if streams > 1 else "",
    }


def read_numpy(path: Path) -> dict[str, Any]:
    """Reader B: the NumPy reader of the EEG-BIDS plugin."""
    from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

    eeg, importer = read_edf_bdf(path)
    if importer != "read_edf_bdf":
        raise RuntimeError(f"not read by the NumPy reader, passed to {importer}")
    events = list(eeg.get("event") or [])
    return {
        "data": np.asarray(eeg["data"]),
        "srate": float(eeg["srate"]),
        "labels": [str(chan["labels"]) for chan in eeg["chanlocs"]],
        "types": [str(event["type"]) for event in events],
        "latencies": [float(event["latency"]) for event in events],
        "note": "",
    }


def load_matlab(path: Path) -> dict[str, Any] | None:
    """Load one ``ml_<id>.mat`` written by the MATLAB script."""
    if not path.exists():
        return None
    mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    error = str(mat.get("error", "")) if np.size(mat.get("error", "")) else ""
    if error:
        return {"error": error}
    data = np.asarray(mat["data"], dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    return {
        "data": data,
        "srate": float(mat["srate"]),
        "labels": [str(label) for label in np.atleast_1d(mat["labels"])],
        "types": [str(value) for value in np.atleast_1d(mat["types"])] if np.size(mat["types"]) else [],
        "latencies": [float(value) for value in np.atleast_1d(mat["latencies"])],
        "seconds": float(mat["seconds"]),
    }


def data_distance(a: dict[str, Any], b: dict[str, Any]) -> tuple[float | None, str]:
    """Largest absolute difference over the channels both hold, in the file's units."""
    da, db = a["data"], b["data"]
    note = ""
    if da.shape[0] != db.shape[0]:
        common = [label for label in a["labels"] if label in b["labels"]]
        if not common:
            return None, f"no common channel ({da.shape[0]} and {db.shape[0]})"
        da = da[[a["labels"].index(label) for label in common]]
        db = db[[b["labels"].index(label) for label in common]]
        note = f"{len(common)} common channels"
    elif [label.strip() for label in a["labels"]] != [label.strip() for label in b["labels"]]:
        note = "labels differ, channels compared by position"
    if da.shape[1] != db.shape[1]:
        points = min(da.shape[1], db.shape[1])
        note = (note + ", " if note else "") + f"first {points} samples"
        da, db = da[:, :points], db[:, :points]
    if not da.size:
        return None, "no sample"
    return float(np.nanmax(np.abs(da.astype(np.float64) - db.astype(np.float64)))), note


def event_distance(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Describe how the events of ``a`` differ from those of ``b``."""
    if not a["types"] and not b["types"]:
        return "none in both"
    if len(a["types"]) != len(b["types"]):
        shift = ""
        if a["latencies"] and b["latencies"]:
            other = np.asarray(b["latencies"])
            nearest = [lat - other[np.argmin(np.abs(other - lat))] for lat in a["latencies"]]
            shift = f", median shift {np.median(nearest):+.2f}"
        return f"{len(a['types'])} against {len(b['types'])}{shift}"
    order_a, order_b = np.argsort(a["latencies"], kind="stable"), np.argsort(b["latencies"], kind="stable")
    diff = np.asarray(a["latencies"])[order_a] - np.asarray(b["latencies"])[order_b]
    same = all(
        a["types"][i].strip() == b["types"][j].strip() for i, j in zip(order_a.tolist(), order_b.tolist(), strict=True)
    )
    worst = diff[np.argmax(np.abs(diff))] if diff.size else 0.0
    return f"{len(a['types'])} in both, latency {worst:+.2f}, types {'same' if same else 'differ'}"


def timed(reader, path: Path) -> tuple[dict[str, Any] | None, str, float]:
    """Run a reader, returning its result, its error and the best time of up to three runs."""
    best, result, error = float("inf"), None, ""
    for _ in range(3 if path.stat().st_size < 5e6 else 1):
        start = time.perf_counter()
        try:
            result = reader(path)
        except Exception as exc:  # noqa: BLE001 - every failure of a reader is a result here
            error = f"{type(exc).__name__}: {exc}"
        best = min(best, time.perf_counter() - start)
        if error:
            break
    return result, error, best


def summarize(name: str, path: Path, result, error: str, seconds: float, matlab) -> dict[str, Any]:
    """Collect one reader's row for one file."""
    row: dict[str, Any] = {"reader": name, "reads": result is not None, "error": error, "seconds": seconds}
    if result is None:
        return row
    row.update(
        channels=int(result["data"].shape[0]),
        srate=result["srate"],
        samples=int(result["data"].shape[1]),
        events=len(result["types"]),
        note=result["note"],
    )
    if matlab and "error" not in matlab:
        row["distance"], row["distance_note"] = data_distance(result, matlab)
        row["events_vs_eeglab"] = event_distance(result, matlab)
    return row


def main(manifest: str, outdir: str) -> None:
    """Run both readers on every file of the manifest and write the report files."""
    out = Path(outdir)
    rows = []
    for line in Path(manifest).read_text().strip().splitlines():
        file_id, filename, *source = line.split("\t")
        path = Path(filename)
        matlab = load_matlab(out / f"ml_{file_id}.mat")
        neo, neo_error, neo_seconds = timed(read_neo, path)
        npy, npy_error, npy_seconds = timed(read_numpy, path)
        row = {
            "id": file_id,
            "name": path.name,
            "source": source[0] if source else "",
            "header": inspect_header(path),
            "eeglab": None,
            "neo": summarize("neo", path, neo, neo_error, neo_seconds, matlab),
            "numpy": summarize("numpy", path, npy, npy_error, npy_seconds, matlab),
        }
        if matlab is not None:
            row["eeglab"] = (
                {"reads": False, "error": matlab["error"]}
                if "error" in matlab
                else {
                    "reads": True,
                    "channels": int(matlab["data"].shape[0]),
                    "srate": matlab["srate"],
                    "samples": int(matlab["data"].shape[1]),
                    "events": len(matlab["types"]),
                    "boundaries": sum(kind == "boundary" for kind in matlab["types"]),
                    "seconds": matlab["seconds"],
                }
            )
        if neo is not None and npy is not None:
            row["neo_vs_numpy"], row["neo_vs_numpy_note"] = data_distance(neo, npy)
            row["neo_vs_numpy_events"] = event_distance(neo, npy)
        rows.append(row)
        print(file_id, path.name, "neo:", neo_error or "ok", "| numpy:", npy_error or "ok", flush=True)
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    (out / "table.md").write_text(table(rows))
    histogram(rows, out / "histogram.png")


def _cell(reader: dict[str, Any]) -> str:
    if not reader["reads"]:
        return "no: " + reader["error"].replace("|", "/")[:90]
    distance = reader.get("distance")
    text = f"{reader['channels']} ch, {reader['srate']:g} Hz, {reader['samples']} samples, {reader['events']} events"
    if "distance" in reader:
        text += ", data " + ("not comparable" if distance is None else f"{distance:.3g}")
        if reader.get("distance_note"):
            text += f" ({reader['distance_note']})"
        text += f", events {reader['events_vs_eeglab']}"
    return text + f", {reader['seconds'] * 1000:.0f} ms"


def table(rows: list[dict[str, Any]]) -> str:
    """Return the Markdown table of the comparison."""
    lines = [
        "| File | Source | Kind | EEGLAB pop_biosig | neo EDFRawIO | NumPy reader | neo against NumPy |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        head = row["header"]
        kind = head["kind"] + (f", {head['gaps']} gaps" if head["gaps"] else "")
        kind += ", mixed rates" if len(head["rates"]) > 1 else ""
        eeglab = row["eeglab"]
        if eeglab is None:
            ref = "not run"
        elif not eeglab["reads"]:
            ref = "no: " + eeglab["error"].replace("|", "/").replace("\n", " ")[:90]
        else:
            ref = (
                f"{eeglab['channels']} ch, {eeglab['srate']:g} Hz, {eeglab['samples']} samples, "
                f"{eeglab['events']} events ({eeglab['boundaries']} boundary), {eeglab['seconds'] * 1000:.0f} ms"
            )
        both = ""
        if "neo_vs_numpy" in row:
            distance = row["neo_vs_numpy"]
            both = (
                "not comparable" if distance is None else f"data {distance:.3g}"
            ) + f", events {row['neo_vs_numpy_events']}"
        lines.append(
            f"| {row['id']} {row['name']} | {row['source']} | {kind} | {ref} | {_cell(row['neo'])} | "
            f"{_cell(row['numpy'])} | {both} |"
        )
    return "\n".join(lines) + "\n"


def histogram(rows: list[dict[str, Any]], path: Path) -> None:
    """Draw, for each reader, the distance to EEGLAB over the files EEGLAB reads."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = [-np.inf, 0, 1e-6, 1e-4, 1e-2, 1, np.inf]
    names = ["0", "<1e-6", "<1e-4", "<0.01", "<1", ">=1", "length\ndiffers", "not\nread"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for axis, key, title in zip(axes, ("neo", "numpy"), ("neo EDFRawIO (pyedflib)", "NumPy reader"), strict=True):
        counts = np.zeros(len(names), dtype=int)
        for row in rows:
            if not (row["eeglab"] and row["eeglab"]["reads"] and row["eeglab"]["samples"]):
                continue
            reader = row[key]
            if not reader["reads"]:
                counts[7] += 1
            elif reader.get("distance") is None or "samples" in reader.get("distance_note", ""):
                counts[6] += 1
            else:
                counts[int(np.searchsorted(edges, reader["distance"], side="left")) - 1] += 1
        bars = axis.bar(range(len(names)), counts, color=["#2a78b5"] * 6 + ["#c9772b", "#b8433d"], width=0.8)
        axis.bar_label(bars, labels=[str(n) if n else "" for n in counts], padding=2, fontsize=9)
        axis.set_xticks(range(len(names)), names, fontsize=8)
        axis.set_title(title, fontsize=10, loc="left")
        axis.set_xlabel("Largest |reader - EEGLAB| over the channels both keep (uV)", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(y=0.15)
    axes[0].set_ylabel("Files EEGLAB reads data from", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
