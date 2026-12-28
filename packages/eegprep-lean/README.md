# eegprep-lean

EEGPrep's browser runtime.
Reads a NEMAR recording without installing EEGPrep.

`pip install eegprep` installs NumPy, SciPy, Matplotlib, psutil, pyedflib, and h5py.
Octave, MNE, PyBIDS, and Picard are extras (`pip install "eegprep[full]"`).
This is a second distribution, built to a download budget instead,
because a browser session pays for its dependencies before it sees anything.
The reasoning is [Architecture Decision Record 0069][adr0069],
and what this package guarantees, and where it deliberately differs from EEGPrep, is its
[contract][contract].

**Status: under construction.**
Reading an index, reading a window of signal, and drawing it all work against the live
archive.
Preprocessing is not implemented yet.

## Install

| install | packages | download | what it buys |
|---|---|---|---|
| `eegprep-lean` | 1 | 26 KB | read the index and the channel list: what a dataset holds, at what rate, in what units |
| `eegprep-lean[zarr]` | 12 | 4.2 MB | and read a window of signal |
| `eegprep-lean[zarr,plot]` | 22 | 14.0 MB | and draw it |
| `eegprep-lean[zarr,plot,preprocess]` | 23 | 30.4 MB | and filter and resample it |

ADR 0069's measurements against the Pyodide 0.29.5 distribution,
counting packages as micropip installs them there, transitive dependencies included.
The base row is this package's own wheel, which is pure Python and declares no
dependencies, so it is the whole cost of that tier.
The rows are cumulative, each adding to the one above it,
which is why the last row names `plot` as well:
30.4 MB was measured with matplotlib present,
and `[zarr,preprocess]` on its own has not been measured.
Plotting is deliberately not in the base:
it is the first thing a person asks for after looking at data, and it costs 9.8 MB,
so it arrives when a plot is actually asked for.

**zarr is an extra rather than a base dependency, which differs from ADR 0069's table.**
Not a trim for its own sake.
zarr installs under Pyodide only as `micropip.install("zarr==3.4.0", deps=False)`:
its `numcodecs>=0.14` pin is metadata,
and numcodecs publishes no emscripten wheel at any version,
so a normal resolve fails on a dependency these stores never use at runtime.
A base that declared zarr would therefore make `micropip.install("eegprep-lean")` fail
outright in the browser this package exists for.
The tier the ADR measured at 4.2 MB is `[zarr]`;
the base below it is this package alone, and it reads the index without installing
anything.

## Use

`eegprep_lean.help()` prints every public function with one line on what it does,
the extra that supplies it, what is not available yet, and a short example.
`dir(eegprep_lean)` and tab completion list the names behind an extra too,
without importing it.

With nothing installed but this package, you can ask what a dataset holds:

```python
from eegprep_lean import read_group_metadata, read_index

index = await read_index("nm000103")
store = index.stores[0]

group = await read_group_metadata(index, store)
group.rate, group.original_rate     # 250.0, 500.0: level 0 is resampled
group.channels[0].label             # "E1"
group.channels[0].unit              # "uV"
```

Reading a window of signal needs the `zarr` extra:

```python
from eegprep_lean import read_index, read_window

index = await read_index("nm000103")
store = index.store("sub-NDARAA075AMK/eeg/sub-NDARAA075AMK_task-DespicableMe_eeg.set")

window = await read_window(index, store, start_sample=2500, n_samples=500, channels=[0, 1, 2])
window.data.shape  # (3, 500), physical units
window.times_s[0]  # 10.0, seconds into the recording, not into the window
```

The window carries the channel labels and the unit the group declares,
so `window.unit` is `"uV"` here and `window.labels` is `("E1", "E2", "E3")`,
read from the store rather than assumed.
It reads only the chunks the window spans:
the store is sharded, so a one-second window of one channel costs a shard index read and
one inner chunk, not the whole 7 MB shard.

To draw it, with the `plot` extra:

```python
from eegprep_lean import plot_window, to_png

ax = plot_window(window)  # stacked traces, first channel at the top
png = to_png(ax.figure)  # bytes, which is what a browser can show
```

Traces are demeaned for display, because level-0 channels carry per-channel offsets in
the thousands that differ between channels by more than the signal spans;
without it every trace is a flat line at its own level.
That never touches the window, and `demean=False` draws the values as they are.

## Channel locations

When a recording's BIDS dataset has an `electrodes.tsv`,
NEMAR's converter writes its positions into the store's root attributes
(`electrode_positions`, `electrode_coordinate_system` and `electrode_coordinate_units`),
and a dataset without that file leaves all three out.
`load_recording` reads them into `window.electrodes`,
and `to_eeg` fills EEGLAB's `chanlocs` from them,
giving the locations eegprep's `pop_load_frombids` gives from the same file:

```python
from eegprep_lean import index_sha256, load_recording, to_eeg

# store_path is the recording's source path in the index, as for index.store(...)
window = load_recording("nm000132", store_path)
eeg = to_eeg(window, dataset_id="nm000132", store=store_path, index_digest=index_sha256("nm000132"))
eeg["chanlocs"][0]  # labels, X, Y, Z in millimeters (ALS), sph_theta, sph_phi, sph_radius, theta, radius
eeg["etc"]["nemar"]["locations"]  # what the store stated, how many channels got a position, and why none did
```

A channel is matched to the entry for exactly its label,
and a channel with no entry keeps empty arrays, as the BIDS import leaves it.
The unit and the coordinate system must be ones the BIDS coordinate-systems appendix names:
anything else fills no positions and is never guessed,
and `reason` says `units_unknown` or `coordinate_system_unknown`.
That is where it differs from the BIDS import,
which guesses a unit when none is declared, assumes a frame when there is no coordsystem file,
and matches a frame's name without regard to case, reading any name with `EEGLAB` in it as ALS.
The import also reads a coordsystem whose `EEGCoordinateSystemDescription` is `EEGLAB` as ALS,
whatever `EEGCoordinateSystem` says.
A store carries no description, so a dataset that states a RAS system with that description
is ALS through the import and is turned by 90 degrees here.
The converter writes no such description today,
and reading it here is a follow-up if it ever does.
A store that declares no positions leaves `chanlocs` as labels alone, and has no `locations` record.
Either way, each `chanlocs` entry gets `type` from the group's `channel_type`.
A channel with no `channel_type`, or one that is null, blank, `n/a` or `nan`, is `''`:
EEGLAB keeps an untyped `chanlocs.type` empty, so a type-based selection such as `pop_select(eeg, chantype=["EEG"])` does not pick it (`eeg_decodechan` matches the type exactly).
A type the group did declare is kept, so one untyped channel does not drop the ECG beside it.
`to_mne_raw` is where an empty type becomes `eeg`.
It maps declared types with the set `mne.create_info` accepts
(`EOG` to `eog`, `ECG` to `ecg`, `EMG` to `emg`, `MISC` to `misc`, `STIM` to `stim`).
BIDS names that are not themselves MNE types follow MNE-BIDS:
`HEOG` and `VEOG` to `eog`, `TRIG` to `stim`, `TEMP` to `temperature`,
and the NIRS names to `fnirs_cw_amplitude`, `fnirs_od`, `hbo` and `hbr`.
A declared type still outside that set, such as `EKG`, becomes `misc`.
Passing `ch_types` still overrides this, and a value MNE does not accept raises from `to_mne_raw`.
`read_window` makes no request for the store root;
a caller that reads windows itself reads the attributes once per store with
`read_electrode_attributes` and sets them with `dataclasses.replace(window, electrodes=...)`.

## Channel units

`to_eeg` gives `data` in microvolts, and converts each channel by the unit that channel states.
A recording can hold EEG in V beside a mastoid channel in uV and a trigger in `Boolean`:
`window.unit` is then None, because no one unit describes every row,
and `window.units` has the stated unit of each.

- A channel in V, mV or uV (also spelled with U+00B5 or U+03BC) is scaled to microvolts.
- A channel in any other unit (`Boolean`, `DegC`, `%`, `bpm`) keeps its values.
- A voltage in another prefix or spelling (`nV`, `uv`, `milli volts`, `uVrms`, `mV DC`, `[mV]`) is refused on a channel typed EEG or untyped,
  with a `ValueError` that names the channel and the unit, and `estimate_units` does not change that.
  On a channel of another type it keeps its values.
- A channel with no unit (null, blank, `n/a`, `nan`, `none`, `unknown` or the like) keeps its values too, unless its type is EEG or it has no type.
  Those are refused with a `ValueError` that names them, because their amplitude would be unknown.
  A window you build yourself with neither `unit` nor `units` states none on every channel.

To correct the units of a window, set `units` to one unit per channel
with `dataclasses.replace(window, unit=None, units=...)`.
A `unit` that states something, such as `uV`, speaks for every channel and wins over `units`,
so it must be cleared for `units` to apply.

`estimate_units=True` estimates a unit for the refused ones instead:

```python
eeg = to_eeg(window, dataset_id=dataset_id, store=store_path, index_digest=digest, estimate_units=True)
eeg["etc"]["nemar"]["units"]["estimate"]  # {"unit": "V", "spread_uv": 10.7, "channels_used": 32}
```

They share one estimate, made from the size of the signal within one second.
Each channel is cut into seconds, and an incomplete last one is dropped.
The spread of a second is 1.4826 times the median absolute deviation from its own median,
and the channel's spread is the median over its seconds that have at least half their samples finite.
Measuring within a second keeps slow drift out: over a whole recording,
drift can be large enough to make volts look like millivolts.
Flat channels are left out.
The unit chosen is the one of V, mV and uV that puts the median over the channels nearest 20 microvolts on a log scale.
An answer outside 0.6 to 600 microvolts is refused.
So is a window shorter than one second, and one whose channels are all flat or have too few finite samples.

What a refused estimate does depends on the other channels.
If another EEG or untyped channel states V, mV or uV, only the channels without a unit are affected:
they keep their values, with the factor None and the source `estimate_refused`, so leave them out before you use the amplitudes.
A respiration or marker channel typed EEG beside EEG in uV is the usual case.
If none does, the scale of the EEG itself is unknown, and `to_eeg` raises `ValueError`.

The estimate is a judgment from size alone, and there are things it cannot tell:

- It trusts the channel types.
  A respiration or event-marker channel that a dataset types as EEG joins it, as in `nm000185`.
- It assumes that the true spread is within 0.6 to 600 microvolts.
  EEG outside that range is refused, or read as the next unit, which is wrong by 1000:
  700 microvolts stored in V looks the same as 0.7 microvolts stored in mV.
  Channels that are nearly silent but not flat can cause the same error when they are the majority.

Read the record before you trust the amplitudes.

`etc["nemar"]["units"]["channels"]` lists, for each channel, its `label`, the unit `stated`,
the `factor` applied (None when the values were kept) and the `source` of that factor (`stated`, `estimated`, `estimate_refused` or `none`).
The `units` record is there only when the channels state different units or an estimate ran.
A window in which no channel is a voltage is refused.
`to_mne_raw` still needs every channel to share one voltage unit.

## In a runtime that owns the network

In a plain Pyodide, reads go through `pyodide.http.pyfetch`.
`PyfetchTransport(timeout_s=60)` aborts the browser fetch if the response headers
and the body have not both arrived within `timeout_s` seconds.
A sandboxed runtime may remove that module and offer its own client instead,
one that enforces what executed code is allowed to reach.
The runtime registers a transport over that client once, before any reader code runs,
and everything above works unchanged:

```python
import eegprep_lean

# `client` is the host's: awaited as client(url, headers=...), returning (status, body)
eegprep_lean.set_default_transport(eegprep_lean.FetchTransport(client))
```

`FetchTransport` sends `Range` and no other header,
and accepts only a `2xx`:
any other status is a `TransportError`, a redirect included, since it follows none,
and so is a range request answered in full.
It does not set a deadline; that stays with the host's client.
A request the host refuses must raise rather than answer with a status of its own,
because the store reads 403, 404 and 416 as a key that does not exist.
An explicit `transport=` argument still wins over the registered default,
and `set_default_transport(None)` restores platform selection.

## Five things that will surprise you

**Everything that touches the network is `async`, and there is no synchronous wrapper.**
Not a style choice.
Zarr's synchronous API starts an IO thread, Pyodide's main thread cannot start one, and
the resulting `RuntimeError: can't start new thread` names neither zarr nor the browser.
Offering a synchronous wrapper would mean starting the loop that cannot be started.

**Reads go through `zarr.nemar.org`, and never through the bucket.**
The index also publishes `data_base`, naming where the bytes physically sit today.
This package does not follow it.
`zarr.nemar.org` is the contract; the redirect behind it is an implementation detail that
is allowed to move, and a client holding the bucket URL is holding something that was
never promised to keep working, while making its reads invisible to the archive serving
them.

**Plotting never touches `matplotlib.pyplot`.**
pyplot selects a backend when it is imported, and in a browser that backend wants the
DOM.
The object-oriented `Figure` API needs none, and it is the shape the browser case wants
anyway: a PNG to hand to the page rather than a window to show.
A test asserts pyplot stays unimported, in a subprocess, because that failure is
invisible natively and fatal in Pyodide.

**The unit is on the channel group, not on the array.**
The level-0 array declares its conversion, `physical = digital * scale + offset`, per
channel, but not the unit that conversion produces,
so reading only the array leads to the conclusion that units are unknowable.
They are not.
The channel group lists every channel with its own `label` and `unit`, and `read_window`
reads them, so a window says what it is measured in and what its channels are called.
`window.units` has each channel's own.
`window.unit` is set only when every channel in the window agrees on one,
because the store contract says to read the unit from the channel rather than from the
modality,
and magnetoencephalography is a Tesla-based unit rather than a voltage.

**Level 0 is not always the rate the recording was acquired at.**
The store resamples it to `min(native rate, modality cap)`,
and the cap for electroencephalography is 250 Hz,
so `nm000103` was recorded at 500 Hz and arrives here at 250.
`Window.original_rate` says so, and a plot puts it in the title.
Large offsets are normal: level 0 is raw signal before referencing or filtering.

## Tests

```bash
pytest -m "not network"   # offline, against a captured real index document
pytest -m network         # reaches zarr.nemar.org
```

Each extra is also tested on its own in CI, not only together,
because `window.py` imports zarr inside `read_window` rather than at module scope so the
`plot` tier stands alone;
a stray module-scope import would otherwise surface only in a browser.
The network tier runs on a schedule in `lean-live.yml` rather than on pull requests,
so an outage at the archive cannot turn an unrelated pull request red.

The network tier is not optional coverage.
What is under test is conformance to a contract another team serves, so a stand-in that
always agrees with this reader would prove nothing about it.

[adr0069]: https://github.com/nemarOrg/nemar-cli/blob/main/.context/decisions/0069-the-browser-runtime-is-its-own-package-and-eegprep-stays-whole.md
[contract]: https://github.com/nemarOrg/nemar-cli/blob/main/.context/eegprep_lean_contract.md
