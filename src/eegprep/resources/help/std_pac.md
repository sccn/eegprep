# STD_PAC - STUDY phase-amplitude coupling

`std_pac` computes EEGPrep-owned PAC caches for single EEG datasets or STUDY
channel workflows.

For a single dataset, it returns PAC magnitude arrays, output times,
amplitude-frequency values, and the parameter contract. For a STUDY, it stores
`pacdata`, `pactimes`, `pacfreqs`, and `pacchannels2` under `STUDY.changrp` so
`std_readpac` and `std_pacplot` can read the cache.

On a single dataset, `std_pac(EEG, channels1="F3")` pairs F3 amplitude
with the phase of every channel. Selecting channels on either side uses all
channels on the omitted side. Selecting components on either side uses all
components on the omitted side. With no selectors, both sides use all ICA
components if available, or all channels otherwise.

On a STUDY, amplitude and phase channels are matched across datasets by label.
Numeric channel selections start at 1 in the merged montage from
`eeg_mergelocs`. If a selected channel is missing from any dataset, or if a
dataset repeats a channel label, `std_pac` raises an error naming the channel
and datasets. Run `std_interp` first or select channels present in every
dataset.

If the amplitude and phase time grids differ after applying `subwin`, they
must share at least 10 points. Identical grids and later `timerange` selections
can be shorter. To request a common grid, pass times in milliseconds that
both wavelets can use, for example `timesout=[8, 16, 24, 32, 40]`.

A stored STUDY PAC is reused only when it was computed from the same datasets
in the same order. Otherwise it is computed again. Use `recompute='on'` after
changing a dataset in memory under the same name.

It is also reused only for the same options, phase channels, `timerange` and
`freqrange`. A change of any of them computes the PAC of the requested
channels again. Run `std_pac` again on any STUDY that already holds PAC
computed from differing montages. Until `std_pac` runs again, `std_readpac`
still returns the old rows.

STUDY PAC currently supports channel workflows. Component-cluster PAC and
implicit interpolation/ICA-component removal remain explicit boundaries; run
the relevant preprocessing step before computing PAC.

See also: PAC, PAC_CONT, STD_READPAC, STD_PACPLOT
