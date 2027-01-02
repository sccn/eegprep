# STD_PAC - STUDY phase-amplitude coupling

`std_pac` computes EEGPrep-owned PAC caches for single EEG datasets or STUDY
channel workflows.

For a single dataset, it returns PAC magnitude arrays, output times,
amplitude-frequency values, and the parameter contract. For a STUDY, it stores
`pacdata`, `pactimes`, `pacfreqs`, and `pacchannels2` under `STUDY.changrp` so
`std_readpac` and `std_pacplot` can read the cache.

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

For channel PAC on one dataset, `rmcomps=[1, 3]` removes ICA components 1
and 3 before `interp` restores missing channels by spherical interpolation.
Pass channel locations to `interp`, for example the original `EEG["chanlocs"]`
saved before dropping a channel. Recorded channels omitted from the list
are kept. If the list contains the same channel labels as the dataset,
`interp` keeps the recorded positions and samples even if the coordinates
in the list differ.

Channel numbers start at 1 and refer to the input dataset. Use a label to
select a restored channel. If the template lists FZ and the dataset has
Fz, either spelling selects the recorded channel. Component signals ignore
both options, even when selected by default. The input dataset is unchanged.

STUDY calls support channel PAC only and reject both options. Remove
components or interpolate channels before computing STUDY PAC.

See also: PAC, PAC_CONT, STD_READPAC, STD_PACPLOT
