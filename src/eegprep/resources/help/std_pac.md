# STD_PAC - STUDY phase-amplitude coupling

For one EEG dataset, `std_pac` returns `(pacdata, times, freqs, parameters)`.
One pair gives `(frequencies, times)`. Multiple channel or component pairs
give `(amplitude sources, phase sources, frequencies, times)`. The default
PAC is complex. Use `np.angle(pacdata)` for preferred phase in radians and
`np.abs(pacdata)` for magnitude. Correlations keep their sign.

The parameters include `wavelet`, `freqs2`, `wavelet2`, forwarded options
and the full `times` and `freqs` before range selection. MAT output keeps
the dataset result. JSON stores magnitudes with both source axes.

For a STUDY, `std_pac` caches magnitudes in `pacdata` with `pactimes`,
`pacfreqs` and `pacchannels2` under `STUDY.changrp` for `std_readpac`
and `std_pacplot`. Compute PAC on each dataset to obtain phase.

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
