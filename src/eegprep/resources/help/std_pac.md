# STD_PAC - STUDY phase-amplitude coupling

`std_pac` computes EEGPrep-owned PAC caches for single EEG datasets or STUDY
channel workflows.

For a single dataset, it returns PAC magnitude arrays, output times,
amplitude-frequency values, and the parameter contract. For a STUDY, it stores
`pacdata`, `pactimes`, `pacfreqs`, and `pacchannels2` under `STUDY.changrp` so
`std_readpac` and `std_pacplot` can read the cache.

For a single dataset named `S1.set`, `std_pac` writes `S1.datpac` for
channel pairs or `S1.icapac` for component pairs beside the dataset.
Use `outputfile` to supply a path without the extension. If neither name
is set, the function returns the result without writing a file.

Each call replaces the file with the requested pairs. The file keeps the
full time and frequency grid, including complex values for methods that
produce them. Only the returned values are limited by `timerange` and
`freqrange`. EEGLAB can reuse the file when the options and input signals
match. EEGPrep recomputes the result on each single dataset call.

If the amplitude and phase time grids differ after applying `subwin`, they
must share at least 10 points. Identical grids and later `timerange` selections
can be shorter. To request a common grid, pass times in milliseconds that
both wavelets can use, for example `timesout=[8, 16, 24, 32, 40]`.

A stored STUDY PAC is reused only when it was computed from the same datasets
in the same order. Otherwise it is computed again. Use `recompute='on'` after
changing a dataset in memory under the same name.

It is also reused only for the same options, phase channels, `timerange` and
`freqrange`. A change of any of them computes the PAC of the requested
channels again.

STUDY PAC currently supports channel workflows. Component-cluster PAC and
implicit interpolation/ICA-component removal remain explicit boundaries; run
the relevant preprocessing step before computing PAC.

See also: PAC, PAC_CONT, STD_READPAC, STD_PACPLOT
