# STD_READPAC - Read STUDY PAC caches

`std_readpac` returns explicit EEGPrep-owned `pacdata` caches from
`STUDY.changrp` or `STUDY.cluster`.

The cache must include `pacdata`, `pactimes`, and `pacfreqs`. EEGPrep does not
interpret external PAC or LIMO sidecar files as native cache data. Use
`timerange`, `freqrange`, `channels1`, and `channels2` to slice cached channel
PAC results. In `std_readpac`, `channels2` accepts phase channel
labels from `ALLEEG` or channel numbers starting at 1.

A cache computed from other datasets (after a dataset was removed, replaced,
or reordered) raises an error. Run `std_pac` again to update it.

Channels whose PAC was computed with different options also raise an error
when read together. Read them separately or run `std_pac` again on all of
them.

See also: STD_PAC, STD_PACPLOT
