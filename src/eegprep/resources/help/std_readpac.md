# STD_READPAC - Read STUDY PAC caches

`std_readpac` returns explicit EEGPrep-owned `pacdata` caches from
`STUDY.changrp` or `STUDY.cluster`.

The cache must include `pacdata`, `pactimes`, and `pacfreqs`. EEGPrep does not
interpret external PAC or LIMO sidecar files as native cache data. Use
`timerange`, `freqrange`, `channels1`, and `channels2` to slice cached channel
PAC results.

A cache computed from other datasets (after a dataset was removed, replaced,
or reordered) raises an error. Run `std_pac` again to update it.

Channels whose PAC was computed with different options also raise an error
when read together. Read them separately or run `std_pac` again on all of
them.

For channel targets (`channels` or `channels1`), the phase option is
`channels2`. For cluster targets (`clusters` or `clusters1`), it is
`clusters2`. A mismatched option raises an error. Empty phase options are ignored.

See also: STD_PAC, STD_PACPLOT
