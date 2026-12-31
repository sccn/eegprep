# STD_READPAC - Read STUDY PAC caches

`std_readpac` returns explicit EEGPrep-owned `pacdata` caches from
`STUDY.changrp` or `STUDY.cluster`.

The cache must include `pacdata`, `pactimes`, and `pacfreqs`. EEGPrep does not
interpret external PAC or LIMO sidecar files as native cache data. Use
`timerange`, `freqrange`, `channels1`, and `channels2` to slice cached channel
PAC results.

After you remove or reorder datasets, `std_readpac` returns the stored rows
in the current STUDY order. If you add or replace a dataset, or remove one
of several datasets with the same identity, `std_readpac` raises an error.
Run `std_pac` again in those cases.

Channels whose PAC was computed with different options also raise an error
when read together. Read them separately or run `std_pac` again on all of
them.

See also: STD_PAC, STD_PACPLOT
