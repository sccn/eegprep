# STD_READPAC - Read STUDY phase-amplitude coupling

To read component PAC saved by EEGLAB, supply the amplitude cluster first
and the phase cluster second. To read from disk even when the first cluster
has an EEGPrep PAC cache, use

```python
STUDY, data, times, freqs = std_readpac(
    STUDY, ALLEEG, clusters1=1, clusters2=2, forceread="on"
)
```

EEGPrep reads each shared subject's `.icapac` file beside the `.set` file.
By default, only a nonempty EEGPrep array in the first cluster's `pacdata`
takes precedence. If `pacdata` is empty or contains EEGLAB cells, EEGPrep
reads the file. The file reader preserves complex values and returns
`data[0]` with shape
`(pairs, frequencies, times)`, even for a single pair or a single amplitude
frequency. Subjects follow `STUDY.subject` order. The amplitude component
varies fastest. Use `onepersubj="on"` for one mean per subject.
Use `timerange` in ms and `freqrange` in Hz to select samples.

Both clusters need `setinds` and `allinds` for a single condition and group.
Each shared subject must use the same single dataset in both clusters.
Subject names must match exactly. Files must have the same parameters,
frequencies and number of time points. Times may differ by less than one
sample. The first file supplies the time axis. Missing pairs raise an error.
EEGPrep does not compute, write or cache these pairs and does not read
channel `.datpac` files.

Channel reads use the cache on `STUDY.changrp`. A cache must include
`pacdata`, `pactimes`, and `pacfreqs`. Use `timerange`, `freqrange`,
`channels1`, and `channels2` to slice cached channel PAC results.

A cache computed from other datasets (after a dataset was removed, replaced,
or reordered) raises an error. Run `std_pac` again to update it.

Channels whose PAC was computed with different options also raise an error
when read together. Read them separately or run `std_pac` again on all of
them.

See also: STD_PAC, STD_PACPLOT
