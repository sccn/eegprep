# pop_chanplot

Plots precomputed STUDY channel or component measures.

```python
STUDY, com, fig = pop_chanplot(STUDY, ALLEEG, channels=[1], return_com=True)
STUDY, com, fig = pop_chanplot(
    STUDY,
    ALLEEG,
    components=[1],
    measure="erp",
    mode="components",
    return_com=True,
)
```

`pop_chanplot` reads cached measures from `STUDY.changrp` for channels and the
parent `STUDY.cluster` entry for components. Run `pop_precomp` first for
spectra, ERSP, ITC, and component measures. When called from a script without
`gui=True`, ERP channel plots can still fall back to loaded epoched `ALLEEG`
datasets when no cache is present.

In the dialog, each enabled plot button opens a figure at once on top of the
window while the dialog stays open so you can open several figures in sequence.
**Ok** closes the dialog and records one `pop_chanplot` history line per plot,
and **Cancel** records no history while keeping already opened figures open. The
right column buttons currently plot the same average across subjects as the left
column buttons.

Supported measures are ERP, spectrum, ERSP, and ITC. For ERP and spectrum
curves, the y axis uses `uV` when no contributing sensor is MEG. If all
contributing sensors are MEG and share a known unit, the axis uses that unit.
The label uses `unit` for mixed EEG and MEG sensors, differing MEG units,
or missing or unknown MEG units.

Component plotting is parent-cluster based until Phase 5c adds preclustering,
clustering, and cluster editing.

Use `std_erpplot`, `std_specplot`, `std_erspplot`, and `std_itcplot` for direct
script-level access to the same cached measure plotting helpers.

When scripting, pass `plot='off'` to build the figure without opening a window; the default `plot='on'` displays it.
