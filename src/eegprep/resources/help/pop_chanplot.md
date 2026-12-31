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

Supported measures are ERP, spectrum, ERSP, and ITC. Component plotting is
parent-cluster based until Phase 5c adds preclustering, clustering, and cluster
editing.

Use `std_erpplot`, `std_specplot`, `std_erspplot`, and `std_itcplot` for direct
script-level access to the same cached measure plotting helpers.

When scripting, pass `plot='off'` to build the figure without opening a window; the default `plot='on'` displays it.

For power relative to a baseline, ERSP colorbars show dB on the log scale
and `ratio to baseline` on the linear scale (`scale="abs"`). The label `std.`
indicates z scores. With `baseline=np.nan` and `trialbase="off"`, raw EEG
power reads `10*log10(µV²)` on the log scale and `µV²` on the linear scale.
For MEG, the label uses the recorded unit of the selected sensors or ICA
inputs. Mixed or unknown units appear as unit². ITC colorbars read ITC.
Recompute older ERSP caches to save the power settings.
