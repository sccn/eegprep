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

After you reopen a STUDY, plot buttons use the measure files beside the
datasets. You can also plot results held in memory. If no channel ERP
is available, a script can plot the loaded epochs directly. Run pop_precomp
to create missing measures.

In the dialog, each enabled plot button opens a figure at once on top of the
window while the dialog stays open so you can open several figures in sequence.
**Ok** closes the dialog and records one `pop_chanplot` history line per plot,
and **Cancel** records no history while keeping already opened figures open. The
right column buttons currently plot the same average across subjects as the left
column buttons.

You can plot ERPs, spectra, ERP images, ERSP and ITC. Component plots use
the parent cluster.

Use `std_erpplot`, `std_specplot`, `std_erspplot`, and `std_itcplot` for direct
script-level access to the same cached measure plotting helpers.

When scripting, pass `plot='off'` to build the figure without opening a window; the default `plot='on'` displays it.
