POP_SUBCOMP - Remove ICA components from EEG data.

Usage:

    EEG = pop_subcomp(EEG, components)
    EEG = pop_subcomp(EEG, [])
    EEG, command = pop_subcomp(EEG, components, return_com=True)

Inputs:

- `EEG`: EEGPrep/EEGLAB-style dataset with an ICA decomposition.
- `components`: 1-based component numbers to remove. Use `[]` or omit the argument to remove components flagged in `EEG.reject.gcompreject`.
- `keepcomp`: set to `1` to keep the supplied components and remove all others.

Graphical interface:

In the manual component dialog, the first field lists components to remove.
The second field lists components to retain
and overrides the removal field when filled.

If you select multiple datasets and none has components flagged for rejection,
EEGPrep asks you to flag components first. It returns without opening the
component dialog, changing the datasets, or recording a history command.

If you select several datasets and at least one component is flagged,
EEGPrep asks whether to remove the flagged components. **Cancel** changes
nothing. **Yes** removes each dataset's flagged components. If a dataset's
flags are all false, EEGPrep rebuilds its data from all its components.

Behavior:

- ICA weights and sphere matrices must already be present.
- Data are projected back using the remaining components.
- With `[]`, a missing or empty `gcompreject` leaves the dataset unchanged.
  If the vector contains only false values, EEGPrep still rebuilds the data
  from all components.
- On one dataset, retaining every component leaves the dataset unchanged.
- When no reconstruction occurs in these cases, the console keeps the saved
  status and adds no history command.
- After reconstruction, EEGPrep appends " pruned with ICA" to the set name
  and clears ICA activations and all rejection marks.
- With `plotag=1`, EEGPrep opens a before/after scrolling browser: black traces
  show the original channel data and red `data2` traces show the data after
  removing the selected components.
