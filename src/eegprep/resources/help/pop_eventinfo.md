# POP_EVENTINFO - Edit BIDS event metadata

`pop_eventinfo` attaches BIDS event metadata to an EEG or STUDY dictionary.

`pop_eventinfo(EEG, gui=True)` opens a dialog for the `onset`, `duration`, `sample`,
`value`, `trial_type`, `stim_file`, and `response_time` descriptions. Keyword
arguments skip the dialog. Values are stored under `target["etc"]["bids"]["event"]`.
The function returns the updated target and a history command.

The initial row order is `duration`, `sample`, `trial_type`, `response_time`,
`stim_file`, `onset`, then `value`. Only `value` maps to `type` by default.
The read-only sources `latency` for sample and `From sample` for onset
explain how timing is derived. The other source cells start blank.

Levels shows `n/a` for duration, sample and onset. Replace `Click to specify below`
in other Levels cells with labels such as `1=first, 2=second`. OK saves edits
and leaves the prompts out of the metadata.

Usage:

```python
from eegprep.plugins.EEG_BIDS.bids_tools import pop_eventinfo

EEG, com = pop_eventinfo(EEG, trial_type="stim")
```

This action edits metadata only; it does not import or export event tables.

See also: POP_TASKINFO, POP_PARTICIPANTINFO, POP_EXPORTBIDS
