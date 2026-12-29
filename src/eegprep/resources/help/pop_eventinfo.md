# POP_EVENTINFO - Edit BIDS event metadata

`pop_eventinfo` attaches BIDS event metadata to an EEG or STUDY dictionary.

`pop_eventinfo(EEG, gui=True)` opens a dialog for the `onset`, `duration`, `sample`,
`value`, `trial_type`, `stim_file`, and `response_time` descriptions. Export uses
the same long names and descriptions in `*_events.json` even for fields absent
from `events.tsv`. The default unit for onset, duration and response time is `second`.

OK saves only overrides and custom fields in `target["etc"]["bids"]["event"]`.
Each saved row replaces the defaults for that field. Export writes units as
entered, with the prefix in front, such as `second` or `millisecond`. To get the
symbols that BIDS recommends, enter `s` and `m`. Cancel discards edits.

Keyword arguments skip the dialog. The function returns the updated target
and a history command.

Usage:

```python
from eegprep.plugins.EEG_BIDS.bids_tools import pop_eventinfo

EEG, com = pop_eventinfo(EEG, trial_type="stim")
```

This action edits metadata only; it does not import or export event tables.

See also: POP_TASKINFO, POP_PARTICIPANTINFO, POP_EXPORTBIDS
