# POP_TASKINFO - Edit BIDS task metadata

`pop_taskinfo` attaches BIDS task metadata to an EEG or STUDY dictionary.

Usage:

```python
from eegprep.plugins.EEG_BIDS.bids_tools import pop_taskinfo

EEG, com = pop_taskinfo(EEG, TaskName="rest")
```

`pop_taskinfo(EEG, gui=True)` opens a dialog for the dataset name, task name, README,
task description, instructions, authors, references, Cognitive Atlas and CogPO
identifiers, institution, cap, reference, ground, montage, amplifier, filters,
and line frequency. Keyword arguments such as `TaskName="rest"` skip the dialog.
Values are stored under `target["etc"]["bids"]["task"]`.

See also: POP_PARTICIPANTINFO, POP_EVENTINFO, POP_EXPORTBIDS

Choose **Show README template** to edit a starter outline. Choose Ok to place it in the README field.
