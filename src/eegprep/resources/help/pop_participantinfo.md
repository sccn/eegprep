# POP_PARTICIPANTINFO - Edit BIDS participant metadata

`pop_participantinfo` attaches BIDS participant metadata to an EEG or STUDY
dictionary.

Usage:

```python
from eegprep.plugins.EEG_BIDS.bids_tools import pop_participantinfo

EEG, com = pop_participantinfo(EEG, participant_id="sub-01")
```

`pop_participantinfo(EEG, gui=True)` opens a dialog whose first field is the subject code, then
Gender, Age, Group, head circumference, and artefact description. The subject
code is required. Keyword arguments skip the dialog. Values are stored under
`target["etc"]["bids"]["participant"]`.

See also: POP_TASKINFO, POP_EVENTINFO, POP_EXPORTBIDS
