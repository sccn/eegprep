# POP_BIOSIG

Choose **File > Import data > Using the BIOSIG interface**. If BioSig is missing, accept the installation prompt or select BioSig in the Extension Manager. Scripts use the same reader.

```python
EEG = pop_biosig("recording.edf")
EEG, com = pop_biosig("recording.bdf", channels=[1, 2], blockrange=[30, 60], return_com=True)
```

The time range is in seconds and excludes its end. Channel indices start at 1. Reference indices refer to the loaded channels after removal of the marker channel. BioSig reads the recording into memory. The script option `memorymapped="on"` moves the resulting data into a temporary mapping.

EDF and BDF return values in the file's physical units. Choose **Import uncalibrated data** for the stored digital counts. Clearing **Force continuous data when data is stored in blocks** imports one epoch per complete file record. A time range used in this mode must start and end on record boundaries.

If an EDF or BDF header gives a length that disagrees with the number of
signals, `pop_biosig` warns that the file may be corrupted. It reads data
from the offset in the file. Check the signals and event times before analysis.

Without a BioSemi Status channel, `pop_biosig` converts the last channel
to events if its label and values indicate triggers. Set `importevent="off"`
to keep that channel as data.

For BioSemi files, `bdfeventmode` accepts 1 through 8 and 99. Its default, 4, uses rising edges of the lower 16 Status bits. Triggers remain available when the channel list excludes Status. Set `importevent="off"` to suppress marker events or `rmeventchan="off"` to keep the Status samples. EDF+ annotations have their own switch, `importannot`. Discontinuous EDF+D and BDF+D files join their data records and place a boundary event at each gap of at least one sample.

BioSig disables overflow detection for EDF and BDF. Its Python binding always reads GDF in calibrated units with overflow detection enabled. It can return NaN at GDF digital limits. The window therefore has no overflow checkbox, and **Import uncalibrated data** is greyed for GDF files. Scripts may still pass `overflow`, as in EEGLAB.

See also POP_IMPORTDATA and POP_LOADSET.
