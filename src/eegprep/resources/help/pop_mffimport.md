# Import an EGI MFF recording

`pop_mffimport` reads an EGI `.mff` folder. For segmented recordings with equal length epochs, the importer uses `epochs.xml` to locate each trial and adjust event times. It skips pauses and keeps every recorded sample, even when `categories.xml` lists a shorter duration.

Continuous recordings stay continuous. When a continuous recording was paused, the gap between two `epochs.xml` epochs is removed and a `boundary` event marks the cut, with the gap length in samples as its duration. Event codes from the MFF event tracks become events and are never added as EEG channels.

When `coordinates.xml` is present, electrode positions keep the units of the file. EEG channels use the sensor number as their label, for example `E257` for sensor 257. The reference sensor sets `ref` for the dataset and each EEG channel. Fiducials are stored in `chaninfo.nodatchans`.

Choose the event field to use as the event type. The default is `code`. Cancel closes the dialog and does not change the current dataset.

Events that share a latency stay in file order. Each track event includes `begintime`, `classid` (`EVNT` when the file omits it), `relativebegintime`, `mffkeys` (`[cel#: 1, ...]`), `mffkeysbackup`, `status`, and `urevent`. A clock latency is the exact microsecond difference between the event time and the recording time, times the sampling rate. EEGLAB's `mff_decodetime` reports a different sample count; that difference is described in the migration notes.

The import dialog lists the event fields present in the recording. Select several fields to join their values with underscores, or retain the default code field.

## Replaying an import

`pop_mffimport(filename, typefield=None, savedata=0, correctevents=0)` accepts one folder or a list or tuple of folders. One folder returns one dataset. Several folders return a list of datasets in the same order. The selected event fields apply to every recording.

The EEGLAB history line `EEG = pop_mffimport({'seg.mff'},{'code','label'},0,0);` joins the code and label. The equivalent Python call is `EEG = pop_mffimport(["seg.mff"], ["code", "label"], 0, 0)`.

Set `savedata=1` to save a sibling `.set` file for each recording. Set `correctevents=1` to replace characters with codes above 128 in event XML with spaces. Unlike EEGLAB, EEGPrep does this in memory and leaves the original files untouched.
