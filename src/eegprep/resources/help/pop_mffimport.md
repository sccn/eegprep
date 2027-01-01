# Import an EGI MFF recording

`pop_mffimport` reads an EGI `.mff` folder. For segmented recordings with equal length epochs, the importer uses `epochs.xml` to locate each trial and adjust event times. It skips pauses and keeps every recorded sample, even when `categories.xml` lists a shorter duration.

Continuous recordings stay continuous. When a continuous recording was paused, the gap between two `epochs.xml` epochs is removed and a `boundary` event marks the cut, with the gap length in samples as its duration. Event codes from the MFF event tracks become events and are never added as EEG channels.

When `coordinates.xml` is present, electrode positions keep the units of the file. EEG channels use the sensor number as their label, for example `E257` for sensor 257. The reference sensor sets `ref` for the dataset and each EEG channel. Fiducials are stored in `chaninfo.nodatchans`.

Channels and fiducials keep their sensor names in `description` and their numeric IDs in `identifier` (0 if omitted). For example, channel `E257` may have the name `VREF`.

`urchanlocs` keeps all original sensors, including fiducials, with the nose along +Y as in the file. In `chanlocs`, the nose points along +X. Align these axes before using the original positions for interpolation.

Choose the event field to use as the event type. The default is `code`. Cancel closes the dialog and does not change the current dataset.

Events that share a latency stay in file order. Each track event includes `begintime`, `classid` (`EVNT` when the file omits it), `relativebegintime`, `mffkeys` (`[cel#: 1, ...]`), `mffkeysbackup`, `status`, and `urevent`. A clock latency is the exact microsecond difference between the event time and the recording time, times the sampling rate. EEGLAB's `mff_decodetime` reports a different sample count; that difference is described in the migration notes.

The import dialog lists the event fields present in the recording. Select several fields to join their values with underscores, or retain the default code field.
