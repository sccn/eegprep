# Import an EGI MFF recording

`pop_mffimport` reads an EGI `.mff` folder. Segmented recordings stay as epochs when the epochs in `epochs.xml` have the same length. If their lengths differ, the importer warns and reads the recording as continuous data without category events.

For continuous data, the importer removes gaps between epochs. A `boundary` event marks each gap and gives its duration in samples. Adjacent epochs have no boundary. Synthetic stimulus channels (`stm+`, `resp`, `fbk+`, `LRND`) are not kept as EEG channels.

Choose the event field to use as the event type. The default is `code`. Cancel closes the dialog and does not change the current dataset.

Events that share a latency stay in file order. Each track event includes `begintime`, `classid` (`EVNT` when the file omits it), `relativebegintime`, `mffkeys` (`[cel#: 1, ...]`), `mffkeysbackup`, `status`, and `urevent`. A clock latency is the exact microsecond difference between the event time and the recording time, times the sampling rate. EEGLAB's `mff_decodetime` reports a different sample count; that difference is described in the migration notes.

The import dialog lists the event fields present in the recording. Select several fields to join their values with underscores, or retain the default code field.
