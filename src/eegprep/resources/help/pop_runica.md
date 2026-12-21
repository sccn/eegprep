POP_RUNICA - Run ICA decomposition on an EEG dataset.

Usage:

    EEG = pop_runica(EEG)
    EEG = pop_runica(EEG, 'icatype', 'runica', ...)
    EEG, command = pop_runica(EEG, 'icatype', 'picard', return_com=True)

Inputs:

- `EEG`: EEGPrep/EEGLAB-style dataset or list of datasets.
- `'icatype'`: ICA backend. EEGPrep supports:
  - `'runica'`: EEGLAB-style Infomax / Extended Infomax.
  - `'picard'`: Picard ICA through EEGPrep's `eeg_picard` wrapper.
  - `'runamica15'` or `'amica'`: AMICA through EEGPrep's `eeg_amica` wrapper. AMICA requires an available AMICA binary.
  - `'pamica'`: AMICA computed by the `pamica` package (`pamica.AMICA(backend='torch').fit`), through EEGPrep's `eeg_pamica` wrapper, not by EEGLAB's AMICA binary. It needs no binary; install it with `pip install "eegprep[pamica]"`.
- `'options'`: key/value options passed to the selected backend.
  For Picard, `{'seed': 42}` selects a reproducible random starting point;
  without a seed or `w_init`, initialization uses the identity matrix.
  An explicit `w_init` matrix takes precedence over the seed.
  For pAMICA, options are `eeg_pamica` keywords such as `max_iter`, `n_mix`, `seed` (default 5489), `block_size`, `threads` (default 1) and `pcakeep`.
  `threads` is the torch intra-op and NumPy and SciPy BLAS and OpenMP count for that fit. The record stores the count those pools actually used.
  A setting not passed takes eegprep's `runamica15` default (`_AMICA_DEFAULTS`), which differs from EEGLAB's `runamica15.m` in places.
  The run is recorded in `EEG.etc.pamica`, with the `pamica` version, `backend` and `pipeline`, and the settings that reproduce it.
  The same seed, data, settings and versions give bit-identical weights in float64 on the CPU with one thread, on one machine; that is pamica's promise.
  A comparison with `runamica15` is informational, because the AMICA binary seeds its random start from the clock.
- `'chanind'`: one-based channel indices, channel labels, or channel types used for ICA.
- `'reorder'`: `'on'` or `'off'`; reorder components by descending activation variance. Default is `'on'`.
- `'dataset'`: one-based dataset indices to process when `EEG` is a list of datasets. Default is all datasets.
- `'concatenate'`: for a list of datasets, `'on'` runs one ICA on concatenated data and copies the decomposition back to each dataset. Default is `'off'`.
- `'concatcond'`: for a list of datasets, `'on'` concatenates datasets that share the same subject and session. Datasets without subject/session metadata are grouped together.

Graphical interface:

Calling `pop_runica(EEG)` opens an EEGLAB-style dialog with:

- An ICA algorithm list.
- A command-line options field.
- A component-reordering checkbox.
- Channel type/index selection controls.
- For multiple datasets, a dataset selector and concatenate controls.

When `pop_runica` is started from the main EEGPrep GUI, the ICA computation
runs behind an indeterminate progress dialog so the window can continue
repainting while the decomposition is being computed.

Behavior:

- Supplying a non-default `icatype` programmatically, for example
  `pop_runica(EEG, icatype='picard')`, runs the selected backend directly
  instead of opening the GUI. Unsupported standalone backends therefore fail
  clearly from the command path instead of opening a dialog first.
- For `runica`, an omitted `pca` uses the estimated data rank when that rank
  is lower than the number of selected channels. The estimate uses the first
  3000 frames and the smaller of the matrix rank and the number of covariance
  eigenvalues above `1e-7`. The history command records the `pca` value that
  was used. An explicit `pca`, including a negative value, is left unchanged.
  The dialog applies this estimate directly; pass `pca` to choose another
  count. A direct `runica` call does not reduce rank, and its sphering matrix
  is not meaningful on an average-reference null direction. The reduced
  reconstruction is the PCA projection of the data. On the average-referenced
  tutorial recording it stays within 5.4e-13 of that projection. EEGLAB's
  scaled `icawinv * icaweights * icasphere * data` leaves its own projection
  by 5.7e-8.
  Before training, `runica` makes the first entry of largest magnitude on
  each PCA axis positive. This keeps eigenvector sign choices from affecting
  the bias or how `runica` uses starting weights. With `posact='on'`, the
  final maps, weights and activations still follow the sign convention
  that makes each component's largest absolute activation positive. With
  `posact='off'`, a map `w` with `abs(sum(w)) > 0.3 * sum(abs(w))` is
  flipped if needed so its sum is positive. This convention shows mostly
  one-signed maps as positive. The sum depends on the EEG reference. Any
  other map gets a positive first entry of largest magnitude.
- Existing ICA decompositions are saved in `EEG.etc.oldicaweights`,
  `EEG.etc.oldicasphere`, and `EEG.etc.oldicachansind` before being replaced.
- Existing ICLabel classifications are removed when ICA is recomputed because they no longer describe the active components.
- `EEG.icaweights`, `EEG.icasphere`, `EEG.icawinv`, `EEG.icaact`, and `EEG.icachansind` are updated.
- GUI-launched runica adds `'interrupt', 'on'` to the history command, matching EEGLAB's GUI path.
- GUI-launched ICA stores the updated dataset only after the background
  computation finishes successfully. Failed runs leave the current dataset and
  history unchanged.

Examples:

    EEG = pop_runica(EEG)
    EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'maxsteps', 512)
    EEG = pop_runica(EEG, 'icatype', 'picard', 'options', {'maxiter', 500, 'mode', 'standard'})
    EEG = pop_runica(EEG, 'icatype', 'pamica', 'max_iter', 2000, 'seed', 5489)
    ALLEEG = pop_runica(ALLEEG, 'concatenate', 'on')

Notes:

- Programmatic channel indices follow EEGLAB user-facing convention and are one-based. Internally, EEGPrep stores `icachansind` as zero-based Python indices.
- AMICA is available only when the AMICA executable can be found through the `amica_binary` argument, `AMICA_BINARY`, a development checkout, or `PATH`.
- EEGLAB algorithms that do not yet have EEGPrep standalone backends, such as
  JADER, SOBI, and FastICA, raise a clear `NotImplementedError`. EEGPrep does
  not shell out to MATLAB toolboxes or silently substitute a different ICA
  algorithm.
