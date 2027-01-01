POP_CLEAN_RAWDATA - Launch the clean_rawdata artifact-cleaning workflow.

Usage:

    EEG = pop_clean_rawdata(EEG)
    EEG = pop_clean_rawdata(EEG, 'FlatlineCriterion', 5, 'ChannelCriterion', 0.8, ...)
    EEG, command = pop_clean_rawdata(EEG, return_com=True)

Inputs:

- `EEG`: continuous EEGPrep/EEGLAB-style dataset. Epoched data is rejected.
- `Highpass`: `'off'` or `[low high]` transition band in Hz for drift removal.
- `FlatlineCriterion`: maximum tolerated flatline duration in seconds, or `'off'`.
- `ChannelCriterion`: minimum acceptable channel correlation with nearby channels, or `'off'`.
- `LineNoiseCriterion`: maximum acceptable high-frequency noise standard deviation, or `'off'`.
- `BurstCriterion`: ASR burst threshold in standard deviations, or `'off'`.
- `BurstRejection`: `True` or `'on'` rejects burst periods. `False`, `'off'` or `None` repairs them with ASR. If rejection leaves no clean stretch, EEGPrep warns and returns a dataset with zero samples.
- `WindowCriterion`: maximum fraction of bad channels tolerated in a time window, or `'off'`.
- `WindowCriterionTolerances`: accepted channel RMS range for bad-window detection.
- `Channels`: clean only these channels. Other channels keep their original values at the retained samples.
- `Channels_ignore`: skip these channels during cleaning. They stay in their original order and lose the same time intervals as the cleaned channels.
- `Distance`: `'Euclidian'`, `'Euclidean'`, or `'Riemannian'`.

Graphical interface:

Calling `pop_clean_rawdata(EEG)` opens the EEGPrep clean_rawdata dialog. The
dialog follows the EEGLAB plugin layout: drift filtering, channel processing,
ASR correction/rejection, bad-window removal, and an optional rejected-data
viewer checkbox.

Behavior:

- The function calls EEGPrep's `clean_artifacts` backend and returns a cleaned EEG dataset.
- GUI choices are converted to the same named options used by the command-line API.
- Channel correlation cleaning uses spatial channel coordinates when they are
  available. An empty `EEG['chanlocs']` automatically selects the location-free
  correlation method. Identical or collinear locations raise `ValueError`.
  A planar layout warns and channel cleaning still runs. EEGLAB does not
  reject these layouts.
- `Distance='Riemannian'` runs Riemannian ASR calibration and processing
  (`clean_asr(..., useriemannian=True)`). `useriemannian='calib'` remains
  available for a Riemannian calibration covariance with Euclidean processing.
- Unknown `useriemannian` values raise `ValueError`.
- Other distance names are rejected so misspellings do not silently switch the
  ASR calibration mode.
- The "Pop up scrolling data window with rejected data highlighted" option
  opens EEGPrep's EEG browser with `clean_sample_mask` intervals highlighted.
  Use `vis_artifacts(clean_eeg, original_eeg, show=False)` for the same
  diagnostics without opening a GUI.

Example:

    EEG = pop_clean_rawdata(
        EEG,
        'Highpass', [0.25, 0.75],
        'FlatlineCriterion', 5,
        'ChannelCriterion', 0.8,
        'LineNoiseCriterion', 4,
        'BurstCriterion', 20,
        'WindowCriterion', 0.25,
    )

Notes:

- For command-line work, prefer explicit options so history clearly records the cleaning policy.
- This wrapper is intended to feel familiar to EEGLAB clean_rawdata users while using EEGPrep's Python implementation at runtime.
