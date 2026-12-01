.. _api_preprocessing_and_artifacts:

Preprocessing and Artifacts
===========================

Artifact detection and repair, referencing, resampling, interpolation, and rejection.
``eeg_amplitudearea`` takes 1-based channel numbers.

The channel rejection dialog keeps the spectrum range disabled until Spectrum is selected. Its five rows align the channel range, measure, normalization, threshold and spectrum controls.

The continuous rejection dialog starts with the full channel range in brackets, for example ``[1:32]``. Its seven rows show the frequency, threshold, epoch and taper settings together.

The interpolation dialog includes a time range for continuous recordings and uses a shorter layout for epoched recordings.

The artifact cleaning window arranges drift, channel, ASR and window rejection options by section. Check a section to enable its thresholds.

Opening an epoched recording for visual inspection shows two questions about previous marks and immediate rejection. The two choices apply to both channel and component inspection.

The epoch rejection menu lets you keep marks, clear all marks, or confirm removal of marked trials. On a short screen, scroll to reach these actions.

.. autosummary::
   :toctree: generated/

   eegprep.clean_artifacts
   eegprep.clean_asr
   eegprep.clean_channels
   eegprep.clean_channels_nolocs
   eegprep.clean_drifts
   eegprep.clean_flatlines
   eegprep.clean_rawdata_vis_artifacts
   eegprep.clean_rawdata_vis_artifacts_diagnostics
   eegprep.clean_windows
   eegprep.correct_mc
   eegprep.correctfit
   eegprep.eeg_amplitudearea
   eegprep.eeg_eegrej
   eegprep.eeg_interp
   eegprep.eeg_rejsuperpose
   eegprep.eeg_timeinterp
   eegprep.eeglab_clean_artifacts
   eegprep.eegrej
   eegprep.eegthresh
   eegprep.entropy_rej
   eegprep.interp
   eegprep.jointprob
   eegprep.kurt
   eegprep.realproba
   eegprep.rejkurt
   eegprep.rejtrend
   eegprep.reref
   eegprep.resample
   eegprep.rmbase
   eegprep.rsadjust
   eegprep.rsfit
   eegprep.rsget
   eegprep.rspdfsolv
   eegprep.rspfunc
   eegprep.signalstat

``realproba`` follows EEGLAB's default discretization of one probability bin
per five input values, rounded to the nearest integer. Pass ``bins`` explicitly
when a fixed histogram resolution is required.
