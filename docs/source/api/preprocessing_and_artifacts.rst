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
   eegprep.clean_data_with_zapline_plus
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
   eegprep.find_next_noisefreq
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
   eegprep.zapline_plus
   eegprep.zapline_plus_apply

``zapline_plus`` removes line noise and its harmonics with Zapline-plus
(Klug and Kloosterman 2022; ZapLine, de Cheveigné 2020) and returns a report
with the frequencies found, the chunks, the components removed per chunk, the
power at each noise frequency before and after, and the fitted per-chunk
filters, as two low-rank factors (``unmixing``, ``mixing``).
``zapline_plus_apply`` re-applies those filters to the same channels
without re-fitting, also after ``pop_saveset`` and ``pop_loadset``; its
docstring gives the formula. The run is deterministic for fixed inputs
(float64, no random numbers, and BLAS on one thread where ``threadpoolctl``
controls it: OpenBLAS, MKL or BLIS, not Apple Accelerate).

``tests/test_zapline_plus_parity.py`` compares five reference cases with
stored outputs of the MATLAB plugin (R2025b). On the three cases with fixed
chunks, it requires the same frequencies, removed components, noise peaks and
final sigma, DSS scores within 1e-6 relative, and the removed signal (raw minus
cleaned) within 1e-12 of the data's peak amplitude, with its per-channel RMS
within 1e-12 relative. The two cases with adaptive chunks, one of them the
EEGLAB sample data, depend on MATLAB's ``bandpass``, so the test allows
frequencies within one spectral bin, a mean component count within 1,
removed-signal RMS within 10% and power after cleaning within 1 dB. The
measured deviation of the removed signal is about 2e-14 of the peak amplitude
in every case.

``extra_pass_db`` is an EEGPrep extension, not a MATLAB Zapline-plus option:
when the line period is not a whole number of samples (60 Hz at 128, 200 or
256 Hz), the one-period boxcar leaves part of the line in the smoothed signal,
and the noise frequency still stands out after cleaning. With
``extra_pass_db=3``, any frequency still more than 3 dB above its surroundings
gets one more fit-and-apply pass, recorded as another stage of the report.
It is off by default, which keeps the MATLAB result.

``realproba`` follows EEGLAB's default discretization of one probability bin
per five input values, rounded to the nearest integer. Pass ``bins`` explicitly
when a fixed histogram resolution is required.
