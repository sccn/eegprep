.. _changelog:

=========
Changelog
=========

Notable changes to EEGPrep, newest first. Full release notes and downloads are on
the `GitHub Releases <https://github.com/sccn/eegprep/releases>`_ page.

Unreleased
==========

- Before ICA training, ``runica`` now orients every PCA axis so its first
  entry of largest magnitude is positive. With default starting weights,
  ``weights``, ``bias`` and ``activations`` can change sign, as can ``icaweights``,
  ``icawinv``, ``icaact`` and ``etc.icaweights_beforerms`` in ``eeg_runica`` and
  ``pop_runica``. These sign changes preserve channel projections.
  ``posact='on'`` still orients maps, weights and activations by peak
  activation. The bias and results with custom starting weights are now
  independent of eigenvector signs in both modes. With ``posact='off'`` and
  PCA, each final map with an absolute channel sum above 0.3 times
  ``sum(abs(w))`` gets a positive sum, and any other map a positive first
  entry of largest magnitude, as in sccn/eeglab#1072. Runs without PCA are
  unchanged. (#1214)

- The manual ``coregister`` editor now shows EEGLAB's ``Help me`` instructions
  in a separate window when ``helpmsg='on'``. DIPFIT's ``Head model and settings``
  and ``pop_headplot`` enable it so you can read the instructions while aligning
  channels. A live MATLAB test compares ``pop_chanedit`` coordinates and nose
  direction for ``standard_1005.elc`` and ``standard_1005.ced``. (#1202)

- The ICLabel int8 check now covers all seven classes across 2,526 components. Only Heart remains unverified (2 components). (#404)

- **Read locations** in ``pop_chanedit`` now asks for the file format after you
  choose a file and records the choice in history. Keep ``autodetect`` to use
  the extension or select ``sfp`` for an EGI Cartesian file named ``.xyz``.
  The reader warns about this case when it detects ``.xyz`` (#1300).

- ``pop_topoplot`` keeps the earlier EEGPrep figure layout and places a compact
  color bar beside the last plotted scalp map on each page. Signed component
  maps use ``-``, ``0`` and ``+`` labels. (#1215, #1338)

- ``loadcnt`` now subtracts the baseline and scales Neuroscan CNT samples in
  double precision before rounding to single precision. This matches the
  calibration in MATLAB's ``loadcnt`` from neuroscanio. (#391)

- ``pop_timtopo`` now centers the title above the scalp maps. The ERP figure
  uses EEGLAB's layout, light blue background, trace colors, tick marks and
  color bar position. The ERP and scalp map values are unchanged. (#1226)

- ``readlocs`` now reads Brainstorm channels (``.mat``) and FieldTrip layouts
  (``.mat`` and ``.lay``). Unlike EEGLAB 7620314bc, it keeps channels with
  empty Brainstorm positions and uses available channel names instead of row
  numbers in ``.lay`` files. The largest absolute coordinate difference from
  EEGLAB was 4.3e-14 for ``easycapM20.mat`` and 9.95e-14 across six real files.
  A synthetic layout with a maximum x of exactly 400 stayed in pixels and
  differed by up to 1.91e-11 after projection onto the sphere. (#1299)

- Calling ``pop_readlocs()`` now opens a file chooser and an import window.
  Check the format, skip header rows, assign custom columns and preview the
  electrode map before importing. Use ``return_com=True`` to save the choices
  as a replayable command. Without a display, pass a file name. (#1301)

- ``pop_rejchan`` with ``'measure', 'spec'`` now computes a separate spectrum for
  each continuous portion between boundary events, as ``pop_spectopo`` does
  (#1271). It skips portions shorter than one window and raises ``ValueError``
  if none hold a full window. With two cuts between window edges in
  ``eeglab_data.set``, the largest differences from EEGLAB were 0.33 after
  normalization, 0.40 dB at 1 to 50 Hz and 0.49 dB at 2.4 to 40.6 Hz.
  The largest relative error is now 3.1e-7 against EEGLAB 7620314bc and
  about 1e-15 with double precision input (as in sccn/eeglab#1061). (#1296)

- ``pop_loadset()`` called without a file name opens the file chooser, as in EEGLAB,
  instead of raising ``ValueError``. ``pop_loadset`` accepts ``return_com=True``, so
  ``EEG = pop_loadset()`` in ``eegprep-console`` stores the dataset and records the same
  history command as File > Load existing dataset; Cancel leaves ``EEG`` as it was. The
  menu now opens the same chooser, with EEGLAB's title
  ``Load dataset(s) -- pop_loadset()``. Without a display, the call raises an error that
  asks for a file name instead of stopping Python. (#1234)

- ``pop_spectopo`` follows EEGLAB in four more places. For components
  (``dataflag=0``) the result now holds the spectra of the channels of the
  decomposition in ``spectra``, the
  component spectra in ``speccomp`` (one row per component, zeros for those left out)
  and their percent relative variance in ``contrib``. Before, ``spectra`` held the
  component spectra and ``speccomp`` was empty: read ``speccomp`` instead. With
  ``'ERP'`` the epochs are averaged in the precision of the data in memory, and the
  component spectra are those of the averaged epochs. On
  continuous data with boundary events the spectrum of each continuous portion is
  computed on its own, where it was computed across the boundaries. The samples of
  a time range are counted from ``xmin`` at the sampling rate, so a limit between two
  samples goes to the nearest one. (#1271)

- ``pop_jointprob`` now gives EEGLAB's joint probability of the channels to 1.1e-13
  on ``eeglab_data_epochs_ica.set``, where it differed in the fourth digit. The values
  are sorted into their 1000 bins in the precision of the data (single precision
  for a dataset loaded from EEGLAB), and the component activations used by the
  rejection functions are computed as EEGLAB's ``eeg_getica`` does, in single
  precision when the data are single. The joint probability of the components then
  equals EEGLAB's to 1.5e-13 on macOS. On Linux and Windows it differs by up to
  0.009, with the same marked epochs: the linear algebra library of NumPy there
  rounds the last bit of the single precision activations differently from MATLAB.
  In component mode ``pop_eegthresh``, ``pop_rejtrend``, ``pop_rejspec`` and
  ``pop_rejkurt`` mark the same epochs as EEGLAB on that dataset, before and after
  this change. With a subset of channels or components,
  ``EEG.stats.jp`` and ``icajp`` now come from every channel or component of the
  dataset, and ``EEG.stats.jpE`` and ``icajpE`` keep one row per channel or
  component, as in EEGLAB. The subset still selects the rows whose single-channel
  measure can mark an epoch. (#1266)

- ``pop_rejspec`` now uses symmetric Slepian tapers in the multitaper method,
  maps FFT frequency limits to spectrum positions with EEGLAB's ``eegthresh`` rule,
  and computes both FFT and multitaper spectra in double precision, matching EEGLAB
  after sccn/eeglab#1052 (sccn/eeglab#1062). On ``eeglab_data_epochs_ica.set``,
  multitaper spectra move by up to 1.85 dB while rejection flags stay unchanged in
  the tested calls, and a 0.5 to 4 Hz FFT band at ±30 dB now also tests the 0.333 Hz
  position (17 epochs marked, 16 before), while the upper limit can likewise include
  the position just above it (by up to ``srate / (2 * pnts)``). An FFT band below
  ``srate / (2 * pnts)``, above ``srate / 2``, or with ``high < low`` now raises
  ``ValueError`` instead of marking nothing. For odd ``pnts``, the FFT spectrum keeps
  ``(pnts - 1) // 2`` positive frequency positions, whereas EEGLAB errors on a
  fractional index. (#1286)

- After ``pop_loadset(..., loadmode="info")``, sample data now stays on disk as
  a filename or ``"in set file"`` through ``eeg_checkset(EEG)`` and
  ``eeg_store``, matching EEGLAB, instead of being loaded on the first
  ``eeg_checkset`` call. Pass ``eeg_checkset(EEG, "loaddata")`` to load the
  samples, and ``icaact`` and ICA RMS weight scaling wait until the data is
  loaded. ``pop_select``, ``pop_epoch``, ``pop_reref``, ``pop_mergeset``,
  ``pop_chanevent``, ``eeg_getica``, and ``eeg_retrieve`` load the samples on a
  working copy when given a header only dataset. (#1285)

- Channel and component figures in ``spectopo`` and ``pop_spectopo`` now use
  EEGLAB's wider layout, light blue background, scalp map and color bar
  placement, inward ticks and larger labels. (#1223)

Version 0.6.0
=============

- ``pop_chanedit`` no longer raises ``ValueError`` when an edit leaves a number of
  data-channel locations that differs from the number of data channels, for example
  ``pop_chanedit(EEG, "delete", 3)``. As EEGLAB does, it logs ``Channel structure size
  not consistent with the data so changes will be ignored``, ignores all the edits of
  the call and returns the dataset unchanged, with the history command. In the
  **Edit channel info** window, **Ok** now asks the question EEGLAB asks in that case:
  **Cancel** returns to the window with the edits kept, **Yes** closes it and ignores
  them. An entry that is not valid, such as a text in a coordinate box, is now reported
  while the window is still open. Use ``pop_select`` to remove data channels.
  ``pop_chanedit`` now also works on a dataset whose data are kept on disk (loaded with
  ``loadmode="info"`` or set aside under ``option_storedisk``): it takes the number of
  data channels from ``nbchan``, as EEGLAB does. (#1252)

- Fixed a ``TypeError`` in ``signalstat``, ``pop_signalstat`` and ``pop_eventstat``
  on SciPy 1.18.1. The fix leaves results unchanged on SciPy 1.15.3 and
  1.16.3. (#1263)

- The **Merge datasets** (``pop_mergeset``) and **ERP data and scalp maps**
  (``pop_timtopo``) windows now have a title, as in EEGLAB. (#1265)

- Modal dialogs opened from a menu in ``eegprep-console`` now respond at normal
  speed when typing, selecting text, or pressing buttons. Before, IPython's Qt
  input hook left its pipe notifier active while the dialog ran its own event
  loop, which spun the main thread and delayed redraws on macOS. ``eegprep-console``
  now registers a POSIX Qt input hook that disables the notifier on its first
  activation. (#1220)

- ``eeg_interp`` and ``pop_interp`` with ``'invdist'`` (or ``'v4'``) now compute
  the biharmonic spline of MATLAB ``griddata(..., 'v4')`` on the 2-D scalp
  positions in radians instead of a thin plate spline. On ``F4`` and ``P7`` of
  ``sample_data/eeglab_data.set`` the interpolated channels move by up to
  12.9 µV, and both ``invdist`` test cases on the sample continuous and epoched
  datasets match EEGLAB with the radian correction of sccn/eeglab#1057 bit for
  bit (distance 0, 0.0 µV difference). Two source channels at the same 2-D
  position (within MATLAB ``griddata`` merge tolerance) now raise ``ValueError``
  instead of falling back to another interpolator, whereas EEGLAB averages them.
  (#1287)

- ``pop_chanedit(EEG, "transform", ...)`` now works on channel locations that store no
  ``sph_radius``, such as those of ``sample_data/eeglab_data.set``. It raised
  ``ValueError: pop_chanedit: invalid coordinate transform`` for any transform, ``X=-X``
  included. A channel without ``sph_radius`` now uses the head radius 85, a channel without
  location is left as it is, and the conversions that follow a transform are chosen as
  EEGLAB chooses them (Cartesian first when the transform names ``X``, ``Y`` or ``Z``).
  This follows the corrected EEGLAB (sccn/eeglab#1048 and sccn/eeglab#1049), where the same
  call and ``pop_chanedit(EEG, "convert", {"topo2all"})`` now complete: the results of the
  two programs agree to 3.9e-16 at most on the sample dataset. (#1252)

- Pop-up menus (``QComboBox``) in EEGPrep dialogs now leave a 4 px left gap before
  their text so the first character no longer touches the control border, matching
  EEGLAB without changing control rectangles or window sizes. On macOS, modal dialogs
  opened from ``eegprep-console`` now activate the application so they appear in front
  of the terminal with keyboard focus. (#1212, #1211)

- ``pop_rejkurt`` with a subset of channels or components now computes the
  all-channel kurtosis (``EEG.stats.kurt``, ``icakurt``) from every channel or
  component of the dataset, and keeps one row per channel or component in
  ``EEG.stats.kurtE`` and ``icakurtE``, as EEGLAB does. The subset still selects the
  rows whose single-channel kurtosis can mark an epoch. Before, both came from the
  subset only: with channels 1 to 10 of ``eeglab_data_epochs_ica.set`` the
  all-channel kurtosis differed from EEGLAB's by 0.35, and now by 2e-6. (#1267)

- ``pop_rejchan`` with ``'measure', 'spec'`` now computes the measure as EEGLAB does:
  the spectrum of ``pop_spectopo`` (one-second windows, in dB, one value per Hz), from
  the frequency nearest to the lower limit of ``freqrange`` to the one nearest to the
  upper limit, without the frequencies where the mean spectrum has fallen below
  -20 dB, normalized with N-1. Before, it took one FFT of the whole recording, and
  the normalized measure of ``eeglab_data.set`` went from 1.7 to 3.9 where EEGLAB
  gives -0.9 to 3.0, so other channels could pass a threshold. With two thresholds a
  channel is now rejected when its lowest value is below the first or its highest
  value above the second, as in EEGLAB. ``'measure', 'std'`` uses N-1. Both measures
  now agree with EEGLAB to 1e-7 or better on the sample datasets. (#1268)

- EEGPrep dialogs have the same height on macOS, Linux and Windows again. Since
  #878, a dialog drawn with ``layout="supergui"`` took the height factor that EEGLAB's
  ``supergui.m`` applies on each system (1.5 times taller on macOS, 1.08 times on
  Windows): **Run ICA decomposition** (``pop_runica``) was 371 pixels high on macOS
  and 247 on Linux. Every system now uses the Linux factor, and a label of several
  lines takes the same height everywhere: its lines are drawn 1.2 times the font size
  apart, as MATLAB spaces them on Linux. Of 126 dialogs measured, 119 now have the
  same height on macOS and Linux to the pixel (none before). Of the seven others,
  four use the earlier row layout and three are taller than the screen of the Linux
  test machine. Dialogs keep their size on Linux. On macOS they are 137 pixels shorter (median), and shorter than
  EEGLAB's own windows there. Widths still follow the font of the system: 2 %
  narrower on macOS (median). (#1221)

- ``eegprep.utils.testing.use_64bit_eeg_options`` and the packaged template
  ``resources/eeg_options_64bit.m`` are removed. The helper wrote
  ``option_single = 0`` into ``~/eeg_options.m`` and left it there when the test
  process was killed, so later EEGLAB sessions ran in double precision. The tests
  now compare with EEGLAB at its default ``option_single = 1``, never write that
  option, and stop when the MATLAB session has it off. (#1209)

- With ``BurstRejection`` on, ``clean_artifacts`` and ``pop_clean_rawdata`` keep the
  samples from before ASR, as EEGLAB does (``clean_artifacts.m`` line 296). Before, the
  kept samples were taken from the ASR output. A sample is kept when ASR changes it by
  less than 1e-8 summed over channels, so the output moves only where the signal is that
  small, such as a flat stretch after the high-pass filter. The 12 P300 recordings of
  the EEGLAB comparison are identical bit for bit. (#1206)

- ``eeg_interp`` and ``pop_interp`` no longer stop with ``The truth value of an empty
  array is ambiguous`` on a dataset where some channels have no location, such as
  ``EOG1`` and ``EOG2`` of ``eeglab_data_epochs_ica.set``. As in EEGLAB, such a channel
  is neither used as a source nor interpolated. The ``spherical`` and ``sphericalKang``
  results on that file are identical to EEGLAB's. A dataset where no channel has a
  location is refused with ``Channel locations required for interpolation``. (#1264)

- ``option_single`` now has an effect, and it is on by default. A dataset kept in
  memory equals the same dataset saved and loaded again. Before, a save and reload
  between two steps moved the final data by up to 3.8e-4 microvolts. ``eeg_checkset``
  rounds double precision ``EEG["data"]`` and ``EEG["icaact"]`` to single precision,
  as in EEGLAB, so a dataset built in double becomes single at the first function
  that checks it. ``clean_drifts``, ``clean_channels``, ``clean_channels_nolocs``,
  ``clean_asr`` and ``eeg_interp`` return single precision samples for single
  precision input (before, double), and the ICA functions store the activations
  that loading the dataset computes. ``pop_runica`` on concatenated datasets
  returns these activations in each dataset (before, none). ``clean_artifacts``
  computes its stages in double precision and rounds once at its end.
  ``eeg_interp`` computes the interpolation in double precision whatever the
  precision of the data (before, in the precision of the data), which moved the
  interpolated channels of 12 single precision recordings by up to 1.1e-5
  microvolts. Set
  ``pop_editoptions(option_single=0)`` to keep double precision; loading a two-file
  dataset (``.fdt``) then returns ``float64``, and a one-file ``.set`` returns the
  precision it was saved with. See :ref:`data_precision`. (#1182)

- ``eeg_checkset`` keeps the ICA activations of a decomposition with fewer
  components than channels (``pcakeep``, a rank reduction). Before, it compared the
  channels with the columns of ``icaweights``, not of ``icasphere``, and emptied
  ``EEG["icaact"]``. (#1182)

- ``std_precomp`` computes the spectrum of a continuous dataset (one trial) on 1 s
  epochs, one every 0.5 s, as EEGLAB ``std_spec`` does. Before, ``'psd'`` was a Welch
  estimate over the whole recording, 0.23 dB (median) and up to 5.0 dB from EEGLAB on
  ``eeglab_data.set``, and ``'fft'`` raised an error. Both now match EEGLAB within one
  step of single precision on that recording, and the **Precompute channel measures**
  dialog accepts ``'fft'`` for such datasets. Stored spectra of continuous datasets
  change: recompute them with ``recompute='on'``. (#1165)

- The reference tests now compare EEGPrep with EEGLAB ``develop`` of December 16, 2026
  (``f958b876``). No ported test changed its result. A new reference test compares the
  default ``'psd'`` STUDY spectrum of ``std_precomp`` with ``std_readdata`` in EEGLAB,
  which now returns it in decibels. (#1200)

- The reference tests now compare EEGPrep with EEGLAB ``develop`` of December 17, 2026
  (``7620314b``). EEGLAB changed one line of ``std_spec.m``: the ``'psd'`` spectrum of a
  continuous recording that holds a boundary event is now computed, where EEGLAB stopped
  with an error. EEGPrep already computed it, and no EEGPrep result changes. (#1245)

- Tests now compare the ``'psd'`` spectrum of a continuous recording containing a boundary
  event with the spectrum from EEGLAB. No EEGPrep result changes. (#1249)

- ``pop_chanedit(EEG, "lookup", ...)`` accepts the template names
  ``standard-10-5-cap385.elp``, ``standard_1005.elc``, and ``standard_1005.ced``
  without a path and uses the bundled DIPFIT templates, as EEGLAB does. Before,
  these names raised ``FileNotFoundError``. Both BEM names read
  ``standard_1005.elc`` and give the same coordinates, turned so the nose
  points to +X. (#1184)

- The **Precompute channel measures** dialog proposes
  ``'specmode', 'psd', 'logtrials', 'off'`` for the power spectrum when a
  dataset of the STUDY has a single trial, so Ok accepts the default text for a
  STUDY of continuous datasets. Epoched STUDYs keep ``'fft'``. (#1190)

- The manual has a new section, :doc:`parity/index`. Each of its pages shows one
  function in EEGLAB and in EEGPrep side by side: the window, the output figure,
  the numbers with their bound, how the comparison was made, and every known
  difference with its issue. The first page is :doc:`parity/pop_runica`, captured
  on macOS and Linux. Its Windows captures are still to come. In the summary
  table a row is green when every test case of the function is within its bound
  and red when at least one fails. The functions are grouped in six sections, one
  per folder of EEGLAB functions, each with its summary table and the list of the
  EEGPrep functions that have no counterpart in EEGLAB. Nine functions have a new
  page: ``pop_eegthresh``, ``pop_interp``, ``pop_jointprob``, ``pop_rejchan``,
  ``pop_rejkurt``, ``pop_rmdat``, ``pop_selectevent``, ``pop_spectopo`` and
  ``pop_subcomp``. (#1210, #1258)

- In ``eegprep-console``, ``eegh()`` prints the session history with one
  numbered command per line, newest first. Before, it returned one string that
  the console showed with literal ``\n`` separators.

- In the **Precompute channel measures** window, the spectral method menu of
  the power spectrum lists ``'psd'`` in place of ``'spectopo'``, a name that
  ``std_precomp`` refuses. A parameter box that holds ``'specmode', 'psd'`` now
  opens the menu on that method. EEGLAB gets the same correction. (#1189)

- ``eegprep-console`` lists the plugins it loads at startup, one
  ``eegprep: adding "<plugin>" v<version>`` line each, for bundled and installed
  extensions. Bundled plugins show the EEGPrep version. The console no longer
  prints an IPython tip or the ``pop_reref`` example. (#1170)

- **File > History scripts > Run script** and ``pop_runscript`` now replay ``.m``
  and ``.txt`` session and dataset history scripts alongside ``.py`` exports.
  Translated scripts load EEGPrep functions into the execution namespace and
  handle the ``[ALLEEG EEG CURRENTSET ALLCOM] = eeglab;`` start line and
  ``eeglab redraw;`` footer written by ``pop_saveh``. A redraw line from any
  caller, or a script run from the menu without one, stores an unstored ``EEG``
  into an empty ``ALLEEG`` as dataset 1 with ``CURRENTSET = 1``. Syntax,
  translation, and runtime failures now report the script filename, line number,
  and failing command. (#786)

- Warning, error, information, and question dialogs across the graphical interface now
  use ``warndlg2``, ``errordlg2``, and ``questdlg2`` with the blue background, button
  style, and font of the main dialogs instead of platform message boxes. Lines longer
  than 100 characters wrap automatically. (#1154)

- ``std_precomp`` and ``pop_precomp`` log their progress (one line per channel,
  or one line per dataset and measure for components) and a final line when they
  are done. ``eegprep-console`` and the terminal that started ``eegprep-gui`` show
  these lines, so you can see that precomputation is running.

- In **Study > Plot channel measures** (``pop_chanplot``), each plot button now
  opens its figure at once while the dialog stays open, as in EEGLAB, so you can
  open several plots before closing the dialog. **Ok** closes the window and
  records one ``pop_chanplot`` history line per plot instead of drawing a plot on
  close, and **Cancel** records no history while keeping opened figures on
  screen. With no precomputed measures, all dialog plot buttons stay disabled and
  **Ok** no longer draws an ERP from raw epochs, while script calls such as
  ``pop_chanplot(STUDY, ALLEEG, channels=[1])`` still fall back to the loaded
  epochs. (#1153)

- ``headplot`` and ``pop_headplot`` 3-D heads show the electrodes on the side of
  the head that faces you, and hide the ones behind it, also while you rotate a
  head. Before, the head hid every electrode or showed all of them through the
  scalp. The ``view`` option now gives the same camera angle as EEGLAB: ``'front'``
  faces the nose, and the default ``[143 18]`` shows the front-right of the head.

- ``clean_windows``, and with it ``clean_asr`` and ``pop_clean_rawdata``, now drop a
  final kept sample that stands alone after a rejected last window, as EEGLAB does.
  The cleaned data can be one sample shorter than before in that case. (#1145)

- ``std_precomp`` and ``pop_precomp`` now compute the ``'fft'`` spectrum as EEGLAB
  ``std_spec`` does: each epoch is detrended, tapered with a Hamming window and
  transformed, and the squared magnitude is stored from the first frequency above
  0 Hz to the last one below the Nyquist frequency. ``logtrials`` is read: ``'on'``,
  the default for ``'fft'``, averages the decibels of the trials. Before,
  ``specmode`` and ``logtrials`` were ignored and every spectrum was a Welch
  estimate on a 1 Hz grid, so the stored ``'fft'`` values and frequencies change:
  recompute them with ``recompute='on'``. ``'pmtm'``, ``'pburg'`` and
  ``'ft_freqanalysis'`` now raise an error instead of returning the Welch
  spectrum, and so does ``'fft'`` on a dataset with one trial (continuous data),
  which EEGPrep does not cut into 1 s epochs yet: the ``pop_precomp`` dialog now
  accepts ``'specmode', 'psd'`` for such datasets. The dialog also accepts
  ``'logtrials', 'on'``, and its **Test** plot averages the trials as the run
  does. Spectra computed without ``specmode`` and ``logtrials`` do not change.
  (#1165)

- ``pop_precomp`` dialogs react to clicks as in EEGLAB. Checking a measure enables its
  **...** and **Test** buttons with its parameter box. **...** opens the parameter
  dialog of the measure, and **Test** plots a trial run on the first dataset. **Ok**
  now refuses, with a message, what EEGPrep cannot precompute yet (ICA component
  removal, datasets whose channels differ, spectral methods other than ``'fft'``)
  instead of ignoring the checked box. A STUDY name that makes the heading longer
  than 80 characters is cut as in EEGLAB. Computed values do not change. (#973)

- The **<** and **>** page buttons of the ``pop_study`` dialog now change the ten
  rows inside the window. Before, the window closed and opened again at each page
  change. (#1161)

- Plugins. A plugin is a Python package that declares its functions and menus in a
  manifest file, which EEGPrep reads without running the plugin's code. **File >
  Manage EEGPrep extensions** lists the plugins of the plugin server next to the
  installed and the bundled ones, and installs, updates and removes them. An install
  is checked afterwards and its failures name their cause. A failed update puts the
  version you had back from a copy of its files. An updated plugin is used at once,
  and the message asks for a restart when the plugin had already been used in the
  session. The manager stays open until an install has finished. A plugin's import
  function adds a dataset and keeps those already loaded. ``import eegprep`` gives
  the functions of installed plugins, and ``eegprep-check-plugin`` checks one. The
  manager window now uses the text size of the other dialogs. The version is 0.6.0,
  which plugins name as their minimum EEGPrep. See :ref:`plugin_manager`.

- Repeated ``eeg_checkset`` calls (such as storing or saving a dataset) no longer
  rescale the ICA weights to RMS microvolt or overwrite
  ``EEG['etc']['icaweights_beforerms']``. As in EEGLAB, ``eeg_checkset`` now scales
  the weights only when ``EEG['icaact']`` is empty or does not match the component
  and sample counts, so a dataset built in memory with ``icaact`` already populated
  and unscaled weights is left unscaled unless ``icaact`` is cleared first.
  ``eeg_mne2eeg_epochs`` now returns ``icaweights`` already scaled so each mixing
  column has an RMS of 1, with the unscaled MNE weights in
  ``EEG['etc']['icaweights_beforerms']``. Removing channels after ICA with
  ``pop_select`` (or callers such as ``pop_rejchan`` and ``pop_chanevent``) also
  keeps ``icaact`` and no longer rescales the sliced ``icawinv`` and recomputed
  ``icaweights``, matching EEGLAB (on ``sample_data/eeglab_data_epochs_ica.set``
  with ``nochannel=[0, 1, 2]``, ``icaweights`` and ``icawinv`` move by 12.4% and
  9.5% relative to previous EEGPrep releases to match MATLAB within 4.0e-15, leaving
  mixing column RMS between 0.58 and 1.05 until the dataset is saved and reloaded).
  (#1143)

- The extension catalog packaged with EEGPrep is removed: the plugin server replaces
  it. ``plugin_menu``, ``plugin_status`` and ``format_plugin_menu`` no longer take
  ``catalog`` or ``catalog_path``, the manager window no longer shows install commands
  to copy, and the ``eegprep-validate-extension-catalog`` command is gone. The details
  of a plugin that the manager can install or update give the ``pip install`` command
  for the version of the server. See :ref:`plugin_manager`.

- ``std_precomp`` matches channels across STUDY datasets by label in the merged
  ``eeg_mergelocs`` montage order instead of by row position, and raises a
  ``ValueError`` naming any missing or duplicate channel and dataset.
  ``pop_precomp`` now accepts datasets that store the same channels in different
  orders. Recompute existing studies whose datasets differed in channel order
  with ``recompute='on'``. (#1165)

- In ``eegprep-console``, ``EEG = pop_saveset(EEG, 'file.set')`` and other
  assignments of a ``pop_*`` call that returns the dataset with no history command
  keep ``EEG`` the current dataset. They used to stop with a ``ValueError``, both
  when typed and when replayed from ``ALLCOM``. (#1133)

- ``eeg_amica``, ``eeg_pamica``, and ``load_amica_model`` now scale each component so
  its mixing column has an RMS of 1, as ``eeg_runica`` and ``eeg_picard`` already did
  and as EEGLAB's ``eeg_checkset`` does with ``option_scaleicarms`` on.
  ``pop_runica`` with ``runamica15`` or ``pamica`` therefore hands ICLabel components
  at the same scale as the other algorithms, which changes ICLabel labels for those
  fits. On the returned dataset, the unscaled weights are in ``EEG['etc']['icaweights_beforerms']``. (#1140)

- ``eeg_pamica`` keeps the log-likelihood of every iteration in
  ``EEG['etc']['pamica']['ll_history']``, so you can tell whether a fit that stopped
  at ``max_iter`` was still improving without refitting. (#1137)

- ``pop_biosig`` on discontinuous ``EDF+D`` and ``BDF+D`` recordings drops BioSig's
  per-record ``0x7ffe`` segment markers and places a ``boundary`` event at each gap
  of at least one sample, matching ``pop_readedf`` and EEGLAB. (#1130)

- On continuous data, ``pop_select`` with a removal range (``nopoint``, ``rmpoint``,
  ``notime`` or ``rmtime``) that starts after the last sample leaves the dataset
  unchanged and logs a warning instead of raising a range error. This matches EEGLAB after sccn/eeglab
  issue 1012. ``point`` and ``time`` ranges outside the data and removal ranges wholly
  before the first sample still raise ``ValueError``. (#1130)

- Left-clicking a scalp map drawn by ``pop_topoplot`` (ERP or ICA component maps,
  including the ``EEG['chanmatrix']`` grid) opens it, with its title, in its own
  560 by 420 pixel window, as in EEGLAB. Blank subplots and the colorbar do nothing,
  and neither does a press made while the figure's zoom or pan tool is on.
  ``axcopy`` takes a ``figsize`` keyword for the size of that window. (#1118)

- Documented GUI and console launch commands no longer pass ``--full``, so the main
  window opens with EEGLAB's default ``Edit``, ``Tools``, and ``Plot`` menus, and
  ``--full`` remains the way to show the legacy menu items. (#1123)

- ``eeg_checkset`` now populates missing ``EEG['reject']`` and ``EEG['stats']`` fields
  and resizes ``gcompreject`` to match the ICA component count, as EEGLAB does, so
  datasets returned by ``pop_select`` and other ``pop_*`` functions keep the full set of
  rejection and statistics fields. (#1129)

- **File > Import BIDS folder to STUDY** is now the only BIDS menu command.
  BIDS export, metadata editing, and validation are available from Python. (#1103)

- In ``eegprep-console``, ``eeglab('redraw')`` brings the console's own main window to
  the foreground and restores it after it was closed or minimized, with its datasets,
  selection, menus, and file dialog settings. It used to open a second window. (#1100)

- In ``eegprep-console``, log messages and warnings from menu functions (such as
  ``Tools > Change sampling rate``) and from typed commands now print as they are
  produced, and each GUI command is echoed when its function returns. Menu messages
  used to wait until the function or the ``pop_newset`` window finished, and log
  messages and warnings from typed commands were dropped. (#1112)

- ``File > Preferences`` (``pop_editoptions``) enables "Write files in MATLAB v6.5
  format" (``option_saveversion6``), and ``pop_saveset`` follows it when no explicit
  ``version`` argument (``"6"``, ``"7"``, or ``"7.3"``) is passed. Unchecking the
  option or passing ``version="7.3"`` writes an HDF5 ``.set`` file that reloads in
  EEGPrep and EEGLAB, and ``pop_loadset`` now decodes ``logical`` fields in MATLAB
  v7.3 files as ``bool`` instead of ``uint8``. (#741)

- ``plottopo`` (``Plot > Channel ERPs``) channel plots have no axis ticks and draw
  single curves in blue, as EEGLAB does; multi-condition colors from ``pop_comperp``
  are unchanged. The limits box is now as tall as one channel plot, has no frame,
  and shows the epoch limits under its two ends (for example "-1000 ms" and
  "+1992 ms"). In the rectangular array (``pop_plotdata``, ``pop_comperp``) the box
  has its own margin and no longer covers a channel plot. Left-clicking a channel
  plot or the limits box opens it enlarged in its own window, with axis values and
  labels. (#1117)

- ``pop_study`` and ``std_editset`` now match EEGLAB when creating and editing a
  STUDY: ``remove`` commands are deferred until the end of the command list,
  ``dipselect``, ``inbrain``, and ``return`` run as commands using the new
  ``eeg_dipselect`` residual-variance selector (with a warning when ``inbrain`` is
  requested), ``updatedat='on'`` updates ``ALLEEG`` after the command loop and marks
  only changed datasets ``saved='no'``, ``rmclust`` defaults to ``'on'``, empty
  ``name``/``task``/``notes`` leave existing values unchanged without adding a
  default STUDY name, and ``addchannellabels``, ``savedat``, and ``resave`` work on
  disk. In the ``pop_study`` window, browsing or entering a file fills the row from
  its dataset header, ``Select by r.v.`` pre-selects components, ``Ok`` checks that
  every row has a subject code, ``Delete cluster information`` locks or unlocks row
  controls when clusters exist, missing channel locations prompt before overwriting
  datasets, and history emits ``std_editset`` followed by ``std_checkset``. A raw
  BIDS file without channel labels is labelled from its ``channels.tsv`` (with
  standard coordinates when the labels match a known montage) and saved under
  ``derivatives/eeglab``, so the raw file is never overwritten. (#807)

- ``pop_delset`` keeps the emptied slot when the last dataset is deleted, as EEGLAB
  does: ``pop_delset(ALLEEG, 3)`` on three datasets returns three slots, the last one
  empty. It used to return two. The main window and ``eegprep-console`` still drop the
  empty slots at the end of ``ALLEEG``, as EEGLAB does when it redraws its main
  window, so nothing changes there. (#734)

- ``pop_headplot`` with several heads draws its colorbar beside the last plotted head,
  with that head's height, as EEGLAB does. It used to span the right column and cover
  heads there. Left-clicking a head opens it alone in its own rotatable figure. Heads
  in a multi-head figure no longer rotate by dragging, while the clicked copy does.
  (#1121)

- In ``Edit > Event values`` and ``Edit > Channel locations``, Return or Enter in the
  event or channel number box shows that event or channel and keeps the window open.
  It used to close the window as if Ok had been pressed. (#725)

- ``pop_clean_rawdata`` and ``clean_artifacts`` no longer stop with "Empty data array
  encountered" when ``BurstRejection`` is on and ASR leaves no clean stretch to keep.
  As in EEGLAB, the burst stage then rejects nothing: the recording stays unrepaired, a
  warning is logged, and ``etc['clean_sample_mask']`` is all false. (#890)

- Buttons in EEGPrep dialogs now look pressed while the mouse is down, as in EEGLAB,
  and show a blue border when reached with the keyboard. (#1115)

- ``File > Import event info`` renames "From MATLAB array or ASCII file" to
  "From array or ASCII file" and imports console event arrays, event literals,
  and NumPy constructors from the dialog while keeping the expression in history.

- ``pop_chanevent`` removes the event channel with ``pop_select``, as EEGLAB does, so the
  ICA weights, sphere, and ``icachansind`` of the dataset still match the remaining
  channels. (#1096)

- ``File > History scripts`` keeps more of the Python typed in the console when it
  writes a ``.py`` file: an escaped quote as in ``'don\'t'``, the escapes of a line with
  a dictionary such as ``EEG.update({'notes': 'a\nb'})``, a triple-quoted string that
  holds a quote, and the semicolon that ends a ``#`` comment. After ``eegh(-1)``, the
  next console command is recorded, where the ``pop_newset`` line before it used to be
  added a second time. (#877)

- ``pop_loadset`` loads an empty ``history`` as an empty string, so ``pop_chanevent``,
  ``pop_importepoch``, and ``pop_importpres`` no longer fail on a ``.set`` file saved
  with ``EEG.history = []``. (#1097)

- Importing or storing a dataset no longer prints ``eeg_checkset`` warnings about its
  empty optional fields. ``eeg_checkset`` now raises a ``ValueError`` for ICA channel
  indices that are fractional, negative, or beyond the last channel of a dataset that
  holds ICA weights. (#1093)

- The ``File > Import data`` menu item for ``pop_importdata`` is now named
  "From ASCII/float file or array", since it takes any numeric array. (#1076)

- Question boxes (``questdlg2``) now use the EEGLAB blue background, dialog font,
  ``supergui`` row and equal width button layout, and button label casing, while
  ``errordlg2`` and warning or info message boxes share the EEGLAB blue background and
  dialog font. The ``Edit > Select epochs or events`` (``pop_selectevent``) confirmation
  also uses EEGLAB's ``Confirmation`` title and epoch count wording. (#1107)

- The channel plot dialog of a STUDY (``pop_chanplot``) is closer to EEGLAB. The ERSP
  **Params** button covers the ERSP and ITC rows, the statistics button reads "STATS"
  over "params", and the design menu is bold. **Sel. all** lists each subject followed
  by "All", and the subject list shows the subjects of the current design. (#969)

- The confirmation of ``Edit > Select epochs or events`` (``pop_selectevent``) offers
  ``Cancel`` and ``Ok`` again. It offered only ``Cancel``, so a selection made in the
  window of an epoched dataset could not be applied. (#731)

- ``pop_writeeeg`` writes the epochs of an epoched dataset one after the other, as EEGLAB
  does. It used to interleave their samples. (#951)

- ``pop_biosig`` and the BioSig import menus work on Windows again. EEGPrep now asks for
  BioSig 4.0.3.post2 or newer, the first release whose Windows wheels are built for NumPy 2,
  and no longer answers with a warning there. (#812)

- ``eeg_checkset`` sets the channel, point and epoch counts from the size of the data,
  as EEGLAB does, with a warning for each count it corrects. A dataset built by putting
  ``data`` into an empty set is consistent after one call. The reference tests now
  compare EEGPrep with EEGLAB ``develop`` of December 2026 (``3dd650cc``). EEGLAB
  corrected four behaviours that EEGPrep already had, so the two programs now agree
  on them: the time range of ``pop_interp`` and ``eeg_interp``, the frequency bins of
  ``pop_rejcont``, the decibels of multitaper spectra in ``pop_rejspec``, and the
  double-precision average reference of ``reref``. (#875)

- The reference tests now compare EEGPrep with EEGLAB ``develop`` of December 3, 2026
  (``8d269059``). No ported test changed its result. EEGLAB's two changes since the
  previous pin, ranges given in points in ``pop_select`` and EDF+ annotations in
  ``biosig2eeglab``, are not covered by a ported test yet. (#1110)

- ``pop_biosig`` reads the channel labels from the EDF, BDF or GDF file instead of
  BioSig's channel list. On Windows, BioSig can append stray memory to a channel's
  transducer text, and some imports then failed with a JSON error. (#1068)

- ``zapline_plus`` and ``pop_zapline_plus`` port the Zapline-plus plugin
  (Klug and Kloosterman 2022; ZapLine, de Cheveigné 2020): line-noise
  detection, adaptive chunking, per-chunk component removal with the adaptive
  outlier rule, harmonics, and the over- and under-cleaning loop. The report
  in ``EEG['etc']['zapline']`` holds the fitted per-chunk filters as
  low-rank factors (``unmixing``, ``mixing``: ``2 * nbchan * k`` values for
  ``k`` removed components), and ``zapline_plus_apply`` re-applies them
  without re-fitting, reproducing the output bit for bit. As an EEGPrep extension beyond
  the MATLAB plugin, ``extra_pass_db`` (off by default) runs one more pass at
  a frequency whose power still exceeds its surroundings by that many dB, as
  happens when the line period is a fractional number of samples: 60 Hz at
  200 Hz goes from 23.4 dB to 2.3 dB with ``extra_pass_db=3``. On five
  reference cases, the removed signal differs from the MATLAB plugin's by about
  2e-14 of the peak amplitude; the parity test requires 1e-12 on the three
  fixed-chunk cases and looser bounds on the two adaptive-chunk cases. (#534)

- Remove components from data (``pop_subcomp``) opens with EEGLAB's rows and
  column widths, 171 px high on Linux instead of 254 px. (#936)

- ``pop_select`` keeps ``point``, ``nopoint`` and ``rmpoint`` ranges in samples on
  continuous data, as EEGLAB now does. At sampling rates such as 300, 1024, 2048 or
  30000 Hz, ``point=[a, n - 1]`` no longer keeps the last sample, and at 1024 Hz
  ``nopoint=[n, n]`` on 10 samples no longer raises "does not overlap". (#880)

- The Reject channel dialog (``pop_rejchan``) opens with EEGLAB's rows and row
  heights instead of a fixed 282-pixel-high window, and the disabled spectrum
  frequency range shows ``1  64`` as ``num2str`` writes it. (#932)

- The linear trend rejection dialog (``pop_rejtrend``) labels the maximum slope
  in ``uV/epoch`` for channel data and in ``std. dev./epoch`` for components.
  The two units were swapped, as in EEGLAB before its own fix of December 2026. (#910)

- File > Import data has a new entry, From EDF/EDF+/BDF/BDF+ files (EEGPrep reader), that
  calls the new ``pop_readedf``. It needs nothing to install: EEGPrep's own NumPy reader
  decodes the file, with the samples of EEGLAB's ``pop_biosig``. The EEG-BIDS import reads
  EDF and BDF files with the same reader and no longer passes EDF+D files with gaps to MNE:
  their records are joined as in EEGLAB, and each gap gets a ``boundary`` event half a
  sample before the first sample after it, whose duration is the missing time in samples
  (as EEGLAB does since November 29, 2026). Channels at different sampling rates are repeated
  up to their common rate, a file shorter than its header announces is read up to its
  last complete record, and the data are read from the header length the file gives, as
  in EEGLAB. ``pop_biosig`` and the BioSig menus are unchanged. (#865)

- The Reject continuous data window (``pop_rejcont``) opens at EEGLAB's height,
  273 px for its seven rows instead of 365 px, and the channel range starts as
  ``[1:N]`` as in EEGLAB. (#934)

- The kurtosis rejection dialog (``pop_rejkurt``) lays out its rows and the Help,
  Cancel and Ok buttons as EEGLAB does, instead of spreading them over a fixed
  600 by 320 pixel window. (#906)

- The Interpolate channel(s) dialog (``pop_interp``) sizes its rows from EEGLAB's
  geometry, so the continuous window grows by its time range row and the epoched
  window stays shorter. The first row is bold, as in EEGLAB. (#935)

- The linear trend rejection dialog (``pop_rejtrend``) opens with EEGLAB's rows
  and labels: the slope label gives its unit and the R-square label its example,
  as in EEGLAB. EEGLAB swaps the slope units, so the data dialog reads
  "std. dev./epoch" and the component dialog "uV/epoch". (#910)

- ``pip install "eegprep[full]"`` installs ``eegprep-sample-data``, a new PyPI
  package with the continuous and the epoched sample recordings (7.3 MB), so
  ``eegprep-console cont`` and ``eegprep-console epoch`` open them from an
  installed EEGPrep and not only from a source checkout. A plain
  ``pip install eegprep`` still leaves them out. (#866)

- The windowed-sinc filter order dialog (``pop_firwsord``, also opened by Estimate
  in Filter the data) has EEGLAB's size and columns, and shows the passband
  deviation of the chosen window (0.0022 for the default Hamming window). (#892)

- The basic FIR filter, moving average, Parks–McClellan filter and Kaiser beta
  dialogs now use the recorded EEGLAB row heights and column proportions.

- Event values (``pop_editeventvals``) opens with EEGLAB's rows, row heights and
  controls: the empty row above Event Num, field buttons such as ``Latency (ms)``
  in one column whatever the field names and the platform fonts, and EEGLAB's
  ``originally N`` line under the event number when an event's ``urevent`` is not
  its number, in place of the label "Original value below". (#823, #859)

- Four Edit menu dialogs open with EEGLAB's rows, row heights and controls: Select
  data (``pop_select``), Event fields (``pop_editeventfield``), Select epochs or
  events (``pop_selectevent``) and Channel locations (``pop_chanedit``). Event
  fields no longer lists the ``epoch`` field, and the field buttons of Event fields
  and Select events show the field description. In Channel locations, the
  ``urchan`` index is an edit box counted from 1, as in EEGLAB (it showed the
  0-based index), and the "Channel in data array" checkbox can be changed. Look up
  locs no longer stores ``urchan`` one too high, which ``pop_saveset`` then wrote
  to the file. Button
  labels in these dialogs start with a capital letter, as EEGLAB's ``supergui``
  writes them. (#821)

- ``eeg_lat2point`` scales its upper-bound round-off tolerance with the recording
  length and time limits as EEGLAB does, so ``pop_select`` no longer keeps the
  last sample above 8,192 samples at 250, 500, and 1000 Hz. (#867)

- Four dialogs open as in EEGLAB on data the first comparison did not cover:
  ``pop_eegthresh`` on ICA components shows EEGLAB's two threshold labels,
  ``pop_plottopo`` leaves the plot title empty for a dataset with no name,
  ``pop_dipfit_gridsearch`` proposes grids in centimeters for a CTF head model
  or MEG channels, and the version choice of ``pop_iclabel`` has its tooltip.
  A grid submitted in the ``pop_dipfit_gridsearch`` dialog is converted to the
  head model's unit, and history records it in head-model coordinates. (#875)

- File > History scripts > Save session history script records
  ``pop_saveh(ALLCOM, ...)`` instead of ``EEG.history``. ``pop_saveh`` writes
  Python when the filename ends in ``.py``, and ``pop_loadset`` accepts
  ``filename=``/``filepath=`` keywords so translated history replays. A session
  ``.py`` script keeps the recorded commands in ``ALLCOM`` and ends with
  ``eegprep.eeglab('redraw', workspace=globals())``, which shows the datasets
  it built in the main window on screen, or in a new one when there is none.
  MATLAB comments, transposes and backslashes in history lines are recognized
  when the line is not valid Python, and double-quoted Python strings keep
  their text. (#785)

- ``pop_select`` removes a single sample when a point or time range asks for it:
  ``point=[2, n - 1]`` drops the first and the last sample, and ``nopoint=[5, 5]``
  drops sample 5, as in EEGLAB. (#853)

- ``pop_importepoch`` accepts a one-row table on a dataset with a single trial,
  as EEGLAB does, instead of raising "requires an epoched dataset". (#843)

- Ten dialogs open with the rows, row heights, edit-box alignment and button row
  EEGLAB gives them: Resample, Remove baseline, Re-reference, automatic epoch
  rejection, rejection by threshold and by spectrum, the ERP topographic plot,
  the windowed sinc FIR filter, the coarse dipole fit and the ICLabel version
  choice. A dialog specification asks for this with ``layout="supergui"``, which
  reads ``geometry``, ``geomvert``, ``borders``, ``spacing`` and ``minwidth`` the
  way EEGLAB's ``supergui`` and ``inputgui`` do. The text of an edit box is
  centered in every dialog, as in MATLAB, unless the specification asks for
  ``horizontal_alignment="left"``. (#875)

- With a font whose leading exceeds two pixels, every row of a dialog with no fixed height is
  as high as its edit-box rows, which the layout made one pixel taller than the row height.
  Windows with its usual fonts is unchanged. (#834)

- File > Import data opens format-specific readers for BrainVision, Neuroscan,
  and EGI. Scripts that call ``pop_fileio`` now get a message listing those
  alternatives because FieldTrip File-IO is unavailable. The separate MNE-IO
  interface calls ``pop_mneio``. (#761, #813, #814)

- GDF files written by ``pop_writeeeg`` and ``writegdf`` keep one count between
  the data and each channel's digital limits, so BioSig no longer reads the
  smallest and largest samples as overflow (NaN). (#847)

- Tools > Reject data epochs > Reject by inspection and Tools > Reject data
  using ICA > Reject by inspection ask whether to add to previously marked
  rejections and whether to reject marked trials before the browser opens,
  as in EEGLAB. Cancel opens no browser. (#793)

- Riemannian ASR (``pop_clean_rawdata`` with ``Distance='Riemannian'``) no
  longer emits a spurious "divide by zero encountered in matmul" warning on
  macOS arm64 when the data and covariance are finite. (#855)

- The File menu imports BIDS but no longer exports it: File > Export > To BIDS
  folder structure and the two export entries under File > BIDS tools are
  removed. ``pop_exportbids`` still works from scripts and ``eegprep-console``,
  and so does ``bids_exporter`` after
  ``from eegprep.plugins.EEG_BIDS.bids_tools import bids_exporter``. (#815)

- On Windows 11, with Qt 6.7 or later, a checked box in a dialog is drawn as
  in MATLAB: a white mark on a dark blue box (#005fb8). (#811)

- ``compute_spectra`` takes ``detrend`` (``"constant"`` or ``"linear"``),
  passed to SciPy's ``welch`` for each window. The default ``False`` still
  matches EEGLAB ``spectopo``, which does not detrend. (#689)

- ASR, in ``clean_asr`` and the ``clean_artifacts`` and ``pop_clean_rawdata``
  paths that call it, pseudo-inverts only the kept components when it builds a
  reconstruction matrix, for both the Euclidean and the Riemannian variant. The
  rejected components' rows are zero, so the matrix is the same in exact
  arithmetic, but some LAPACK builds, such as the OpenBLAS bundled with NumPy
  2.5, returned the singular value of such a row just above the MATLAB cutoff.
  Inverting it scaled that update's reconstruction by about 1e13 and left
  output samples near 1e15.

- ``topoplot`` draws ``emarker`` (``marker`` or ``{marker, color, size, linewidth}``),
  ``emarker2`` (``{chans, marker, color, size, linewidth}``), ``emarkersize`` / ``emsize``,
  ``electcolor`` / ``ecolor``, and ``emarkersize1chan`` / ``emarkersizemark`` for
  selected-channel blank maps. Point markers (``.``) match MATLAB's ``MarkerSize / 3``
  diameter with zero linewidth, and MATLAB ``*`` (8-spoke line asterisk), ``p``/``pentagram``
  (5-point star), and ``h``/``hexagram`` (6-point star) map to their matching Matplotlib
  shapes. ``electrodes`` accepts EEGLAB aliases (``pts``, ``nums``, ``ptslabels``,
  ``ptsnumbers``), draws markers alongside labels/numbers on interpolated maps, keeps
  ``emarker2`` visible when ``electrodes='off'``, and only auto-hides electrodes above
  64 channels when omitted. Unimplemented EEGLAB ``topoplot.m`` options raise an
  actionable ``ValueError`` distinct from truly unknown parameters, while
  caller-compatibility keys (``iclabel``, ``verbose``, ``chaninfo``, ``masksurf``) remain
  allowed. ``pop_spectopo``, ``pop_envtopo``, and ``pop_timtopo`` now split their own
  options (such as ``limits``, ``voffsets``, ``reref``, ``mapnorm``, ``rmdc``,
  ``plotmean``, ``dispmaps``, ``pvaf``, and ``actscale``) before forwarding remaining
  options to ``topoplot``. (#683)

- Disabled list boxes keep their grey background after a list selector closes.

- File > Preferences drops the MATLAB toolbox switch and "Show all menu items
  from previous EEGLAB versions", leaves a blank row after its header, and
  shows the STUDY parallel processing option again, greyed and off (EEGPrep
  would use Python multithreading). (#820)

- The ``pop_chanevent`` window has its two blank rows back between groups of
  options, and its two ``(set = yes)`` notes start at the same position. A
  dialog shares its height among its rows only when that height is fixed. (#771)

- The ``pop_importdata`` window has an **Enter comments** button next to "About this dataset" that opens the ``pop_comments`` editor,
  and shows "Data sampling rate (Hz)" and "Channel location file or info" in bold. (#756)

- ``eeg_mir`` returns the mutual information reduction (MIR) of a dataset's ICA decomposition, in nats, and the variance of that estimate:
  the mutual information that ``icaweights`` removes from ``icasphere @ data``.
  It uses the binned entropy estimator of ``getMIR.m``, as ``pamica.metrics.mir`` ports it, with a fixed 256 bins instead of a count that grows with the recording,
  so MIR no longer drifts with recording length; it needs no optional dependency.
  Epochs are concatenated and ``icachansind`` selects the channels.
  A missing, non-square or singular decomposition, and non-finite data, raise ``ValueError``.

- EDF, BDF, GDF and other MNE-read imports remove the ``EEG`` prefix of channel labels
  (``EEG Fp1`` and ``EEG-Fp1`` become ``Fp1``), as EEGLAB does for every import, unless
  30 or more labels are numbered. The labels then match channel location files. (#746)

- A dialog whose specification gives no height is as high as its rows: every row, blank rows
  included, takes one row height per platform (``EEGLAB_ROW_HEIGHT`` in ``guifunc/theme.py``, 28 pixels),
  as EEGLAB's ``supergui`` sizes a figure. ``pop_importdata`` no longer has a height of its own, and the
  import dialogs that had none are 7 to 45 pixels taller. (#775)

- ``pop_load_frombids`` reads ``EEGCoordinateSystem`` by the orientation the BIDS coordinate-systems appendix gives it.
  ``CTF``, ``4DBti`` and ``KitYokogawa`` are ALS and are no longer turned by 90 degrees.
  Names match without regard to case, so ``MNI152NLin6Asym``, the schema's spelling from BIDS 1.11.0, is RAS as ``MNI152NLin6ASym`` is;
  any name with ``EEGLAB`` in it, or an ``EEGCoordinateSystemDescription`` of ``EEGLAB``, is still ALS.
  ``Other``, a name the appendix does not list, or a coordsystem that names no system leaves the channel locations unset,
  with a report warning that names the coordsystem file, instead of being read as RAS. (#692)

- Edit and Tools follow the November 23 GUI audit. Epoched ``pop_select``
  keeps the ``epoch.m`` half-open window (128 points and ``xmax=0.4921875``
  on the tutorial crop) and rejects a time range that misses the data.
  ``pop_firpmord`` uses the Herrmann order; Estimate still rounds it even.
  DIPFIT settings warp an unmatched montage onto the template and enable
  Co-register. Fine fit reads nested dipole coordinates. Inspect/label
  components opens ``pop_prop`` and stores rejection flags on OK.
  MRI head-model creation and eLORETA stay disabled, with a tooltip that
  names the missing FieldTrip step and the template or autofit alternative.
  (#675)
- File > Preferences no longer shows the EEGLAB options that have no meaning
  in Python: two-file saving, the switch for saving fields as individual
  variables, the parallel toolbox, memory-mapped arrays, single precision, the
  EEG object, RMS scaling of ICA activities, Show advanced options, plugins
  pending approval, and HTML in graphics. The header of ``pop_editoptions``
  says why for each. Their keys and defaults stay in ``EEG_OPTIONS``.
  ``pop_saveset`` no longer reads ``option_savetwofiles`` and ``pop_loadset``
  no longer reads ``option_memmapdata``: a new dataset is saved in one file
  unless ``savemode="twofiles"`` is passed, and a sidecar is memory-mapped
  only with ``memmap=True``. (#709)
- File menu and data I/O follow the Nov 23, 2026 audit. BIDS import writes
  ``derivatives/eeglab`` and refuses to resave a raw BIDS file. ``pop_saveset``
  replaces the ``.set`` and ``.fdt`` only after both temporary files are
  written. ``pop_savestudy`` writes an EEGLAB MATLAB v6 ``.study`` and still
  reads JSON. ``pop_chanevent`` evaluates ``X>50`` as numbers, and epoched
  ``pop_export`` uses column-major order and LF line endings. CNT events copy
  the reader's 1-based offset and do not set a duration. The BIDS export
  wizard runs with no dataset loaded. Participant and event editors write one
  row per subject and the events.json field table. Segmented MFF imports
  are in microvolts, with epoch timing and event-track events. A ``.study``
  cluster ``sets`` matrix stays numeric, including the MATLAB v7.3 fallback.
  Datasets stay float64; ``option_single`` has no effect. Electrode
  coordinates use six digits after the decimal, and a missing coordinate
  stays ``n/a``. Save study keeps the resaved datasets in the session.
  Quit and study resave use the same raw-BIDS refusal as ``pop_saveset``.
  Replacing a mapped ``.fdt`` leaves an open array view readable; on Windows
  that resave is refused until the view is closed or the dataset is saved
  as a new file. (#673)
- Dialogs with a fixed window size share the window height among their rows, as
  EEGLAB's ``supergui`` does, instead of stacking the rows at the top above an
  empty band. About fifty dialogs of the File, Edit, Tools and Plot menus take
  their whole window. ``pop_importdata`` sizes its columns by their weights and
  shows EEGLAB's note on channel location files. (#700)
- ``EEG["etc"]["pamica"]`` records pAMICA sample rejection with the EEGLAB
  settings: ``do_reject`` off, ``maxrej`` 3 (EEGLAB's ``numrej``), ``rejsig``
  3.0, ``rejstart`` 2 and ``rejint`` 3. The outcome is ``rejection_passes``,
  ``n_good_samples`` and ``n_rejected_samples``, counts only. With rejection
  on, ``returned_iter`` is the iterate the weights come from and ``best_iter``
  is omitted. (#674)
- ``pop_biosig`` keeps the BDF trigger events when ``channels`` leaves out the
  ``Status`` channel, as EEGLAB does. (#747)
- ``topoplot`` averages sensors that MATLAB ``griddata`` treats as the same
  point. A separation equal to the axis tolerance stays separate, matching
  ``mergesimpts`` strict ``<``. ``plotchans`` selects 1-based channel indices,
  including a single index. A non-finite value drops that channel from the
  locations and the values together. One extra channel location is the common
  reference and is left off the map. One distinct location raises
  ``ValueError``; MATLAB ``griddata`` returns a non-finite map.
  ``pop_topoplot`` option text follows MATLAB ``eval(['{ ' options ' }'])``:
  cells, nested brackets, commas, semicolons, doubled quotes, and a trailing
  comma. A cell inside ``[]`` or a ``%`` comment raises ``ValueError`` naming
  ``pop_topoplot`` and the text.
  (#670)
- ``clean_windows`` names itself when fewer than eleven windows make a fit
  width round to 1 or less, and the error says to use a longer recording or
  set ``WindowCriterion`` to ``'off'``. EEGLAB's ``fit_eeg_distribution.m``
  line 126 then fails in ``bsxfun``: ``histc`` of the one-row slice is a row
  and ``logq(1:end-1,:)`` is empty. The nested copy in ``asr_calibrate.m``
  transposes that row (line 397). Five windows after burst rejection is the
  case (#664).
- When ASR calibration is shorter than one RMS window after channel cleaning,
  ``pop_clean_rawdata`` still removes bad windows. EEGLAB's
  ``clean_artifacts.m`` lines 270-275 return the channel-cleaned recording
  before that stage. The GUI preset on the 1024-sample crop starting at
  sample 1034 keeps 26 channels either way; EEGLAB keeps all 1024 samples
  and EEGPrep keeps 551. The calibration section has 28 samples
  (``asr_calibrate.m`` line 190) (#663).
- Equivalent-dipole fits follow FieldTrip ``fminunc`` settings. The
  forward difference is ``sqrt(eps)*sign'(x)*max(|x|, 10 mm)``, FieldTrip's
  ``TypicalX``, and the scaled BFGS update follows MATLAB's search
  directions. ``MaxFunEvals`` is ``2*MaxIter*n``. The bracket end ``a`` is
  the last step that met sufficient decrease. Sectioning keeps the next trial
  at least 10% of the interval from ``a`` and 50% from the other end, and
  stops when
  ``(a - c) * phi'(a)`` is at most ``eps(max(1, |f|))``. The
  finite-difference gradient reuses the function value already
  computed at that point. Component 3 of the MNI fit matches EEGLAB and stays
  inside the brain mesh. ``coregister`` reads ``.elc`` and ``.elp`` templates
  and uses the FieldTrip traditional warp. ``eeg_checkset`` rebuilds an empty
  ``icawinv`` from ``icaweights*icasphere``. ``pop_leadfield`` stores explicit
  source points and the LORETA-KEY grid on that solver. ``pop_dipfit_loreta``
  checks the stored leadfield and then reports that eLORETA is not bundled.
  (#660)
- After ``eeg_eegrej`` removes every sample, ``trials`` is 1. EEGLAB keeps a
  stored 0, because ``eeg_checkset`` skips the ``size(data,3)`` correction
  when ``EEG.data`` is empty (``eeg_checkset.m`` lines 792-827). Continuous
  data is one trial (lines 49-50). The boundary at latency 0.5 stays, and
  ``xmax`` is ``xmin - 1/srate``. (#661)
- ``eeg_store`` fills a slot whose ``data`` is empty, including a struct
  element created by assigning nonconsecutive indices. ``gethelpvar`` still
  returns an empty Python string for an unknown name; the MATLAB comparison
  presents that string as ``''``. ``importevent`` and ``pop_importdata`` do
  not resolve a variable name in the caller workspace. ``pop_editeventfield``
  leaves ``eventdescription`` unchanged when the named field is absent. (#430)
- ``eeg_matchchans`` keeps the matched channel index on every match.
  ``eeg_matchchans.m`` clears that index on each pass, so only the last
  match keeps ``bigchan``. ``hungarian`` returns one minimum-cost assignment;
  when several assignments share that cost it can differ from the
  Carpaneto-Toth order in ``hungarian.m``. ``rmart`` validates ``eogchan``
  before it reads the file. ``rmart.m`` returns early whenever the sample
  count divides evenly by the channel count, so that check never runs.
  ``pop_chanedit``, ``eegh``, ``eeg_readoptions``, ``gethelpvar``,
  ``pop_reref``, ``reref``, ``pop_resample``, ``pop_mergeset``,
  ``pop_newset``, ``pop_clust``, ``pop_adjustevents``, ``std_makedesign``,
  and ``std_selectdesign`` read MATLAB struct arrays and cell arguments.
  ``runica(..., return_activations=True)`` returns the component activations
  as a seventh output. (#430)
- ``pop_rmbase`` history uses the same ``vararg2str`` text as ``pop_rmbase.m``:
  empty ranges are ``[]``, a consecutive point range is ``1:50``, and arguments
  are joined with a comma and no space. ``reref`` appends ``refloc`` location
  records, including a structured channel, and returns the flattened
  channels-by-frames array. ``reref.m`` rereads ``size`` after that append.
  ``rejtrend`` leaves every trial unmarked when the window is longer than the
  epoch. ``finputcheck`` reads a nested size-1 character cell as a string, so a
  type such as ``{'integer','string'}`` and a size-1 ``mode`` name validate.
  ``pop_saveset`` reads structured ``chanlocs`` and ``epoch`` fields by name.
  ``pop_select`` keeps the dataset when every channel is removed. (#430)
- ``epoch`` now extracts epochs from a data matrix, as ``epoch.m`` does.
  Use ``pop_epoch`` to epoch a dataset. It accepts positional name/value
  pairs and returns 1-based column indices, a ``newtime`` row, and event
  cells. ``gauss`` returns a row.
  ``eeg_lat2point`` reads a ``timewin`` row with linear indexing.
  ``pop_loadset(filename, filepath)`` is the older two-argument form.
  ``pop_expica(EEG, whichica, filename)`` follows that argument order.
  ``pop_copyset`` and ``pop_delset`` keep a structure-array dataset list and
  accept whole-number indices. ``pop_editeventfield`` indices past the
  current event count append events. Two empty dicts compare equal.
  ``near.m`` leaves its result false when a struct has no fields.
  EEGPrep treats those empty ``EEG.etc`` and ``EEG.roi`` dicts as the
  same structure (#430).
- Functions that receive EEGLAB recordings accept MATLAB struct arrays, cell
  arrays, empty arrays used where MATLAB tests ``isempty``, and whole-number
  doubles used as counts or 1-based indices. ``getkeyval``, ``blockave``,
  ``shortread``, ``floatread``, ``vararg2str``, ``readlocs``, ``runica``
  ``pca``, ``epoch``, ``pop_epoch``, ``pop_select``, ``pop_copyset``,
  ``pop_saveh``, ``pop_chancoresp``, ``pop_editeventvals``, ``pop_selectevent``,
  ``eeg_store``, ``eeg_retrieve``, ``eeg_decodechan``, ``eeg_getepochevent``,
  ``eegh``, ``finputcheck``, ``forcelocs``, ``clean_artifacts``, and
  ``unique_cell_string`` are included. ``pop_select`` channel indices stay
  0-based (#430).

- MATLAB row, column, 1-by-1, and character-matrix shapes are applied when
  results leave through the output transport. Python callers still receive
  1-D vectors, scalar indices, and comment strings. ``eeg_matchchans`` records
  the source index on every matched channel. EEGLAB's ``eeg_matchchans.m``
  assigns ``bglocs(1).bigchan = []`` inside the matching loop, so a match to
  the first large channel loses its index. ``pcsquash`` returns the
  eigenvectors of the symmetric decomposition sorted by descending eigenvalue.
  EEGLAB's ``pcsquash.m`` uses ``eig`` and does not flip signs, so EEGPrep does
  not force each eigenvector's largest-magnitude entry to be positive (#430).

- ``asr_calibrate`` raises ``ASRCalibrationError`` when an RMS fit width
  rounds to zero, which happens for two or three 0.5 s windows at the default
  quantiles. ``clean_artifacts`` and ``pop_clean_rawdata`` skip burst repair,
  keep the sampling rate, and still remove bad windows. EEGLAB indexes that
  width and ``clean_artifacts.m`` lines 270-275 return before restoring the
  rounded sampling rate and before the window stage (#651).
- ``pop_loadstudy`` reads an EEGLAB MATLAB ``.study`` file as well as
  EEGPrep JSON. MATLAB ``char`` arrays are decoded as Latin-1. Dataset
  paths stored under the previous study directory are rebased onto the
  directory that contains the file, and ``option_storedisk`` selects a
  header-only or full data load. The load calls ``std_checkfiles``, as
  EEGLAB's ``pop_loadstudy.m`` does. A ``changrp.erpdata`` cell whose cells
  have different lengths stays a cell. Measure arrays saved in the STUDY
  stay in place; EEGLAB clears those in-memory copies because it reloads
  them from separate files. ``eeg_getversion`` reports the installed
  EEGPrep version. A source checkout of EEGLAB reports ``'dev'`` from the
  copy embedded in ``eeg_getversion.m``; the numeric collapse is the same,
  so ``11.3.2.4b`` is ``11.324``.
- Time axes, frequency grids, and cycle grids that are returned or used to
  pick a sample follow MATLAB ``linspace`` (``start + i * (stop - start) / (n - 1)``,
  last sample equal to the stop, one sample equal to the stop) or the colon
  or ``logspace`` in the EEGLAB source. ``EEG.times`` for 7 points from 0 to
  1 ms differs in the sixth sample from NumPy. ``envtopo`` uses
  ``xmin:sampint:xmax`` in seconds. The ``newtimef`` ERP time base ends at
  ``tlimits(2)+0.000001``. ``gauss`` uses ``-sds:incr:sds`` and fdlibm
  ``exp`` on the whole window. ``dftfilt`` evaluates its phase and Hanning
  taper with fdlibm ``sin`` and ``cos``. Log-spaced widths use fdlibm ``10.^x``. Histogram centers,
  FDR thresholds, trend regressors, the ``dftfilt`` phase grid, color-bar
  ticks and labels, DIPFIT scan grids, and the topoplot mesh follow the
  same rule. A constant ``hist2`` widens a zero span before that spacing,
  so the bars have a width. The plotted head outline keeps 100 points,
  spaced with MATLAB ``linspace``; EEGLAB's circle uses 201. Colormap
  samples, pixel bin edges, scroll ticks, log-image tick marks,
  ``signalstat`` histogram centers, the blank scalp placeholder, and
  contour levels are unchanged: EEGLAB does not build them with
  ``linspace`` or a colon (#568).
- ``clean_windows`` ranks a channel whose window RMS values are all equal as the highest score in every window, so the channel uses a high-amplitude bad-channel slot (#642).
  On the 17-channel crop from sample 4097, with cutoff 3, ``ref_maxbadchannels`` 0.075, and a 1 s processing window, the calibration reference keeps 241 samples.
  An all-zero channel stays exactly zero through ASR. MATLAB's ``sqrtm`` leaves a roundoff residual on that channel (#643).
- A pAMICA fit runs at its ``threads`` argument for torch intra-op and the NumPy and SciPy BLAS and OpenMP pools, then restores those counts.
  ``EEG["etc"]["pamica"]["threads"]`` stores that count when the pools actually used it, and replaying the record runs at the same count.
  The OpenMP check recognizes Torch's ``libiompstubs`` library by its filename. Any other OpenMP pool that is not at the requested count still raises.
- ``pop_runica`` with ``runica`` reduces a rank-deficient recording, including
  an average-referenced one, to the estimated data rank and records that
  ``pca`` value in history. An explicit ``pca`` is kept. ``eeg_runica``
  applies the same reduction when ``pca`` is omitted, and ``bids_preproc``'s
  runica stage calls ``eeg_runica``, so that stage inherits it. A direct
  ``runica`` call still spheres every channel; that sphere is not meaningful
  along the average-reference null direction. On the average-referenced
  tutorial recording, EEGLAB's scaled ``icawinv * icaweights * icasphere * data``
  leaves its own rank-31 projection by 5.7e-8; EEGPrep's product stays
  within 5.4e-13 (#567).
- ``clean_channels``, ``clean_channels_nolocs``, ``clean_windows``, and
  ``clean_flatlines`` return the noise scores, correlations, flags, window
  offsets, and z-scores they already compute when ``return_diagnostics=True``.
  Default return values are unchanged. Channels that are flagged and then
  kept are reported separately, and that case does not write an all-false
  ``clean_channel_mask`` (#535).
- ``clean_channels`` accepts ``seed`` (default 5489), draws RANSAC subsets
  from ``numpy.random.RandomState`` in the same order, and records the seed
  in the diagnostics (#540).
- The clean_rawdata guide and the cleaning, filtering, and selection
  docstrings record which calls replace float32 samples with float64, which
  return the same object, and which leave the input unchanged. Copy a
  dataset first when the original recording must be preserved (#541).
- An empty ``EEG.dipfit`` array is treated as missing dipole settings.
- Extended channel properties open the topography, ERP image, and spectrum
  dashboard. Extended component properties open that dashboard with the
  topography grid, and a map click opens the selected component. A component
  request with no ICA names ``pop_runica``. Stored classifier rows that do
  not match the current decomposition are refused.
- Plot > View extended channel properties and Plot > View extended component
  properties stay available beside Tools > Classify components using ICLabel.
- Changing the DIPFIT head-model menu fills the file fields for the selected
  template. Browse is enabled for a custom head model.
- The leadfield dialog's LORETA-KEY choice builds a 20 mm in-head grid. The
  leadfield uses the selected head model. ``pop_dipfit_loreta`` names
  ``pop_leadfield`` when no leadfield is stored.
- Autofit accepts the plot text ``'normlen' 'on'`` and shows the dipole
  figure. A ``linspace`` string entered for the coarse-fit grid stays in the
  history command.
- ``reref`` and ``pop_reref`` sum an average reference in float64 and cast
  once back to the input dtype, so a float32 recording stays float32 and the
  result does not depend on the BLAS kernel or thread count. On the
  64-channel float32 ds003061 sub-001 recording (194048 samples, peak
  259369.28125 µV), EEGLAB's single-precision product differs from this
  correctly rounded float32 result by at most 0.15625 µV (RMS
  0.004684294629 µV). The same EEGLAB result differs from an OpenBLAS
  Haswell float32 product by 0.109375 µV (RMS 0.00235126327796 µV), and
  that Haswell result changes with the thread count. Correctly rounded
  float32 is at most 0.0078125 µV from the exact real average (RMS
  0.000584188801266 µV) (#579).
- **BREAKING: ICLabel needs the** ``iclabel`` **extra, and** ``eegprep[torch]`` **no longer enables it.**
  ``iclabel`` and ``pop_iclabel`` now classify with ``onnxruntime``, the Open Neural Network Exchange (ONNX) runtime, instead of PyTorch.
  The package ships ``iclabel.onnx``, the full-precision network, and ``iclabel_int8.onnx``, an 8-bit copy for browsers, in place of ``netICL.mat``.
  Migration: install ``pip install "eegprep[iclabel]"`` (``onnxruntime`` 1.20 or newer) where you installed ``eegprep[torch]`` for ICLabel.
  Code that reads ``netICL.mat`` from the installed package must read ``iclabel.onnx`` instead.
  The ``torch`` extra now installs ``torch`` and ``onnx`` only for rebuilding the packaged networks from ``netICL.mat`` (see :ref:`releasing`),
  and ``eegprep[all]`` includes ``iclabel`` as well as ``torch``.
- ICLabel probabilities from ``iclabel`` and ``pop_iclabel`` equal the PyTorch network's to about 1e-6, so existing results do not move.
  The native network is the full-precision ONNX export of ``netICL.mat``.
  The 8-bit ``iclabel_int8.onnx`` is for the browser only.
  On the frozen evaluation set of 217 components its class probabilities differ from the full-precision network by at most 0.01346, and all top-1 labels and all keep-or-reject decisions agree.
  That set is dominated by one class and says nothing about Heart, Line Noise, or Channel Noise;
  see :ref:`iclabel_measured_agreement` for the criteria, the numbers, and the caveats.
  Because the two networks differ, ``EEG["etc"]["ic_classification"]["ICLabel"]`` now also holds ``network``, the name of the packaged file that ran, next to ``version``, which keeps EEGLAB's meaning.
  MATLAB EEGLAB ignores ``network`` and neither writes nor clears it; EEGPrep removes a stale one when ``engine='matlab'`` or ``'octave'`` classifies.
- Added the asynchronous ICLabel path for Pyodide and Emscripten, which run Python in the browser through WebAssembly.
  It classifies through ONNX Runtime Web (the JavaScript build of the ONNX runtime) and the host-provided ``globalThis.eegprep_iclabel_web`` bridge described in :doc:`user_guide/plugins`.
  ``iclabel_async`` and ``pop_iclabel_async`` keep the native post-processing, the console history, and the GUI and console session synchronization.
  ``ALLCOM`` keeps the ``await`` form of the command so that ``await eegh(n)`` replays it, but the dataset's own history records ``EEG = pop_iclabel(EEG, 'default');``, so a ``.set`` file saved from the browser replays in MATLAB EEGLAB.
  The synchronous ``iclabel`` and ``pop_iclabel`` raise ``RuntimeError`` there.
  Browser execution is checked against native classification for parity.
  The bridge also exposes the ``modelBytes`` it was created from, and every call compares their SHA-256 digest with the packaged ``iclabel_int8.onnx``, so a stale or wrong model raises ``RuntimeError`` instead of classifying silently; a bridge result with a NaN or infinite probability raises it too.
- ``eegh(n)`` in ``eegprep-console`` returns an awaitable only when history entry ``n`` has a top-level ``await``, such as ``EEG = await pop_iclabel_async(EEG, 'default');``.
  Run it with ``await eegh(n)``; other entries, including ones that only mention ``await`` inside a string, still run immediately.
- ``EEGPrepSession`` gains a dataset freshness API so that long-running asynchronous work can tell whether the selected dataset changed while it ran: ``dataset_state_token()`` returns a ``DatasetStateToken`` and ``require_dataset_state_unchanged(token, function_name)`` raises a ``RuntimeError`` when the selection or the dataset content changed.
  A result computed against a dataset that changed in the meantime is discarded with that error instead of being committed to the wrong dataset.
  The developer notes in :doc:`user_guide/contracts` describe the contract.
- ``psutil`` and ``pyedflib`` stay in the base install and now carry the environment marker ``sys_platform != 'emscripten'``, because Pyodide has no build of either.
  The base requirement set resolves under Pyodide, so ``micropip.install("eegprep")`` works in the browser.
  Their import sites are lazy: EDF and BDF output of ``pop_writeeeg``, memory-based reservations in ``num_jobs_from_reservation``, and the free-memory fallback of ASR raise an ``ImportError`` that names the cause there, and GDF output and an explicit ASR ``max_mem`` work.
- Added a pinned Pyodide 0.29.5 harness and a continuous integration (CI) gate that installs the working-tree wheel, runs a sample-data smoke pipeline, checks the browser ICLabel result against native, and records one-thread ``runica`` and Picard benchmarks plus benchmarks of the matrix products (basic linear algebra subprograms, BLAS) that ``runica`` performs.
  The harness needs ``uv``, Node.js 22 or newer, and Bun (``bun install --frozen-lockfile`` from ``tools/pyodide/bun.lock``); see :doc:`pyodide_benchmark`.
  Pyodide Web Workers are documented as the browser responsiveness and independent-job concurrency boundary, not as threading inside one independent component analysis (ICA) run.
- ``runica`` can use ``scipy.linalg.blas.dgemm`` for its matrix products under Emscripten; native platforms keep ``numpy.matmul``.
- ``eegprep_lean.to_eeg`` fills ``chanlocs`` from the electrode positions a NEMAR store declares, which ``load_recording`` now reads into ``Window.electrodes``.
  A channel is matched to the entry for exactly its label, and gets ``X``, ``Y`` and ``Z`` in millimeters in EEGLAB's ALS frame, ``sph_theta``, ``sph_phi``, ``sph_radius``, ``theta`` and ``radius``.
  ``pop_load_frombids`` gives the same values from the same ``electrodes.tsv`` and coordsystem file, except where the import guesses a unit or assumes a system.
  The import also reads a coordsystem whose ``EEGCoordinateSystemDescription`` is ``EEGLAB`` as ALS whatever ``EEGCoordinateSystem`` says.
  A store carries no description, so a RAS system with that description is turned by 90 degrees here.
  The converter writes no such description today, and reading it here is a follow-up if it ever does.
  A unit or coordinate system outside the BIDS appendix fills no positions and is never guessed.
  ``EEG["etc"]["nemar"]["locations"]`` records what the store stated, how many channels were located and, when none was, why.
  A store that declares no positions gives ``chanlocs`` of labels alone, as before.
  With these locations ICLabel's feature extraction runs on a recording read from a store (#625).
- ``eegprep_lean`` reads a store's electrode positions as NEMAR's locations digest defines them.
  JSON integers are read as binary64, so an integer too large for a float, such as one of 400 digits, leaves its channel without a position instead of failing the read, and an integer literal of more than 4300 digits no longer raises ``ValueError``.
  Every zero is read as ``+0.0`` whatever its spelling, so two stores that differ only in a signed zero give the same ``chanlocs``.
  ``pop_load_frombids`` keeps the sign of a zero that a float column of an ``electrodes.tsv`` spells with a minus sign, so for such a file ``Y`` and ``theta`` can differ in sign between the two routes.
  A store whose ``electrode_positions`` is not an object raises ``ElectrodePositionsNotAnObject``, an ``IndexError_``, which names the refusal.
- ``pop_runica(EEG, icatype="pamica")`` decomposes with pAMICA, the PyTorch implementation of AMICA,
  through the new ``eeg_pamica``.
  Install it with the ``pamica`` extra, ``pip install "eegprep[pamica]"``.
  The decomposition is computed by the ``pamica`` package, through ``pamica.AMICA(backend='torch').fit``, and not by EEGLAB's AMICA binary.
  Reproducibility is pamica's promise: the same seed, data, settings and versions give bit-identical weights in float64 on the CPU with one thread, on one machine.
  Settings you do not pass take eegprep's ``runamica15`` defaults.
  ``EEG["etc"]["pamica"]`` records the pamica version, backend, pipeline and the settings that reproduce the run, and a fit that stops on ``max_iter`` reports ``did_converge`` false.
- ``clean_asr(EEG, return_state=True)`` returns ``(EEG, state)``, where
  ``state`` is the calibration state before processing plus the sampling
  rate, the channel labels, and the processing arguments.
  ``clean_asr(EEG, state=state)`` skips calibration and gives identical data
  for the same EEG, for Euclidean, ``useriemannian="calib"``, and full
  Riemannian ASR. A state from another sampling rate or channel order is
  refused, a state is checked as a stored document is, and a recorded
  ``maxmem`` that is ``None`` or below the processing overhead warns, because
  the output then depends on the free memory. ``asr_state.state_to_json`` and
  ``state_from_json`` write and read the state as plain JSON without loss.
  A call with neither argument is unchanged.
- ``pop_eegfiltnew`` appends each applied FIR design to
  ``EEG["etc"]["eegfiltnew"]``, including the sampling rate, affected
  channels, phase, cutoffs, order, transition width, ``revfilt``, and the
  coefficients that were applied. ``design_eegfiltnew`` is the public
  designer. The ``(EEG, com)`` return and history command are unchanged
  (#537).
- ``clean_asr`` raises ``ASRCalibrationError`` when the selected reference
  is shorter than one 0.5 s RMS window. That reference is not replaced by
  the rest of the recording (``asr_calibrate.m`` line 191).
- The nightly fuzz oracle receives the exact float64 input and reads each
  saved array as the class MATLAB holds. ``save -v7`` may pack an
  integer-valued double into smaller storage; that array still compares as
  float64. Epoched input is compared in the shape ``pop_loadset`` holds:
  a 2-D channel-by-frame array whose frame count is a multiple of ``pnts``
  is the 3-D epoch array, and a two-file one-trial array has no trailing
  singleton.   A ``pop_epoch`` result with no trials is compared and the
  pipeline stops there. Suspending ``option_single`` restores the options
  file and reloads it into the MATLAB session. NaN, +Inf, and -Inf are compared separately, and a MATLAB
  exception or a cleaning wrapper that returns its input is filed as an
  oracle failure. ``clean_windows`` sorts a one-channel score across
  channels. A one-channel reference shorter than one RMS window raises
  ``ASRCalibrationError``; EEGLAB's sort can reach the fit first. ASR
  calibration raises ``ASRCalibrationError`` when a fit width rounds to zero,
  including a reference that leaves two or three RMS windows. ``clean_artifacts``
  still keeps the sampling rate and runs window removal
  (#576, #577, #578, #581, #582, #583, #584, #651).
- ``compute_spectra`` is exported from the package root and can be imported
  without Matplotlib. It returns Welch density in dB on the FFT grid, with
  1 Hz spacing when the sampling rate is an integer and the record is at
  least one second. That is a density sample at each grid frequency, not
  power integrated over a band. Epochs are averaged in linear power before
  the dB conversion. ``line_noise_excess_db`` subtracts the mean of the
  neighboring dB bins, and ``channel_robust_amplitude`` is a normal-scaled
  MAD (about 1.4826 times the raw MAD) in the units of the data. A requested
  line above Nyquist raises ``ValueError``. ``spectopo`` numeric output is
  unchanged. Importing ``eegprep.functions.sigprocfunc`` no longer loads
  Matplotlib; its plotting helpers load on first use (#536).
- ``eeg_checkset`` turns a missing or empty ``etc`` into ``{}`` and leaves
  ``eeglabvers`` unset. A ``.set`` file written with an empty ``etc`` reloads
  as a dictionary, so ``clean_flatlines``, ``clean_drifts``, and
  ``clean_windows`` can store their results (#533).
- ``pop_load_frombids`` stores a missing channel coordinate as an empty
  array, including a channel with no row in ``electrodes.tsv``. Saving and
  reloading that dataset keeps the empty coordinates (#538).
- Component-envelope comparison can choose two datasets from a longer list.
  The two-dataset limit applies after that choice.
- ``pop_envtopo`` history names ``EEG([i j])`` when the dialog or ``subindices``
  supplies those ``ALLEEG`` numbers. A two-dataset list with no indices is
  recorded as ``pop_envtopo(EEG, ...)``. Replaying ``EEG([3 1])`` keeps
  ``[3 1]``.
- ``pop_timtopo`` history replays in the console with the EEGLAB argument
  order: time range, scalp-map latencies, then the plot title.
- ``eeg_getdatact`` computes component activity when ``icaact`` is missing,
  empty, or ``None`` (#506).
- ``gauss`` with one frame returns ``exp(-sds**2)``, the single sample at
  ``-sds`` (#507).
- ``pop_chansel`` reads selection text with the shared tokenizer. An empty
  quoted token is an empty label, and a brace-wrapped list uses the labels
  inside the braces (#508).
- Plot menus keep channel spectra when a dataset has no usable channel
  coordinates, share one amplitude scale and a calibration bar across channel
  ERP arrays, and compare two datasets in ``Plot > Component ERPs > With
  component maps`` (F71, F72, F73, F74, F76).
- Component 3-D maps use the jet colormap and a per-map color scale. The
  channel-location plot reports how many electrodes are drawn and toggles
  each label between its name and its number (F77, F78).
- A reversed or out-of-range spectrum window raises ``ValueError`` from
  ``spectopo`` and names the required ``[lo hi]`` bounds (F79).
- Plot history is stored as MATLAB ``'key', value`` text, including
  ``figure;`` before spectrum, array, and latency-map plots. The console
  replays that text. Preferences history records each option whose value
  changed (F82, F99).
- Comparing datasets draws one panel per channel, and the legend colors match
  those traces. Event latency statistics use epoch-relative milliseconds. The
  statistics figure shows the trimmed mean, the quantiles, and the
  Kolmogorov-Smirnov result, and it marks the selected channel (F83, F85, F87).
- ``topoplot`` raises ``ValueError`` when an interpolated map has ``None`` or
  empty channel locations. The message names ``topoplot`` and points to
  ``pop_chanedit`` or ``pop_readlocs``. A blank map with an empty location
  list still draws the head (#509).

- Import dialogs expose data shape, sampling, metadata, channel selection,
  ranges, event fields, units, alignment, and epoch options. Cancel preserves
  the dataset and history; accepted imports update the GUI and console
  together (F10/F19/F21/F22). CNT and EGI Simple Binary imports use their
  native readers; BrainVision import returns float32 samples (F23).
- ASCII imports transpose samples-by-channels input, use float32 samples,
  keep channel locations and the dataset name empty unless supplied, and
  record the effective sampling rate. Epoch reshaping keeps consecutive
  samples together (F21).
- Event import rejects capitalized reserved fields with correction advice.
  History accepts NumPy arrays of field names and preserves NaN options.
  Epoch-file import requires explicit column names and header-line counts
  (F19/F22). Channel-event extraction retains both types when falling and
  rising edges coincide (F20).
- Presentation import offers type, latency, and duration column selection
  and records the choices for replay. ERPLAB import maps event lists and
  bin definitions onto existing events, with safe cancellation (F10/F31).
  CNT history retains the selected start and duration; ASCII history can
  replay imported channel metadata (F10/F21/F23).

- MFF import selects the recording folder, and the MNE extra installs the XML
  parser required by its MFF reader (F18). Missing XML support uses the shared
  optional-dependency error with the extra's installation command.
- Neuroscan ``.EEG`` import uses the native epoch reader and retains sweep
  events, channel calibration, and rejected sweeps (F119), matching EEGLAB
  ``loadeeg``/``pop_loadeeg`` (``accepttype='all'``). Generic File-IO
  also recognizes EGI Simple Binary ``.raw`` files (F23). Files ending in
  ``.eeg`` or ``.EEG`` use BrainVision when a sibling ``.vhdr`` or ``.ahdr``
  exists, including channel/sample selections and time-range imports.
  BrainVision time ranges use the same native reader and channel layout as
  full imports; ``blockrange`` converts seconds to samples at the header's
  sampling rate without requiring MNE.

- MATLAB v7.3 datasets preserve complete labels, nested references, empty
  events, and channel-major data even when dimensions coincide (F15, #497).
- Dataset and BrainVision readers require bare companion filenames in header
  references, rejecting directories, traversal, and Windows drives (#561).
  Adjacent symlinks into DataLad/git-annex storage remain supported. Invalid
  datasets and missing sample files give recovery instructions (F34).
  HDF5 field-decoding errors retain their specific exception rather than
  being reported as invalid MAT files.
- Save as preserves the two-file layout of loaded datasets and appends
  ``.set`` to extensionless names; ``savemode="onefile"`` explicitly embeds
  samples (F26).

- Long preference-file paths no longer push Preferences controls offscreen;
  the full path is available in the option-file tooltip (F89, #556).
- Console startup tolerates missing or closed logging streams and restores
  active handlers after the console exits (#556).
- Copying rejection marks between data and ICA fields does not require an ICA
  decomposition. Component processing and plots retain their ICA preconditions
  (F64/F81, #556).
- Saved preferences load in the interactive launchers. Imports and window or
  workspace constructors preserve in-process options, including when opening
  another GUI from a running console (F89, #556).
- Console history replay expands MATLAB colon ranges, including stepped ranges,
  and accepts the three-output dataset commands stored for EEGLAB. Stored
  history remains unchanged (Stream 2 handover and F27/F49/F94, #556).
- Component actions check for ICA before opening dialogs. Warnings identify the
  failing operation and preserve source errors; ICA and empty-result
  preconditions provide recovery guidance at the failure site. Help renders
  Markdown, updates are checked in-app, and File > Quit asks before discarding
  unsaved datasets (F47/F64/F81/F96/F97 and Quit audit, #556).
- Preferences exposes memory/storage and advanced options, saves GUI choices
  to ``~/.eegprep/options.json``, restores them on launch, and updates menu
  visibility immediately. Unsupported global preferences are disabled and
  documented; native-dialog choices stay out of MATLAB history. Clear retains
  the dataset-number confirmation dialog supplied by the data-safety fixes
  (F29/F89, #556).
- Dataset processing warns before overwriting multiple selections, rejects empty
  results, and opens Dataset info after merging. Session scripts and copy/select/
  store commands use runnable EEGLAB forms and concrete indices; saved file
  history separates filename and filepath (F27/F38/F42/F49/F90/F94, #556).
- Main-window menus retain their Qt objects across dataset refreshes and nested
  dialogs, including failed imports (F54/F121/F30, #556).
- The main window shows channel-reference consensus, consistent epoch-time
  precision, total dataset memory, and mixed ICA status. Single-dataset selection
  and empty-result recovery keep the Datasets menu usable; component scrolling
  and ICLabel menus follow EEGLAB availability (F1/F95/F2/F3/F4/F5/F38/F93, #556).

- Channel locations: enable Read, Look up, Plot 2-D/3-D, head-center optimization,
  rotation, transforms, coordinate conversions, head radius, type/reference
  editing, insertion/deletion, and both Save actions. Navigation and action
  history preserve edits in order, and datasets retain their data channels.
  Channel labels without coordinates trigger a lookup prompt using a packaged
  montage. Channel-edit history uses replayable MATLAB cell arguments
  (Stream 5, #550; F36, F49).
- Standard montage lookup applies the EEGLAB nose-axis rotation for
  ``standard_1005.elc`` and recognizes BESA ``.elp`` files. Reading polar
  ``.locs`` files uses an 85 mm head radius and preserves labels after repeated
  tabs. A lookup with no matching labels preserves existing coordinates
  (#550; F45, F46).
- ``pop_reref`` reference, exclusion, and related channel numbers, and
  ``eeg_interp`` channel numbers, are now **1-based** in scripts and GUI fields,
  matching ``pop_interp``. Existing scripts using NumPy row indices must add 1
  at these API boundaries; array indexing and low-level ``reref`` remain
  zero-based. GUI entry ``2 6`` excludes channels 2 and 6 and records those
  numbers in history. Console replay, CLI rereferencing, and spectral rejection
  use the same convention. Empty reference state displays as ``unknown``
  (#550, #569; F12, F61, F62, F70).
- Channel-coordinate edits reject nonnumeric or nonfinite values with a field
  name and correction instructions. This deliberately differs from the
  audited EEGLAB behavior that accepted ``theta='abc'``; a regression test
  locks the validation (#550; F43).

- Event selection records numeric criteria for numeric event codes and preserves
  string codes as text. Data selection preserves input precision; embedded
  save precision remains with the S1 stream (F50, #548).
- Cropping epoched data recalculates event latencies per epoch and preserves
  cached ICA alignment. The tutorial selection retains 129 inclusive samples
  and 8 events; the documented EEGLAB endpoint difference remains intentional
  (F44, #548).
- Select events warns when no events match and explains how to adjust the
  selection, including when boundary events are retained (F40, #548).
- About this dataset preserves comment line breaks, including blank lines, in
  the editor and saved comments (F48, #548).
- Extract epochs supports selecting several event types together in its picker
  (F124, #548).
- Parks–McClellan Estimate opens the ripple/attenuation sub-dialog and leaves
  the filter settings unchanged on Cancel (F101, #548).
- Event fields displays readable descriptions, supports editing them, and opens
  file pickers for existing and new fields, including paths with spaces (F100, #548).
- Data and ICA rejection menus fit within 1073×994 pixels and enable calculation,
  plotting, Help, and color controls. Calculated marks and history are retained
  when closing the menu. Probability and kurtosis PLOT open the scrolling
  rejection browser with calculated marks (F102/F105, #548).
- Select epochs or events opens tutorial datasets with MATLAB array descriptions
  and displays each readable description beside its corresponding field (F39, #548).
- Select data opens tutorial datasets whose channel types are empty MATLAB
  arrays. The channel-type picker is disabled when all types are absent or blank
  (release-readiness F37, #548).
- The Select data dialog validates channel numbers before conversion to
  Python indices. Range errors preserve the entered numbers and give the
  valid one-based range.
- The fuzz harness accepts platform-specific baseline-mean summation roundoff
  for ``pop_rmbase`` (#542) within four float64 eps times the largest finite
  output magnitude (floored at one). Larger gaps and other mismatch types
  remain findings. Baseline processing and stored tolerances are unchanged.
- The fuzz adapter converts EEGLAB's 1-based channel indices to Python
  ``pop_select``'s 0-based indices (#543). Duplicate-channel draws use the
  cropped channel count. Python out-of-range errors name ``pop_select``, the
  invalid indices, ``nbchan``, and the valid Python and EEGLAB/GUI ranges.
- A folder import returns ``STUDY`` and ``ALLEEG`` and records
  ``[STUDY ALLEEG] = pop_importbids(...)``. It does not pass ``return_study``,
  which EEGLAB rejects. A single file still returns that dataset. The history also
  keeps the dialog's ``recordings`` selection, along with task, session, run,
  and subject.
- ``pop_importbids(..., subjects=[1, 2])`` uses the same 1-based participant
  indices as the import dialog (``pop_importbids.m`` lines 163 and 281).
  Replaying the recorded ``'subjects', [1 2]`` command selects those
  participants. An index outside that list raises ``pop_importbids`` and
  names the valid range.
- ``pop_exportbids`` writes each study dataset under its own subject. The
  label comes from ``EEG.subject``, then the matching ``STUDY.datasetinfo``
  subject (``pop_exportbids.m`` lines 167-172). A dataset with neither set
  raises ``pop_exportbids: no subject info found...``. One dataset with no
  subject still uses the ``subject`` argument. ``createids`` assigns
  ``sub-001``, ``sub-002``, and so on to the unique subjects
  (``bids_export.m`` lines 605-608), so two sessions of one subject keep one
  id and ``participants.tsv`` has one row per subject. Session and run are
  taken from the dataset when they are set. The export dialog records a
  command that replays in ``eegprep-console`` with the dataset list, task,
  license, changes, and createids. EEGLAB leaves this command empty
  (``pop_exportbids.m`` lines 247-252).
- The BIDS import field "Import only the following participant indices"
  takes 1-based indices into ``participants.tsv`` order, or sorted ``sub-*``
  folder names when that file is missing (``pop_importbids.m`` lines 163 and
  281). The indices are mapped to subject labels before the file filter. A
  non-numeric or out-of-range value raises ``pop_importbids``. The history
  command records the numbers, for example ``'subjects', [1 2]``.
- ``pop_rejspec`` multitaper estimation stops each series on its own ``pmtm``
  test, ``sum(abs(S-S1))/nfft > tol``. A non-finite change stops that series,
  so one NaN sample returns instead of looping. Finite tutorial epochs are
  unchanged: ±30 dB and ±35 dB still mark nothing.
- Reject marked epochs records ``eeg_rejsuperpose`` only after the new-dataset
  dialog is accepted. Cancelling that dialog leaves the command history as it
  was.
- ``vararg2str`` continuous-array history uses MATLAB ``num2str``
  (``vararg2str.m:196-242``).
- ``pop_rejspec`` multitaper power is ``10*log10`` (dB). ``pop_rejspec.m:310``
  uses ``10*log`` (natural log). On ``eeglab_data_epochs_ica.set``, 15–30 Hz
  at ±35 dB marks no data epochs; EEGLAB marks epoch 37. At ±30 dB, EEGPrep
  marks no data epochs and no component epochs; EEGLAB marks data epoch 37
  and components 13, 14, 15, 26, and 79.
- ``pop_rejcont`` applies frequency limits to the real FFT bin frequencies.
  ``pop_rejcont.m:211`` stretches those bins with ``linspace`` from 0 to
  Nyquist. On ``eeglab_data.set``, 20–40 Hz at 10 dB keeps 27720 points in
  8 regions; EEGLAB keeps 28008 points in 9.
- ``pop_rejcont`` accepts a ``[min max]`` threshold and a cell of thresholds
  or frequency ranges (``pop_rejcont.m:172-177`` and ``pop_rejcont.m:239``).
  A single limit is still expanded to ``[-100 limit]``. On
  ``eeglab_data.set``, ``[-50 10]`` keeps 27720 points in 8 regions and
  ``[-5 10]`` keeps 3432 points in 17 regions.
- ``pop_rejcont`` history leaves ``eegplot`` out of the commented call
  (``pop_rejcont.m:370``). Accepting the marked regions records a separate
  ``pop_select( EEG, 'nopoint',[...]);`` entry (``pop_select.m:749``).
- A two-number threshold typed into the ``pop_rejcont`` dialog, such as
  ``-50 10``, stays ``[min max]``. ``pop_rejcont.m:147`` reads that field
  with ``str2double``, which becomes NaN and rejects nothing. On
  ``eeglab_data.set``, ``-50 10`` still keeps 27720 points in 8 regions.
- ``pop_rejcont`` with ``correct`` ``blank`` writes the zeroed samples back
  onto the dataset. A ``float32`` recording is copied by the floating-point
  conversion, so the zeros have to be stored explicitly. On
  ``eeglab_data.set``, 20-40 Hz at 10 dB with the default taper zeroes
  1312 columns.
- ``pop_eegthresh`` history uses the ``vararg2str`` form at
  ``pop_eegthresh.m:251-252``, with contiguous ranges collapsed. The
  reject flag is the value that was applied. ``pop_eegthresh.m:252``
  always writes 0, so replaying a scripted ``reject=1`` call in EEGLAB
  only marks the epochs. Dialog times use MATLAB ``num2str``:
  five significant digits below 1, and ``floor(log10(|x|))+5`` digits
  otherwise. The sample epoch file shows an end time of 1.9922;
  12.34567 is 12.3457 and 123.456789 is 123.4568.
- Update Marks shows the warning that epochs marked for rejection have been
  noted (``eeg_rejmacro.m:119-121``).
- ``pop_rejcont`` reports the Add trails field, the function name, and an
  example value when that field is not one number of seconds.
- Reject marked epochs history is ``pop_rejepoch( EEG, [1:6 9] ,0)``
  (``pop_rejepoch.m:101``).
- Reject marked epochs, for data and for ICA, stores the result with
  ``pop_newset`` (``eeglab.m:663-664`` and ``eeglab.m:676-677``).
- The reject-by-spectra dialog opens on FFT (``pop_rejspec.m:142-149``).
- Unchecking normalization in channel rejection relabels the threshold as
  an absolute limit (``pop_rejchan.m:86-89``).
- Multitaper spectra adapt until ``pmtm``'s convergence test on the full
  ``nfft``, with no iteration cap (``pop_rejspec.m:307-326``).
- ``pop_rejepoch(..., confirm=-1)`` follows ``pop_rejepoch.m:96-97`` and
  allows an empty dataset. Any other confirm value still names
  ``pop_rejepoch`` and tells you to clear a mark.
- ``pop_autorej`` reports which dialog field was not numeric, and shows a
  valid example, instead of a bare float conversion error.
- ``eeg_regepochs`` stores ``urevent`` as an array and inserts every regular
  event. ``pop_epoch`` drops an epoch whose window passes the end of the
  data and warns ``event N out of data boundary``.
- ``pop_eegthresh`` now opens the component dialog on components 1:5
  (``pop_eegthresh.m:120``) instead of every component.
- Reject marked epochs now builds ``rejglobal`` with ``eeg_rejsuperpose``
  before removing trials (``eeglab.m:663-677``). Rejecting every epoch raises
  a ``pop_rejepoch`` error that says how to clear a mark, instead of an empty
  dataset from ``pop_select``.
- Export marks to ICA reject now superposes data marks and copies
  ``rejglobal`` onto ``icarejmanual`` (``eeglab.m:661-662``). Export marks to
  data reject copies ICA marks onto ``rejmanual`` (``eeglab.m:674-675``).
- ``pop_rejchan`` now rejects probability and kurtosis channels with the
  two-sided mask from ``rejkurt.m:131`` and ``jointprob.m:133``, after the
  10% trimmed normalization at ``rejkurt.m:109-114``. The dialog offers
  Probability, Kurtosis, and Spectrum (``pop_rejchan.m:96``) and enables the
  frequency range only for Spectrum (``pop_rejchan.m:99-100``). History uses
  the ``vararg2str`` form at ``pop_rejchan.m:246``.
- ``pop_rejspec`` multitaper spectra follow ``pop_rejspec.m:307-326`` for
  the seven adaptive Slepian tapers and the ``eegthresh`` bin limits, and
  convert power with ``10*log10`` rather than the natural log at
  ``pop_rejspec.m:310``. On ``eeglab_data_epochs_ica.set`` that marks no
  epochs at ±30 dB or ±35 dB.
- ``pop_rejcont`` now rejects the trial-mean spectrum of overlapping windows
  and merges them with the rule at ``pop_rejcont.m:211-316``. On
  ``eeglab_data.set`` the 20-40 Hz, 10 dB settings remove 8 regions and keep
  27720 points. The scroll view uses the ``eegplot.m:457-473`` spacing, and
  the dialog has no Help button (``pop_rejcont.m:140``).
- Channel-mode automatic epoch rejection uses ``rejkurt``. ``pop_autorej.m:224``
  uses ``icarejkurt``, so on ``eeglab_data_epochs_ica.set`` EEGLAB keeps 75
  epochs and EEGPrep keeps 74.
- Clicking or dragging in the scroll window marks data again. The plot
  viewport was asked for ``mapToScene``, which only ``QGraphicsView``
  provides, so every left click raised ``AttributeError``. Continuous
  drags mark the 1-based sample range ``round(x * srate) + 1``
  (``eegplot.m`` lines 2110-2144). An epoched click marks or clears that
  whole epoch on mouse-down, including a one-sample epoch, and a drag does
  not spread to other epochs (``eegplot.m`` lines 2130-2135). Channel
  inspection, epoch inspection,
  and ICA component inspection share this path.
- Rejecting marked continuous data records ``EEG = eeg_eegrej( EEG, ...);``
  from the reduced two-column regions (``eeg_eegrej.m`` builds that command
  after ``combineregions``) and asks what to do with the new dataset through
  ``pop_newset``. Cancel keeps the original dataset and does not record the
  rejection. An empty mark does nothing (``eeg_eegrej.m`` lines 59-60).
- Tools > Inspect/reject data by eye shows the instruction dialog from
  ``pop_eegplot.m`` lines 180-186 before the browser opens. That menu
  calls ``pop_eegplot(EEG, 1)`` (``eeglab.m`` line 644). Cancel returns
  without opening the browser. Closing the dialog also stays on the
  current dataset; EEGLAB continues unless the button text is ``Cancel``.
  Plot > Channel data (scroll) passes ``reject`` explicitly
  (``eeglab.m`` line 683) and does not show the dialog.
- Rejecting marked epochs asks "Are you sure, you want to reject the
  labeled trials ?" (``pop_rejepoch.m`` lines 78-84) only when Reject is
  removing epochs. Update Marks does not ask. NO, or closing the dialog,
  leaves the epochs in place. YES removes them and opens ``pop_newset``.
  Clearing every mark and pressing Reject stores the manual marks as
  unmarked and does not add a rejection command. The history command uses
  ``pop_rejepoch( EEG, [..] ,0);`` (``pop_rejepoch.m`` line 101).
- File > Export opens the ``pop_export``, ``pop_writeeeg``, and ``pop_exportbids``
  dialogs (``pop_export.m`` lines 77-115, ``pop_writeeeg.m`` lines 52-80,
  ``pop_exportbids.m`` lines 48-83). ``pop_expica`` and ``pop_expevents`` stay
  file pickers, matching ``pop_expica.m`` lines 61-69 and ``pop_expevents.m``
  lines 67-73.
- File > BIDS tools opens the task, participant, and event dialogs from
  ``pop_taskinfo.m``, ``pop_participantinfo.m`` line 160, and ``pop_eventinfo.m``
  line 59. Values are stored on ``EEG.etc.bids`` so ``pop_saveset`` keeps them.
  An empty subject code raises an error from ``pop_participantinfo``.
- Importing a BIDS dataset replaces a missing ``chaninfo.plotrad`` or
  ``chaninfo.shrink`` with an empty array, so File > Save no longer fails while
  ``savemat`` is writing those fields. The import dialog matches
  ``pop_importbids.m`` lines 104-164, copies each dataset into
  ``derivatives/eeglab``, and returns the in-memory study with those datasets
  (``pop_importbids.m`` lines 839 and 892).
- ``pop_writeeeg`` keeps every EDF and BDF sample and every event annotation.
  EEGLAB ``writeeeg.m`` line 139 shortens a block longer than 1000 samples to
  one second (``round(srate)`` samples per record). Biosig then pads the file
  to that record boundary and fills the extra samples with the digital minimum,
  which reads back as the channel physical minimum. A 2112-sample recording at
  200 Hz is 11 seconds from EEGLAB and stays 2112 samples in EEGPrep.
  ``pop_writeeeg.m`` line 97 records the command without a ``LASTCOM`` prefix.
  Epoched data is concatenated after the same confirmation as lines 53-57.
- ``pop_export`` writes ``%.Nf`` decimal places (``pop_export.m`` line 179).
  The dialog label still says "significant digits" (line 93). ICA columns use
  component numbers (lines 187-191). A non-transposed time row is labeled
  `` Time`` (line 217). ``pop_expica`` writes ``save -ascii`` text
  (``pop_expica.m`` line 79) with each value formatted ``%16.7e``.
  ``pop_expevents`` follows ``eeg_eventtable.m`` lines 123-159: a ``number``
  column, first-seen field order, and ``%f`` numeric cells.
- ``pop_exportbids`` writes ``README``, ``*_eeg.json``, ``*_electrodes.tsv``,
  and ``*_coordsystem.json``. The electrodes and coordinate-system names drop
  ``task-`` and ``desc-`` (``bids_writeelectrodefile.m`` lines 32-49 and
  272-316). Event tables use ``onset``, ``duration``, ``sample``, and ``value``
  (``bids_writeeventfile.m`` lines 128-197), and a numeric type ``1`` is written
  as ``1``. ``validate_bids`` reports a missing README, ``*_eeg.json``,
  electrodes file, or coordsystem file. It runs the official bids-validator
  when ``bids-validator``, ``npx``, or ``deno`` is on PATH, and otherwise says
  the check was sidecars only and how to install the validator. It does not add
  ``eegprep_bids_validation.json`` to the dataset. The File menu exports a study
  only (``pop_exportbids.m`` line 33). ``pop_exportbids(EEG, folder)`` still
  writes one dataset from memory.
- BIDS import uses the ``value`` column as the EEG event type when that column
  exists (``bids_importeventfile.m`` line 14, ``pop_importbids.m`` line 181).
  ``trial_type`` is still used when ``value`` is absent. A ``nan`` event type
  is stored as an empty string. The import dialog's task, session, run, and
  recording selectors are the popup and listboxes from ``pop_importbids.m``
  lines 112-118, filled by scanning the folder. Empty session, run, and
  recording rows are omitted (lines 128-142).
- The export dialog's "Number of significant digits" field is passed through
  as ``%.Nf`` decimal places, which is what ``pop_export.m`` line 179 does
  with the string from line 93. The function default remains 7 decimal places
  (line 129). The dialog default remains 4 (line 94) and is the edit field's
  value, so pressing Ok without changing that field writes 4 decimal places.
- ``newtimef`` and ``timefreq`` keep every requested output time, including
  times that round onto the same sample. ``timefreq.m`` ``gettimes`` drops
  duplicates only when the index list is shorter than its unique values, so
  that drop never runs. A 128-sample epoch from -500 ms to 492 ms at 128 Hz,
  cycles ``[3, 0.8]``, and ``padratio`` 1 returns 111 times.
- ``timefreq`` spaces that time grid the way MATLAB ``linspace`` does:
  ``start + i * (stop - start) / (n - 1)``, and the last point is the end
  limit. Spacing the step first moved 26 of those 111 times by one unit in
  the last place, and five of them (including one in the baseline) crossed a
  half-sample, so every ERSP row picked up a constant dB offset.
- ``plotfresp`` accepts the symmetric and antisymmetric FIR filters that
  ``fir_filterdcpadded`` already runs. ``plotfresp.m`` line 67 compares
  coefficients with exact reversal, so a windowed-sinc highpass whose taps
  are linear-phase but not bit-identical raised "Onepass-zerophase filtering
  is only allowed for linear-phase FIR filters" and the default frequency-
  response plot never opened.
- ``eeg_interp`` limits a time range with inclusive ``EEG.times`` in
  milliseconds, on continuous and epoched data. A full-range list equal to
  ``[xmin, xmax]`` no longer restores the second-to-last sample. Pinned
  ``eeg_interp.m`` line 322 restores ``floor(t*srate)`` and stops short of
  the last sample; this follows the inclusive window in eeglab pull 980.
- ``pop_interp`` keeps a scripted ``t_range``. Pinned ``pop_interp.m`` line 61
  sets ``t_range = ''`` and interpolates the whole recording; the help text
  and a regression test record that difference.
- ``pop_interp`` channel indices are 1-based. Channel 1 is the first channel.
  Replayed history keeps those indices.
- ``runica`` extended kurtosis draws ``fix(rand*datalength)`` on the
  ``RandomState(5489)`` stream and divides by ``m2`` (``runica.m`` lines
  890-903). With ``posact`` off, component order uses sphered-channel energy
  (``runica.m`` lines 1472 and 1519).
- ``newcrossf`` defaults the frequency range to ``[0, 50]`` Hz
  (``newcrossf.m`` lines 396-397). A log scale still lifts a zero lower edge
  to 3 Hz (line 461). The previous default followed ``timefreq`` up to
  Nyquist, so a 128 Hz epoch with ``padratio`` 1 ran 6-64 Hz instead of 6-50 Hz.
- The cross-coherence and time-frequency dialogs show epoch limits with
  MATLAB ``int2str`` rounding, halves away from zero (``pop_newcrossf.m``
  line 87, ``pop_newtimef.m`` line 172), so 0.9996 s is ``1000`` ms. When
  the frequency field is empty and the epoch starts before zero,
  ``pop_newtimef`` sets ``winsize`` the same way (``pop_newtimef.m`` line
  292): ``xmin`` -0.1 s at 256 Hz is 26 samples.
- Sample indices that follow MATLAB ``round`` send halves away from zero.
  ``[25 800]`` ms at 100 Hz with ``xmin`` 0 starts at sample 3
  (``pop_newtimef.m`` lines 305-306; ``pop_newcrossf.m`` line 188 uses the
  same ``round``). The same tie is used for time-warp frames
  (``newtimef.m`` lines 630 and 635), the ``envtopo`` contribution window
  (lines 418-419), ``dftfilt`` tapers (lines 70-71), ``spectopo`` percent
  and window length (lines 320 and 895), scroll-window bounds and click
  latencies (``eegplot.m`` lines 1318-1319, 1403, and 2028-2029), rejection
  regions (``eegrej.m`` line 82), the kurtosis and joint-probability trim
  (``rejkurt.m`` line 110, ``jointprob.m`` line 115), scalp-map and epoch
  dialogs (``pop_topoplot.m`` lines 104 and 391, ``pop_headplot.m`` line
  159, ``pop_epoch.m`` line 122), and epoch latencies (``eeg_checkset.m``
  line 652).
- ``pop_newtimef`` takes the EEGLAB sample window (``pop_newtimef.m`` lines
  305-306) and passes those requested time limits into the decomposition.
  ``pop_newcrossf`` uses that same inclusive end. Pinned ``pop_newcrossf.m``
  line 189 omits the +1, so EEGLAB drops the last sample of a
  whole-millisecond limit; the help text and a regression test record that
  difference. The previous slice dropped the sample after that limit and evaluated
  the decomposition on the kept sample times, so an explicit baseline did
  not move the result.
- ``pop_fileio_brainvision_mat`` channel locations include empty ``ref`` and
  ``type`` on every channel. MATLAB ``eeg_checkset`` fills a missing
  ``chanlocs.ref`` with ``''`` (``eeg_checkset.m`` lines 1105-1117) and the
  checked structure also carries empty ``type``. An unknown channel variable
  is still appended once.
- ``pop_fileio_brainvision_mat`` reads a BrainVision Analyzer MATLAB export
  the way bva-io ``pop_loadbva.m`` lines 46-139 does: one variable per channel,
  ``SampleRate``, the ``t`` axis in milliseconds, and ``Markers``. Channel
  locations are converted with ``convertlocs(..., 'sphbesa2all')`` and the
  BESA angles are then removed (lines 101-103), leaving theta, radius, X/Y/Z,
  and spherical coordinates. A marker with an empty ``Description`` is
  skipped (lines 112-113). A name such as ``xFp1`` matches channel ``Fp1``.
  An unknown channel variable is appended once. ``pop_loadbva.m`` lines 61-65
  each call ``chanstruct(end+1)``, so EEGLAB appends four records (one named
  record and three empty ones). A MATLAB v7.3 file or any other ``.mat``
  layout raises an error instead of returning a one-channel guess. The
  history command remains ``pop_fileio_brainvision_mat``. The dataset
  filename is left empty so a later resave cannot overwrite the ``.mat``
  export.
- File > Clear dataset(s) and Edit > Delete dataset(s) from memory ask for
  confirmation in the same dialog as EEGLAB ``pop_delset.m`` lines 56-70
  ("Delete dataset -- pop_delset()", "Dataset(s) to delete:"). Cancel deletes
  nothing. With only one dataset loaded, the menu refuses and points at
  File > Clear study / Clear all. EEGLAB raises "Restart EEGLAB" for that
  case (``pop_delset.m`` lines 52-54) and also blocks a direct call.
  ``pop_delset(ALLEEG, index)`` still deletes the last dataset. A dataset
  number that is not loaded raises ``ValueError`` from ``pop_delset``
  (previously ``IndexError``). EEGLAB reports that case as
  ``Error: no such dataset``.
- ``pop_saveset`` checks that the ``.set`` file exists before it marks the
  dataset saved. If the parent folder cannot be created or the file is not
  written, it raises an error that names ``pop_saveset`` and the path.
  Creating a missing parent folder was already the behavior.
- Edit > Event values and Edit > Channel locations treat the number field as
  a goto. Enter shows that event or channel, and a number outside the list
  is clamped to the ends, as in ``pop_editeventvals.m`` lines 153-160 and
  571. An edit is applied to the record on screen before the arrows or a
  typed number leave it, and Ok records every edit. EEGLAB writes each field
  from its edit callback before navigation. A number that is still out of
  range raises an error from ``pop_editeventvals`` or ``pop_chanedit``
  instead of ``list index out of range``.
- ``pop_saveset`` resave writes only an existing ``.set`` file. File > Resave
  on a dataset imported from ``.vhdr``, ``.edf``, or another raw file opens
  Save as instead of replacing that recording. Any filename extension is
  replaced with ``.set`` (``pop_saveset.m`` lines 126-127). File > Save
  current dataset as asks before replacing that ``.set`` file. Typing
  ``test.edf`` writes ``test.set`` and does not ask about ``test.edf``.
  EEGLAB prompts
  when the filename is empty (lines 81-96). Its resave path then copies
  ``EEG.filename`` unchanged (line 192), which would overwrite a raw source
  if an importer had stored one. Resave here does not do that.
- ``pop_rmbase`` returns an empty dataset unchanged and logs a warning.
  That includes a zero-epoch result, such as epoching that selected no
  events, and continuous data with no samples. EEGLAB prints the same
  condition and returns (``pop_rmbase.m`` lines 69-71).
- ``eeg_eegrej`` inserts a numeric ``-99`` boundary when ``option_boundary99``
  is on and the first event type is numeric. ``eeg_boundarytype`` looks only
  at that first type. A text first type inserts ``boundary``. A later text
  type leaves the inserted ``-99`` in place until the event-consistency
  check turns it into ``'-99'`` (``eeg_eegrej.m`` line 144,
  ``eeg_checkset.m`` lines 395-400).
- ``pop_select`` with ``sorttrial='off'`` keeps the first copy of a repeated
  trial. ``trial=[5, 4, 3, 2, 1, 5]`` stays ``[5, 4, 3, 2, 1]``. EEGLAB
  ``unique_bc`` keeps the last copy, ``[4, 3, 2, 1, 5]``
  (``pop_select.m`` lines 282-286).
- ``pop_select`` names an epoched ``notime`` span that misses both epoch
  edges, and ``pop_epoch`` names an ``eventindices`` value past the last
  event. Both are the same failure EEGLAB reports for those inputs.
- A dataset saved with ``trials=0`` loads the empty epoch stack from a
  0-byte ``.fdt``. The sidecar reader used to treat that trial count as 1
  and expect ``nbchan * pnts`` samples.
- ``pop_rmbase`` ignores a NaN in the baseline and, on continuous data,
  still removes the baseline inside each boundary segment. EEGLAB uses
  ``nan_mean`` and those segments only when the first event type is text
  (``pop_rmbase.m`` lines 176-198, ``rmbase.m`` lines 108-110). A numeric
  first type, no events, or epoched data takes ``mean()`` at
  ``pop_rmbase.m`` line 202, so one baseline NaN fills the channel and
  boundaries are ignored.
- ``eeg_checkset`` turns a mix of numeric and text event types into text
  with ``num2str``. The event-consistency check inspects every event
  (``eeg_checkset.m`` line 395). The full check decides from the first
  100 (lines 1236-1242). ``65`` becomes ``'65'``, ``pi`` becomes
  ``'3.1416'``, and ``1e20`` becomes ``'1e+20'``. An all-numeric list
  stays numeric.
- ``pop_clean_rawdata`` skips ASR and warns when calibration is shorter than
  one 0.5 s RMS window, or yields fewer than two of those windows. The
  44-sample, 128 Hz crop in issue 524 stays identical, including its two
  NaNs, when the other cleaning stages are off. ``clean_asr`` still raises
  ``ASRCalibrationError``. EEGLAB prints that calibration error and returns
  before window removal; a requested window stage still runs here.
- ``pop_clean_rawdata`` still removes bursts when only two or three 0.5 s
  RMS windows are available. Eleven fit widths round to zero on the
  21-channel, 89-sample, 128 Hz crop in issue 526. EEGLAB indexes that
  width and returns the recording unchanged. The valid widths are still
  used here.
- ``pop_clean_rawdata`` with ``Distance='riemannian'`` warns and leaves the
  burst stage unchanged when Riemannian calibration is shorter than one
  0.1 s RMS window or yields fewer than two windows. ``clean_asr`` still
  raises ``ASRCalibrationError``. EEGLAB calls that path outside the
  ``try``/``catch`` in ``clean_artifacts.m`` (lines 267-268). Those checks run
  before covariance or eigendecomposition, so a constant recording raises the
  same error. Short-calibration errors name the function, the sample counts,
  and whether to record more data or set ``BurstCriterion`` off.
- ``asr_process`` and ``asr_process_r`` refresh the reconstruction on the
  last sample of a chunk when the length modulo the step is 1. A
  29-channel, 257-sample recording at 128 Hz is processed as 289 samples
  with a step of 32, and that last sample was previously left raw.
- ``asr_calibrate`` leaves non-finite samples in the caller's array.
  ``clean_asr`` reflects that recording, and ``asr_process`` replaces
  non-finite samples with 0 only after prepending the carry. A NaN in the
  last half-window was reflected as twice the final sample. On channels
  24-30 of the sample file, samples 158-413 at 128 Hz, with crop channel 1
  samples 245-246 set to NaN, that lookahead was 133.655 and the cleaned
  data differed by 11.593.

Version 0.5.0
=============

- This version, 0.5.0, is shared with ``eegprep-lean``.
- ``dir(eegprep)`` lists every public name, and ``eegprep.help()`` prints
  those names with a one-line summary taken from the docstring. Describing a
  name does not import its module. ``help`` is not in ``__all__``, so
  ``from eegprep import *`` does not replace the builtin.
- A plain ``pip install eegprep`` no longer includes mne, pybids, oct2py, and
  picard. It includes NumPy, SciPy, Matplotlib, psutil, pyedflib, and h5py, so
  loading, cleaning, plotting, and EDF, BDF, and GDF export need no extra.
  Those four libraries are the ``mne``, ``pybids``, ``eeglab``, and ``picard``
  extras. ``pip install "eegprep[full]"`` restores the previous install.
  A missing library raises ``ImportError`` naming the library, the function,
  and ``pip install "eegprep[<extra>]"``, and it mentions ``eegprep[full]``.
  When another path does not need that library, the message says what to do
  instead. The minimal preprocessing image
  installs the ``pybids`` and ``mne`` extras so it can read a BIDS dataset
  and EDF or BDF files. ``eegprep-lean`` stays a separate package.
- ``eeg_eegrej`` sets ``trials`` from the data shape, then runs the full
  event-consistency check. That keeps events when ``trials`` was 0.
  EEGLAB checks the bounds first and drops them. The full check also
  snaps ``xmax`` onto the sample grid when it no longer matches ``pnts``.
  It then drops a trailing event whose latency is more than half a sample
  past the data. Events come back as a list of dicts. A structured array is converted;
  any other event value raises. Events before half a sample are removed, events
  are sorted, and an empty duration becomes 0 once any event has one. A NaN
  duration is kept.
- ``eeg_checkset`` rounds ``srate * (xmax - xmin) + 1`` half away from
  zero before deciding whether ``xmax`` is on the sample grid. A count of
  100.5 frames snaps ``xmax``; Python's half-to-even round would leave it.
- ``clean_windows`` keeps the proportional ``xmax`` from ``eeg_eegrej`` and
  snaps it to ``xmin + (pnts - 1) / srate`` only when that value is off the
  sample grid, including ``xmax = xmin - 1/srate`` when every sample is
  removed. A previous ``clean_sample_mask`` whose count of ones differs from
  the new mask is left unchanged. The power fit raises ``ValueError`` only
  when a rounded search width is 1 or less; 11 to 22 windows still fit.
  ``clean_asr`` then calibrates on the whole recording.
- ``pop_saveset`` writes an event ``urevent`` one-based only when that
  event has the field. A later event without ``urevent`` no longer raises
  ``KeyError``, and a later ``urevent`` is still shifted when the first
  event has no such field. ``None`` and ``[]`` are written empty instead
  of raising ``TypeError``. Structured event records are shifted the same
  way, and the in-memory events stay unchanged.
- ``clean_channels`` always draws ``round(subset_size * nbchan)`` channels,
  including when ``subset_size`` is at least 1. A count larger than the
  channel total raises ``ValueError``. The noise filter uses
  time-domain filtering for a short FIR, so a few NaNs no longer blank the
  whole channel and drop it from the correlation.
- ``eeg_eegrej`` merges overlapping, reversed, and fractional removal
  intervals before shifting events, and leaves a one-sample gap as two
  intervals. Removing every sample sets ``xmax`` to ``-1/srate``.
- ``pop_eegfiltnew`` recomputes the transition width after the default filter
  order is rounded up to an even length, matching EEGLAB. A 1 Hz high-pass
  at 128 Hz uses order 424 and a transition of about 0.996 Hz.
- ``pop_loadset`` reads v7 ``.set`` files without dropping singleton
  dimensions. ``data`` stays ``nbchan`` by ``pnts`` by ``trials``, and
  ``icaweights``, ``icasphere``, ``icawinv``, and ``icaact`` keep a
  length-1 component or channel axis, including a 1-by-1 sphere.
  Multi-dimensional cells and struct arrays keep their MATLAB shape, and
  empty arrays keep the dimensions stored in the file, so ``[]`` stays
  0-by-0. Continuous ``icaact`` is ``ncomp`` by ``pnts`` and is the
  column-major product in the data array's dtype. ``eeg_runica``,
  ``eeg_picard``, and ``eeg_amica`` return that same continuous shape.
  ``pop_saveset`` writes
  ``icaact`` as ``[]`` and leaves the in-memory activations in place.
  ``pop_loadset`` recomputes them from the decomposition and the data.
  ``pop_subcomp`` projects those stored activations. Event and channel
  indices load as integers, and integral ``run`` and ``session`` labels
  stay integers. MATLAB ``load`` keeps those dimensions, and
  ``eeg_checkset`` requires ``size(EEG.data, 1) == EEG.nbchan``.
- Breaking change: ``abspeak``, ``matcorr``, ``mapcorr``, ``matperm``,
  ``hungarian``, ``getchanlist``, ``shuffle``, and ``eeg_amplitudearea`` use
  1-based indices. ``abspeak`` frames, ``hungarian`` row assignments
  (``assignment[j]`` is the row of column ``j + 1``), ``matcorr``, ``mapcorr``,
  and ``matperm`` row numbers, ``getchanlist`` channel numbers, and
  ``eeg_amplitudearea`` channel numbers start at 1. ``shuffle``'s dimension
  argument is now ``dim`` and is 1-based
  (it was ``axis``, 0-based); its forward and inverse indices also start at 1.
  Subtract 1 before using any of these values as a NumPy index. An ``abspeak``
  channel or epoch that is all NaN still returns frame ``-1``.
- ``eeg_hist``, ``is_sccn``, ``iseeglabdeployed``, ``eeg_helphelp``,
  ``helpforexe``, and ``disp`` are available from ``eegprep``. ``eeg_hist``
  appends a command on its own line and skips commands that contain
  ``pop_loadset``. History stored as a character matrix or a list of rows
  is joined into lines first. ``is_sccn`` returns 1 when the stripped Unix
  ``hostname`` output contains ``ucsd.edu``, and 0 when that command times
  out or fails. ``iseeglabdeployed``
  returns 1 when Python is running a frozen executable (``sys.frozen``),
  which is the packaged-application counterpart of MATLAB ``isdeployed``.
  ``eeg_helphelp`` prints its docstring, and ``helpforexe`` writes one
  ``disp`` script per function from that function's docstring.
  ``eegh(n)`` in ``eegprep-console`` runs a command from the session
  history and records that command once. ``gethelpvar`` now returns
  description and name rows with shape ``(1, N)`` instead of Python lists.
- ``eegh(command, EEG)`` returns that dataset and records the command with
  ``eeg_hist``, including a character-matrix or row-list history.
  ``getkeyval`` keeps the space after the comma in a parent full-mode
  fragment. Presentation logs pad short rows, epoch and event field tables
  follow the file columns, and ``eeg_from_data`` keeps an extra channel when
  ``nbchan`` does not match the row count. ``eegplot2event`` rounds half away
  from zero and returns an empty array when no marks remain. ``rejtrend``
  returns no rejections when its window is longer than the trial.
  ``celltomat`` returns a numeric array for an empty cell, and
  ``eeg_point2lat`` accepts a column time window.
- ``statcond`` ANOVA F and p values are float64. The sums of squares follow
  the double-precision accumulation in EEGLAB ``anova1_cell.m``,
  ``anova1rm_cell.m``, ``anova2_cell.m``, and ``anova2rm_cell.m`` after
  EEGLAB #977. Parametric p-values follow ``myfpval.m`` lines 11-19: the
  complement of the incomplete beta when ``F < df2/df1``, and the upper tail
  in its symmetric form otherwise (``x = df2/(df2+df1*F)``, parameters
  ``(df2/2, df1/2)``). That branch matches ``myfpval``'s choice. F resampling
  arrays are float64 when ``arraycomp`` is on, because ``statcond.m`` lines
  384 and 421 replace the single preallocation at line 261 with the double
  ANOVA output, and float32 when ``arraycomp`` is off, because lines 398-399
  and 435-436 assign into that single array. ``concatdata.m`` stores the
  draws as single and ``ttest_cell`` keeps that class, so t-test resampling
  arrays and their confidence intervals stay float32 for both ``arraycomp``
  modes. A confidence interval follows the surrogate class. Supplied stats
  and resampling arrays keep the class they were given when ``naccu`` matches
  the supplied length. A supplied statistic is accepted when its shape matches
  the resampling array without the last axis after trailing length-1 dimensions
  are removed. A transpose or a flattened column is rejected. p-values stay float64.
- ``statcond`` accepts EEGLAB name/value pairs (``mode``, ``verbose``,
  ``returnresamplingarray``, ``structoutput``, ``cluster``, and the other
  documented options) as well as keywords. A single MATLAB output is the
  statistic array, the resampling cell array, or the ``structoutput`` struct.
  Python callers still receive ``StatcondResult`` or ``SurrogateDistribution``.
  Unpaired two-way MATLAB cells stay in column, row, interaction order.
  ``verbose`` still defaults to off. Unpaired two-condition tests now default
  to Welch's inhomogenous variance, matching ``statcond`` ``finputcheck``, so
  calls that omit ``variance`` change. ``ttest2_cell`` still defaults to equal
  variance. Cluster correction uses the test degrees of freedom. EEGLAB forms
  that threshold with ``tcdf`` at ``statcond.m`` lines 470 and 490, using the
  feature count as the degrees of freedom.
  Resampling cells follow MATLAB ``rng('default')``; pass ``rng`` to control
  the Python surrogate stream.
- ``MemmapData.matlab_assign`` grows when an index extends past the end of an
  axis and fills the new samples with zeros. An empty value deletes those
  entries, folding trailing dimensions when the key is shorter than the rank.
  Boolean masks use ``find``: only ``True`` positions are removed, and an
  all-false mask leaves the data unchanged. Ordinary indexing stays NumPy's.
  Shared copies stay unchanged until they are written, and ``debug=True``
  prints whether a ``matlab_assign`` reused the file. ``pop_firws`` keeps
  single-precision EEG in float32: the filter runs in float64 and the result
  is cast back, so a memory-mapped dataset and the same dataset in memory
  match. Legacy ``pop_eegfilt`` returns float64, except continuous data with
  a boundary event keeps the input dtype for both in-memory and memory-mapped
  data. The filter runs in float64. EEGLAB eegfilt.m:209-210 runs filter/filtfilt
  on single-precision input in single precision (falling back to double only on
  error, :213-215), so its result differs from this one by single-precision
  rounding.
- ``runica``, ``runicalowmem``, ``dftfilt3``, ``make_timewarp``,
  ``newtimef``, ``pop_biosig``, ``pop_fileio``, and ``pop_editoptions`` accept
  EEGLAB positional name/value pairs as well as keywords. ``make_timewarp`` also
  accepts ``baselineLatency``, ``eventConditions``, ``maxSTDForAbsolute``,
  and ``maxSTDForRelative``. ``pop_editoptions("option_storedisk", 1)``
  updates that option. ``dftfilt3`` still rejects ``type``; EEGLAB's error
  text lists it, but ``dftfilt3.m`` does not accept it. An omitted ``runica``
  ``rndreset`` stays off (``RandomState(5489)``). ``runica.m`` line 205 still
  sets ``DEFAULT_RESETRANDOMSEED = true``, but the help at lines 48-50 says
  the default has been ``'off'`` since 2015. ``newtimef`` accepts every
  name in the ``newtimef.m`` ``finputcheck`` list (lines 513-587). Mode
  ``ignore`` (line 587) forwards ``ffttaper``, ``wavelet``, and
  ``timestretch`` to ``timefreq`` (line 1188). A forwarded ``wavelet``
  replaces ``cycles`` inside ``timefreq`` because lines 1186-1188 pass
  ``g.cycles`` first and the last value wins. EEGLAB does not update
  ``newtimef``'s own ``g.cycles``, so the FFT scale at lines 1207-1209
  (``2/0.375/winsize`` when ``g.cycles(1)==0``, squared for power; the
  default ``winsize`` is line 453) follows the original ``cycles``. A
  ``wavelet`` of 0 therefore runs an unscaled FFT, and ``cycles`` 0 with a
  wavelet applies that FFT scale to the wavelet. EEGPrep scales the
  decomposition that ran. Any other name, including ``overlap``, is an
  undefined ``timefreq`` argument, reported with the caller's spelling.
  ``freqrange``, ``erspboot``, and
  ``itcboot`` are undefined arguments. ``rng`` is an EEGPrep-only name
  that seeds the bootstrap. A scalar ``freqs`` keeps its first value
  when ``maxfreq`` replaces ``freqs(2)``. ``ntimesout`` sets the time
  count when ``timesout`` is not a vector (lines 1176-1182). ``itctype``
  replaces ``type`` unless it is ``phasecoher`` (line 591). The default
  frequency range is ``[0, 50]``; ``maxfreq`` above Nyquist is capped and
  written into ``freqs`` (lines 704-709). Integer-valued MATLAB doubles such
  as ``runica(..., 'pca', 2)`` are left for the shared boundary converter.
- ``erpimage`` is now a faithful port of EEGLAB's ``erpimage``: it takes
  EEGLAB's arguments and options (as tokens or keywords) and returns its fifteen
  outputs plus the figure. Sorting, smoothing and decimation, phase and
  amplitude sorting, coherence with bootstrap significance, amplitude images,
  time warping and axis limits match MATLAB R2025b, computed by a NumPy-only
  engine. ``erpimage(data, times=..., sort_values=..., smooth=...)`` calls
  become ``erpimage(data, sortvar, times, title, avewidth, decimate, ...)``,
  and ``plot_erp``, ``chan_locs`` and ``channel_index`` become ``erp`` and
  ``topo``. Defaults now follow EEGLAB (no ERP trace, no colorbar). The
  ``erpalpha`` permutation test uses unbiased random signs, so its thresholds
  differ slightly from EEGLAB's
  (`sccn/eeglab#976 <https://github.com/sccn/eeglab/issues/976>`_).
  Invalid inputs raise ``ValueError`` instead of producing a wrong image,
  ``'allcohers'`` raises, ``NoShow`` cannot be combined with ``target``, and
  ``rng`` also accepts an integer seed. The notes EEGLAB prints and continues
  past (clamped widths, removed NaN trials, an ``'erp'`` above 1 reduced to one
  ERP by ``'erpalpha'``, ignored options) are logged; see :ref:`erpimage_api`
  for every difference.
- ``pop_erpimage`` follows EEGLAB's ``pop_erpimage``:
  it takes ``(EEG, typeplot, channel, projchan, titleplot, smooth, decimate,
  sortingtype, sortingwin, sortingeventfield, ...)`` followed by any ``erpimage`` option,
  and returns the ``erpimage`` result instead of a ``{"figure", "image"}`` dictionary
  (``result.outdata`` is ``(frames, trials)``, the transpose of the old ``"image"``).
  ``index=`` becomes ``channel`` (numbers, ranges or labels; several channels are averaged),
  ``sort_values`` and the ``field``, ``type`` and ``eventrange`` aliases are gone,
  and ``limits`` sets the axes instead of cropping the data.
  The defaults are EEGLAB's (``smooth=5``, ``decimate=0``),
  and the ERP trace, colorbar and scalp map are drawn by default,
  where EEGLAB's command line leaves them off.
  The scalp map is left out, with a warning, when several channels are averaged.
  Trials are sorted with ``eeg_getepochevent``
  (first latency, last value of other fields, text sorted alphabetically, stable order);
  events without the field, or no epoch with a match, raise clear errors,
  and epochs left out are listed in a warning.
  A string ``sortingtype`` is one event type, even with spaces,
  and numeric event types match by value.
  ``nosort`` and ``noplot`` are passed to ``erpimage``,
  and phase sorting, coherence, alignment and renormalization formulas are available
  from both the command line and the dialog.
  An option name given as ``projchan`` or ``titleplot`` now raises instead of being misread.
  Smoothing and decimation follow EEGLAB's moving window, so images change shape:
  on ``sample_data/eeglab_data_epochs_ica.set`` channel 14 (80 epochs),
  ``smooth=10, decimate=2`` gives 36 rows (previously 40),
  ``smooth=10, decimate=20`` gives 18 (previously 4)
  and ``smooth=3, decimate=1`` gives 78 (previously 80).
  Smoothing fewer than 4 epochs raises ``ValueError``,
  and component images leave the ERP axis label empty, as EEGLAB does (previously "uV").
  Default titles are built as in EEGLAB:
  joined channel labels, ``Comp. N`` or ``Comp. N -> Chan. X``.
- The ``pop_erpimage`` dialog now follows EEGLAB's layout and behavior:
  the component variant has the ``Plot scalp map`` checkbox and draws the component map,
  the event-field and event-type buttons open list dialogs,
  the phase and coherence frequencies mirror each other,
  and every field (limits, phase sorting, coherence, spectrum, marks, More options) reaches ``erpimage``.
  As in EEGLAB, the fields you fill replace the same options in More options.
  The menu reopens the dialog with the last matching command, as EEGLAB's menu does,
  and ``lastcom=``, or ``gui=True`` with arguments, fills it from the console.
  The event-type list is sorted like EEGLAB's ``unique()``.
  Its history command replays in ``eegprep-console``.
- ``a:b`` ranges in EEGLAB-style number fields count up only, as in MATLAB, so ``5:3`` is empty.
- ``pop_prop`` draws its ERP image with EEGLAB's ``pop_prop`` arguments,
  including the sortvar trace at the right edge and rounded ERP axis ticks,
  and raises ``ValueError`` when the activity is all NaN.
- BIDS EDF and BDF files are imported with ``pop_biosig``. The previous
  neo/pyEDFlib reader rejected the OpenNeuro recordings ds003194, ds003195,
  and ds004279.
- BIDS TSV and JSON sidecars are decoded as UTF-8, and a leading UTF-8 BOM
  is removed. A TSV that is not valid UTF-8 is decoded as Latin-1, so the
  ``0xB5`` unit in ds003620 ``channels.tsv`` stays µ. JSON that is not UTF-8
  is rejected.
- Importing a recording or time window with fewer samples than channels no
  longer raises an orientation error. ``pop_biosig``, ``pop_fileio``,
  ``pop_read_erpss``, and ``pop_snapread`` pass the channel count they already
  know into the dataset builder. A one-second BioSemi window stays
  channel-major. EEGLAB leaves that square matrix sample-major.
- ``clean_windows``, ``asr_calibrate``, and ``asr_calibrate_r`` place RMS
  windows with MATLAB's colon operator. A fractional overlap such as 0.66 no
  longer adds one extra window at the end of some recordings.
  ``clean_windows`` keeps ``window_len * srate`` unrounded, as
  ``clean_windows.m`` does: ``0:N-1`` indexes ``floor(N)`` samples and the
  RMS divisor is that unrounded product. ``asr_calibrate`` still rounds the
  window length, as ``asr_calibrate.m`` does.
- ``pop_clust``, ``kmeans_st``, and ``kmeanscluster`` no longer sort clusters
  by coordinates, and ``kmeans_st`` now follows EEGLAB's UPGMA Hartigan-Wong
  algorithm. ``Cls`` numbers and memberships can change on existing studies
  for the same ``random_state``. On the sample epochs STUDY, the ``kmeans``
  path swaps ``Cls 2`` and ``Cls 3`` relative to develop.
- ``pop_clust(algorithm="kmeanscluster")`` now calls ``kmeanscluster()``.
  It previously used the same Lloyd starts as ``kmeans``, so those
  memberships change too.
- ``pop_select`` finishes by checking event consistency. A leading boundary
  shorter than one sample is removed, events with an out-of-range epoch
  number are removed, and the remaining events are sorted by epoch, then
  latency. Consecutive entries of the boundary list that share a latency
  (event order, before that sort) chain their durations into the last entry
  of the run. A later boundary at the same latency stays separate when a
  different latency stands between the two entries.
- The top-level ``eegprep`` package exports the public statistics helpers
  (``statcond``, ``fdr``, ``statcondfieldtrip``, and the condition-test,
  surrogate, and concatenation helpers) and the public signal helpers
  ``numdim``, ``eeg_ms2f``, ``spher``, ``eegplot2event``,
  ``eegplot2trial``, ``envtopo``, ``erpimage``, ``timtopo``, ``plottopo``,
  ``spectopo``, ``axcopy``, and ``runamica``.
- ASR, Riemannian ASR, and spherical-spline interpolation now use MATLAB's
  pseudoinverse cutoff ``max(size)*eps(norm)``. NumPy's default cutoff could
  invert a numerical null direction and amplify the signal by about 1e13.

Version 0.4.0
=============

*Released 2026-09-23*

- Added a source-driven developer audit for the current EEGLAB test-port
  project. It discovers all MATLAB wrapper and regression methods from the
  pinned suite, collects pytest provenance, resolves same-directory scenario
  scripts to their wrapper methods, and reports exact missing or stale ports.
- Ported the current EEGLAB tutorial-wrapper workflows using
  deterministic generated EEG and BIDS fixtures. Coverage now follows scalp
  movies, grouped ERP and N400-style STUDY analyses, spherical source fitting,
  all-channel time-frequency analysis, and full face-recognition and P300 BIDS
  preprocessing paths.
  Picard now accepts EEGLAB-style positive and negative PCA dimensions, and
  multi-dataset ICA grouping handles empty NumPy-backed BIDS session metadata.
- STUDY measure designs can now use categorical factors stored per trial. With
  ``savetrials="on"``, ERP, spectrum, ERSP, and ITC plots select the matching
  trials within each dataset and then aggregate one case per subject or
  component. Spectrum and ERSP trials are averaged in linear power before dB
  conversion, and ITC phases are averaged circularly.
- ``std_dipplot`` now selects existing DIPFIT models through one-based STUDY
  cluster membership, returns their coordinates, moments, residual variances,
  and centroids, and renders joined, centroid, member, and separated views.
- STUDY ERP, spectrum, ERSP, ITC, and scalp-map functions now arrange cached
  measures by condition and group, retain subject or component cases, return
  parametric or resampled statistics and FDR masks, reconstruct saved
  time-frequency trials, and plot grouped traces, images, and topographies.
- Added standalone miscellaneous visualization utilities for spatial scalp-map
  gradients, logarithmic-axis matrix images, epoched event rasters, recursive
  Matplotlib font styling, and replayable 2-D/3-D scalp movies. Movie generation
  returns direct RGB frames for headless notebooks and tests while
  preserving EEGLAB's 1-based ``movieframes`` boundary and legacy camera paths.
  Current tests for obsolete ``eegplotgold``/``eegplotsold`` and MATLAB menu
  handle introspection instead exercise EEGPrep's maintained browser and
  declarative menu model; MATLAB help-site builders and callback-string
  ``textgui`` remain explicit exclusions.
- Added a standalone ``statcondfieldtrip`` backend for paired and unpaired
  t-tests and unpaired one-way ANOVA, with analytic or seeded permutation
  inference and Bonferroni, Holm, FDR, max-statistic, and max-cluster-mass
  correction. Cluster inference uses explicit dense or sparse adjacency,
  correct paired/unpaired label exchangeability, a direct two-sided null, and
  either seeded Monte Carlo sampling or bounded exact enumeration.
- Added standalone ``corrmap`` and ``pop_corrmap`` component-template
  matching for STUDY workflows. Two-pass correlation handles ICA polarity,
  searches deterministic automatic thresholds, can store matched bad
  components and child clusters, and RMS-normalizes average maps so arbitrary
  ICA scaling cannot change the second-pass template.
- Added a standalone first- and second-level LIMO-compatible workflow.
  ``pop_limo`` now fits OLS, robust WLS, and Tukey-bisquare IRLS models from
  active STUDY designs, persists safe versioned results, and exposes model
  diagnostics. Contrasts, core group tests, regression, ANOVA/ANCOVA,
  repeated-measures ANOVA, and weighted summaries are available through
  ``std_limoresults`` and ``pop_limoresults``. MATLAB ``.mat`` interchange,
  bootstrap, TFCE, and LIMO plotting remain explicit boundaries.
- ``statcond`` now accepts EEGLAB's ``arraycomp`` switch. Batched mode returns
  all requested resampling grids, while off mode exposes one compatibility
  grid or computes inference iteratively to bound peak memory without changing
  seeded statistics.
- Added standalone ``pop_importegimat`` support for continuous and segmented
  EGI Net Station MATLAB exports, including embedded sampling rates, trial
  events and timing, empty-reference removal, packaged EGI montages, and
  replayable command history. Unlike EEGLAB, segment numbering may contain
  gaps or exceed the number of file variables, and a 1 ms pre-stimulus offset
  is preserved correctly. A reference channel is removed only when all of its
  trials and samples are empty.
- EGI Simple Binary RAW versions 2 through 7 can now be read directly through
  ``readegihdr``, ``readegi``, ``pop_readegi``, and ``pop_readsegegi``. The
  readers support 1-based frame or segment selection, A/D scaling, event
  channels, segment categories, equal-length epoched datasets, and validated
  numbered continuous-file series without requiring EEGLAB or large test
  fixtures. Multi-file imports now report a correct continuous point count
  instead of copying the zero-valued segmented header fields. Leading-edge
  events are placed on the first nonzero sample, correcting EEGLAB's one-sample
  early event-channel conversion, and a trailing channel is removed as a
  reference only when the whole channel is empty rather than just ten samples.
  Numbered imports reject gaps before later files instead of silently dropping
  the remainder of the recording.
- ERPSS ``.RAW`` and ``.RDF`` import now works without the legacy compiled
  MEX decompressor. ``read_erpss`` and ``pop_read_erpss`` support compressed
  and uncompressed little- and big-endian recordings, preserve channel labels
  and events, apply valid microvolt calibration, and fail clearly on truncated
  blocks.
- ``pop_loadbv`` now provides a standalone BrainVision reader for binary and
  ASCII recordings in multiplexed or vectorized orientation. It applies
  per-channel resolutions, normalizes voltage channels to microvolts, retains
  channel coordinates and marker metadata, supports 1-based sample/channel
  selection and metadata-only reads, and rejects truncated or contradictory
  files instead of returning an inconsistent EEG dataset.
- ``pop_writeeeg`` now writes standards-compatible GDF 1.25 files with
  float64 signal samples, channel labels, rational sampling rates, and GDF
  event tables. Numeric event types round-trip through independent readers;
  free-text event labels receive explicit file-local uint16 codes.
- Added the low-level EEGLAB plotting helpers ``cbar``, ``copyaxis``,
  ``forcelocs``, ``plotcurve``, ``sbplot``, and ``slider`` as standalone
  Matplotlib APIs. They support partial color scales, copied scientific axes,
  exact montage rotations, confidence-region highlighting, spanning subplot
  layouts, and pannable magnified figures. ``headplot`` also supports its
  ``example`` and ``cartesian`` command modes, and lighting-off plots now have
  explicit wireframe coverage.
- Neuroscan ``loadcnt`` and ``pop_loadcnt`` now provide standalone 16/32-bit
  CNT import with per-channel microvolt calibration, channel-blocked reads,
  partial sample ranges, response and boundary events, and optional ``.fdt``
  memory mapping. The File-IO CNT action uses this reader instead of MNE's
  ambiguous auto-detection path.
- Current EEGLAB legacy ICA/decomposition tests now have substantive Python
  ports for PCA and whitening, Varimax/Promax rotation, component orientation,
  variance and z-score ordering, deterministic k-means, spatial channel subsets,
  event-sequence time-warp selection, and historical ``runica`` entry points.
  The single maintained infomax engine backs all variants. EEGPrep corrects
  EEGLAB's all-negative ``posact`` orientation, dimension-reduced ``varsort``
  inverse, and multi-epoch ``zica`` peak-selection defects; interactive demo-only
  wrappers are covered by numerical source-recovery checks without becoming
  public APIs.
- Added standalone ``openbdf`` and ``readbdf`` record-level BDF access. The
  reader decodes signed 24-bit samples, supports physical calibration and
  variable per-channel sample counts, and correctly infers unknown record
  counts from three-byte BDF samples.
- ``MemmapData`` now covers current EEGLAB ``mmo`` construction, logical
  indexing over normal and transposed files, copy-on-write mutation, resizing,
  and deletion. Disk-backed EEG data remains disk-backed through rejection,
  epoching, baseline removal, FIR filtering, rereferencing, selection, and
  resampling without modifying the source mapping.
- Added standalone low-level signal and text helpers ``blockave``, ``eegfilt``,
  ``env``, ``movav``, ``loadeeg``, ``loadtxt``, ``parsetxt``,
  ``readneurodat``, and ``readtxtfile``. Legacy ``eegfilt`` now supports the
  even-tap least-squares filters and shortest valid epochs accepted by EEGLAB.
  Zero-phase filtering pads each segment with three times the filter order,
  matching MATLAB ``filtfilt``. Segments long enough for SciPy's previous
  default pad, including the continuous EEGLAB sample recording, keep the
  same samples; the shorter pad is what admits those short epochs.
  Truncated Neuroscan files retain complete sweeps without returning an
  incomplete zero-filled tail.
- Regular epoch generation, preceding-event timing, event alignment, BioSig
  event conversion, sphering, RMS summaries, int16 matrix reads, legacy
  lagged-regression artifact removal, ordered string selection, and
  superimposed histograms are now public standalone utilities. Their current
  EEGLAB tests now have deterministic ports, including substantive assertions
  where the MATLAB tests are commented out or ignore their own result.
- Added standalone numerical utilities for peak extraction, average reference,
  Gaussian/Gabor/Laplacian kernels, distance and assignment problems,
  correlation-based map matching, grouped summaries, PCA compression and
  reconstruction, interpolation, quantiles, matrix selection, and permutation
  handling. Python-facing indices are zero-based, and each function is covered
  by ports of the corresponding current EEGLAB test wrapper. Numerical edge
  contracts reject fractional indices and lossy complex casts, support MATLAB
  cell arrays loaded through SciPy, preserve complex PCA and interpolation, and
  avoid catastrophic cancellation in NaN-aware standard deviations. Grouped
  standard errors also use the finite sample count, correcting an EEGLAB helper
  defect when groups contain missing observations.
- Current EEGLAB visual-wrapper test ports now exercise plots through
  deterministic headless numerical and figure assertions. ``pop_plotdata``
  supports channel/component mode, 1-based trial selection, trial averaging,
  and single-trial overlays; ``pop_plottopo`` honors its positional title and
  single-trial arguments. ``pop_spectopo`` supports Blackman-Harris windows and
  ``blckhn``, and ``pop_envtopo`` accepts the legacy ``compnums=-N`` top-N
  shorthand. ``pop_topoplot`` renders signed ``EEG.chanmatrix`` grids even when
  channel locations are unavailable.
- The current EEGLAB GUI-helper tests now have deterministic Python ports.
  ``supergui`` builds declarative dialogs without entering a modal loop,
  ``inputgui`` supports a non-blocking ``mode="plot"`` workflow and renders
  radio buttons, and ``listdlg2`` accepts multi-line prompts and custom OK and
  Cancel labels.
- Core event and channel helpers now cover EEGLAB-compatible event insertion,
  event histograms and type counts, per-epoch field extraction, boundary-aware
  original latencies and context queries, channel-type lookup and montage
  matching/merging, ERP-window amplitude, and bad-time interpolation. These
  helpers are available directly from ``eegprep`` and run without an EEGLAB
  checkout.
- ``pop_loadset`` now supports EEGLAB's metadata-only and 1-based channel
  loading modes, while ``pop_fileio`` applies 1-based channel and inclusive
  sample/trial selections with consistent dataset bookkeeping. ``pop_writeeeg``
  now writes real EDF and BDF files through the installed writer instead of
  routing unsupported BDF format names into MNE's EDF-only exporter.
- Added ``pop_dipparams``, ``pop_erpimparams``, ``pop_erpparams``,
  ``pop_erspparams``, ``pop_specparams``, and ``pop_statparams`` for storing
  EEGLAB-compatible STUDY plotting and statistics settings. Analysis-defining
  range changes now invalidate stale measure caches. ``std_maketrialinfo`` now
  derives custom fields such as reaction time from each epoch's time-locking
  event and preserves those rows across later STUDY operations. Saving ``.set``
  files now supports event dictionaries with heterogeneous custom fields by
  encoding absent struct values as MATLAB empty arrays.
- ``pop_clean_rawdata`` now routes channel cleaning to the location-free
  algorithm when ``EEG["chanlocs"]`` is empty. It previously failed with an
  indexing error before the documented fallback could run.
- Current EEGLAB rejection-workflow test ports now cover threshold, statistical,
  spectral, trend, channel, epoch, and automatic rejection. Scripted
  ``pop_rejchan`` calls use EEGLAB's default threshold of 400; the interactive
  dialog continues to default to a normalized threshold of 5.
- Topographic interpolation no longer leaks NumPy 2 floating-point warnings for
  finite biharmonic matrix products.
- ``eeg_interp`` now accepts MATLAB-loaded object arrays of channel locations when
  restoring a full montage. ``pop_editeventfield`` now reads values from delimited
  text files, accepts MATLAB colon expressions for event indices, rebuilds ``urevent``
  after ``delold='yes'``, and ignores invalid rename/description requests like EEGLAB.
- ``pop_reref`` now accepts EEGLAB's ``method='standard'`` option explicitly. Other
  rereferencing methods fail clearly instead of being silently treated as standard,
  and NumPy 2's spurious finite-matrix warnings no longer leak from average reference.
- ``pop_selectevent`` now supports ``erroronempty='off'`` when a selection removes every
  epoch, returning an empty EEG instead of raising. Component ``pop_topoplot`` colorbars
  now use polarity labels only for scales that span zero; positive-only and negative-only
  scales show their exact numeric ``maplimits`` endpoints. ``eeg_decodechan`` now accepts
  EEGLAB's whitespace-separated channel-name form as well as Python sequences. ICA rejection
  marks can also derive their row count from ``icachansind`` when stored ICA matrices are absent.
- Current EEGLAB admin/GUI test ports exposed and fixed three parity defects:
  ``eeg_retrieve(ALLEEG, 0)`` now returns the empty no-current dataset,
  multi-dataset commands receive EEGLAB's marker in each dataset history, and
  ``listdlg2`` treats a scalar string as one selectable item while preserving
  its 1-based initial selection.
- Compatibility helpers now cover EEGLAB key/value validation, option-file and
  help-header parsing, history-value extraction and formatting, and the generic
  ``inputdlg2`` and ``errordlg2`` dialogs without runtime access to EEGLAB.
- ``pop_autorej`` (Tools > Automatic epoch rejection) now runs EEGLAB's probability loop
  exactly: a pass rejects its flagged epochs only when they are fewer than ``maxrej``
  percent of the remaining epochs (5% of 80 epochs is not fewer, so the threshold is
  raised instead), and once a pass flags nothing the threshold walks back down in
  0.5 s.d. steps toward 5 s.d. for up to eight pruning rounds instead of stopping at the
  first clean pass. The final kurtosis pass is applied in channel mode as well; EEGLAB
  currently skips it there because it reads the component rejection field. Rejected
  epochs on the epoched sample dataset now match ``tests/matlab/pop_autorej_reference.m``.
- Deleting a dataset that belongs to a STUDY no longer shifts its STUDY metadata
  (subject, condition, group, session, run, and components) onto the following
  datasets. The deleted dataset's ``datasetinfo`` row is dropped together with its
  ``ALLEEG`` slot, as EEGLAB's ``std_editset`` does, so ``std_checkset`` and the STUDY
  editor keep each dataset's metadata with that dataset.
- ``newtimef`` / ``pop_newtimef`` now return the baseline power spectrum (``powbase``) in dB for the
  default log power scale with a baseline, matching EEGLAB's ``mbase``; it was previously returned in
  absolute power. It stays in absolute power for absolute-scale, ``basenorm``, and ``trialbase`` runs
  and when no baseline is used (as in EEGLAB), and the plotted figure is unchanged. ``std_precomp``
  correspondingly caches the STUDY ``erspbase`` field in dB for its default log/baseline settings;
  rerun precomputation with ``recompute='on'`` to refresh values cached by an earlier version.
- ``pop_newtimef`` / ``newtimef`` now render EEGLAB's single-condition ERSP/ITC time-frequency
  figure. The ERSP and ITC images use a symmetric color axis, a stimulus-onset (time 0) marker,
  right-hand colorbars titled with the power unit, and the ``turbo`` colormap (EEGPrep's house
  colormap, consistent with ``topoplot`` and ``erpimage``); ITC is colored by its phase sign by
  default (``plotphasesign``), with ``plotphaseonly`` showing the phase angle in degrees. The
  figure adds EEGLAB's marginal panels -- the ERSP min/max envelope and ERP trace below the
  images, and the rotated baseline power spectrum and mean ITC to their left -- using EEGLAB's
  value-axis limits and two ticks per panel. When channel locations are available it also draws
  the channel or component scalp-map inset and caption (the channel label or ``IC n``), marking
  the selected electrode for channels. The ``erspmax`` / ``itcmax`` dialog fields set the ERSP
  and ITC color limits, and the default frequency range stops at 50 Hz (EEGLAB's ``maxfreq``,
  capped at Nyquist).
- ``pop_newtimef`` / ``newtimef`` bootstrap significance now matches EEGLAB. With a significance
  level (``alpha``), each time-frequency point is ranked against a per-frequency baseline null
  built by permuting the baseline time course (EEGLAB's ``shuffle`` permutation, averaged over
  trials), and the p-value folds to a two-sided tail (EEGLAB's ``compute_pvals``) for both ERSP
  and ITC -- so the scattered baseline false positives EEGLAB shows are reproduced and genuine
  event-related effects survive masking. Non-significant regions are shown as the colormap
  midpoint, or outlined with contours instead when ``pcontour`` is set; the FDR (``mcorrect``)
  path is supported. A non-default ``boottype`` (``'rand'`` / ``'randall'``) is now rejected with
  a clear error rather than silently treated as ``'shuffle'``.
- ``timefreq`` -- and the ``newtimef`` / ``pop_newtimef`` plots built on it -- now match EEGLAB's
  decomposition numerics. Requested output frequencies are no longer de-duplicated, so
  ``freqs``/``nfreqs`` requests that snap several values onto the same FFT bin return one output
  frequency per request (as in EEGLAB) -- this changes the ``pac`` output shape (for example
  ``(5, 3, 8)`` becomes ``(5, 5, 8)``); ``detrend`` is now a no-op on the FFT (``cycles=0``)
  path; output time windows are centered with EEGLAB's
  ``eeg_lat2point`` rounding and the negative-``ntimesout`` subsample grid no longer includes a
  spurious trailing time point; ``subitc`` returns the pre-subtraction inter-trial coherence; and
  exact-zero spectral bins are guarded as in EEGLAB. Some outputs change shape or value versus
  earlier EEGPrep releases.
- Deleting datasets (``pop_delset``, Edit > Delete dataset(s) from memory) now empties
  the slot in place like EEGLAB instead of shifting later datasets down, so dataset
  numbers in the Datasets menu, ``CURRENTSET``, and the history stay valid. ``eeg_store``
  stores new datasets in the lowest empty slot, trailing empty slots are dropped, and
  ``pop_delset`` raises for a dataset number that does not exist. A dataset selection can
  no longer land on an emptied slot; it falls back to a remaining dataset the way EEGLAB's
  redraw does. Creating or editing a STUDY still compacts the empty slots away, because a
  STUDY needs contiguous dataset numbers, but the selection now follows the dataset it was
  on instead of its old number. Editing a STUDY design, precomputing measures, and
  preclustering no longer modify ``ALLEEG``, matching EEGLAB's ``e_plot_study``.
- ``pop_prop`` (Plot > Channel/Component properties) now matches EEGLAB's three-panel
  layout: a scalp map, an ERP image, and the activity power spectrum. The ERP panel is a
  full ERP image (reusing ``erpimage``) instead of a single averaged trace, the spectrum is
  computed from the raw per-epoch data, and component spectra are scaled by the component
  map power (``mapnorm``) so their levels match EEGLAB. Channel maps mark the selected
  channel's location, and the spectrum y-axis stays tight to the plotted frequency band
  instead of stretching to out-of-view frequencies. The ERP average panel is labeled "ERP"
  for channels and left blank for components, since ICA component activations are unitless,
  matching EEGLAB. The ERP trace now sits flush beneath the ERP image (only the trace carries
  the time axis), and the "pop_prop() - <name> properties" label is shown in the window title
  bar rather than on the canvas, as EEGLAB does.
- Scalp maps now render with EEGLAB's left-right orientation. ``topoplot``, ``plottopo``,
  and ``erpimage`` previously mirrored electrode markers, labels, and interpolated data
  along the left-right axis; channel positions now match EEGLAB (F4 on the right, F3 on the
  left). Dataset contents and history are unaffected.

Version 0.3.0
=============

*Released 2026-08-11*

- ``clean_rawdata`` now processes data at any sampling rate. ASR calibration previously
  relied on a table of pre-computed spectral-shaping filter coefficients covering only
  100, 128, 200, 250, 256, 300, 500 and 512 Hz, and raised an error otherwise, so common
  clinical rates such as 258 Hz could not be cleaned without resampling first. The filter
  is now designed for the recording's own rate with a ``yulewalk`` port, matching what
  EEGLAB's ``asr_calibrate.m`` does. See :ref:`preprocessing_pipeline`.
- ``eegprep.rmbase`` now exposes the low-level EEGLAB-style numeric baseline helper; use
  ``pop_rmbase`` for EEG dataset dictionaries.
