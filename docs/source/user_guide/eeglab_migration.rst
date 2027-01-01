.. _eeglab_migration:

========================
EEGLAB Migration Notes
========================

EEGPrep is a Python port, not a MATLAB compatibility layer. Use these notes
when translating EEGLAB habits into EEGPrep scripts and GUI workflows.

What Carries Over
=================

.. list-table::
   :header-rows: 1

   * - EEGLAB habit
     - EEGPrep equivalent
   * - ``pop_loadset``, ``pop_saveset``, ``pop_resample``, ``pop_epoch``
     - Same public names, Python arguments, and replayable command strings.
   * - ``EEG``, ``ALLEEG``, ``CURRENTSET``, ``LASTCOM``, ``ALLCOM``
     - Same workspace names inside ``eegprep-console``.
   * - GUI menu action then command history
     - GUI actions update ``LASTCOM`` and ``ALLCOM`` in the shared session.
   * - ``chanlocs``, ``event``, ``urevent``, ``epoch``, ICA fields
     - Same dictionary field names.
   * - Bundled plugins
     - clean_rawdata, FIRFilt, ICLabel, DIPFIT, and EEG-BIDS are in-package
       Python ports or explicit standalone boundaries.
   * - STUDY
     - Implemented as EEGPrep-owned dictionaries and JSON-safe measure caches.

What Changes
============

``pop_select`` and ``pop_selectevent`` do not change the data precision
themselves. With ``option_single`` set (the default), ``eeg_checkset`` rounds
double precision data to single precision at the end of each function, as in
EEGLAB. With ``pop_editoptions(option_single=0)``, selecting imported BDF data
in float64 does not round it to float32. See :ref:`data_precision`. Embedded
``.set`` save precision is a separate serialization policy; two-file ``.fdt``
storage uses float32. Release-readiness F50's embedded-save policy is assigned
to stream S1, outside the selection fixes.

Event selection accepts numeric codes and their textual spelling, such as
``255`` and ``'255'``. For a dataset with numeric event types, its history
records numeric criteria, avoiding EEGLAB's silent mismatch with a string cell
selector. Numeric-looking string event types remain strings. When cropping
introduces a text ``boundary`` event, event consistency can convert all types
to strings, as in EEGLAB.

Epoch cropping with ``pop_select`` follows ``epoch.m``: the last sample is
``round(tmax*srate - 1)`` with MATLAB half-away-from-zero rounding, and an
event is kept when its latency is inside that half-open window. For the
tutorial ``eeglab_data_epochs_ica.set``, epochs ``[1, 3, 5, 7, 9]`` and time
``[-0.5, 0.5]`` keep 128 points, 8 events, ``xmin=-0.5``, and
``xmax=0.4921875``. A time range that does not overlap the data raises
``ValueError`` from ``pop_select`` and leaves the caller's dataset unchanged.
EEGLAB clips that range and continues. A range that only partly overlaps is
still clipped to the data. On continuous data, a removal range (``nopoint``,
``rmpoint``, ``notime`` or ``rmtime``) that starts after the last sample leaves
the dataset unchanged and logs a warning. This matches EEGLAB after sccn/eeglab issue 1012,
which removed the whole-second check that raised ``Time/point range exceed upper
data limits`` only when the range started in a later whole second than
``xmax``.

On epoched data, ``pop_select`` excludes the last sample of a ``point`` range,
as in EEGLAB. For example, ``point=[2, 9]`` keeps samples 2 through 8, and
``point=[1, 384]`` keeps 383 samples on the tutorial epochs. On continuous
data, ``pop_select`` keeps both endpoints.

``pop_runica`` lists Extended Infomax, Robust Extended Infomax, AMICA, Infomax
picard, FastICA picard, SOBI, and Jade. binica is not in that list. The SOBI
and Jade options boxes start empty. An empty SOBI run records
``EEG = pop_runica(EEG, 'icatype', 'sobi');``, which EEGLAB can replay.
Typed counts are stored as ``'options', {n p}``. Named SOBI text such as
``'p', 100`` and the list ``['p', 100]`` are rejected. Pass ``{32 100}`` or
``p=100``. EEGLAB runs ``{'p', 100}`` because ``sobi.m`` never reads ``n``,
so the string is ignored and ``100`` is the lag count. EEGPrep does not copy
that quirk.

``pop_mergeset`` prefills the first two loaded dataset indices. EEGLAB
prefills ``1``. The merged data, ICA, and history are unchanged.

``pop_editeventvals`` shows numbers with five significant digits and jumps to
the last event when the typed event number, including 999, is past the end.
Field buttons show the field name; clicking one shows the description. Delete,
insert, and append edit the event list. Sort stays a command-line action and
keeps the other edits. EEGLAB's sort-from-the-GUI path discards the edits.

For ``pop_editeventvals`` actions ``append``, ``insert`` and ``add``, pass the
event number followed by values in the original event field order. Count the
``urevent`` field if present. EEGPrep assigns its link automatically. Supply
latency and duration in seconds, or milliseconds when events have an
``epoch`` field, even for one trial. If your script supplied sample positions,
convert them to times first. For example, at 100 Hz with a start time of zero,
sample 301 is 3 seconds.

The new event inherits the epoch at its insertion position. A supplied epoch
affects latency only when the epoch field comes first. History records the
insertion and each field edit in order. As in EEGLAB, the linked original
event receives a second duration conversion, so its duration can differ
from the event duration.

``pop_selectcomps`` asks which components to plot, then opens a scalp map and a
button for each one, 35 per window. Clicking a button opens ``pop_prop`` with
Cancel, ACCEPT/REJECT, and OK. OK in ``pop_prop`` returns the mark to the grid;
Cancel there drops it. OK in the grid stores ``EEG.reject.gcompreject``; Cancel
in the grid discards the marks. The button label is ``Set thresholds``. EEGLAB spells that
button ``Set threhsolds``. Both that button and ``See comp. stats`` stay
disabled until ``pop_icathresh`` and ``EEG.stats.compenta`` exist.

``pop_firpmord`` follows MATLAB ``firpmord``: relative deviations, the Herrmann
length, ``ceil(L) - 1``, and one extra tap when the last band passes and that
order is odd. The ``pop_firpm`` Estimate button then rounds the order up to an
even number.

``pop_dipfit_settings`` keeps a channel-file keyword transform when one
matches. Otherwise it fills the montage warp from ``coregister(..., warp='auto')``
instead of the unscaled ``standard_1005`` matrix. Co-register and the channel
omit button are enabled. Ok is refused while the matrix is empty unless No
Co-Reg is checked. EEGLAB leaves an unmatched matrix blank and waits for
Co-register. ``coord_transform`` ``warpfiducials`` and ``alignfiducials`` warp
nasion, LPA, and RPA. Creating a head model from an MRI and eLORETA stay
disabled in the menu: FieldTrip MRI segmentation and ``ft_sourceanalysis``
eLORETA are not available, and a partial solver would not match EEGLAB.
Direct calls still raise ``DIPFITUnavailableError`` with the same reason.
Dipole plots draw the packaged avg152t1 volume for spherical BESA models and
the packaged standard_mri volume for MNI models. Slice extents use the voxel
size, so a 2 mm avg152t1 voxel stays 2 mm in the image. A custom MRI is
refused. Fine-fit Plot map titles the figure ``IC n``. OK stores the dipole on
screen, including a flipped moment, and records those coordinates so history
replays them without another fit. Plot dipole
draws only the dipoles whose fit checkbox is selected. EEGLAB draws a second
dipole whenever its position is nonzero, including when that checkbox is clear.

``pop_selectevent`` emits a warning when no events match the selection, with
instructions to check type names/codes and field ranges. Continuous data can
still be returned with no events (or only retained boundary events). EEGLAB
can return this empty selection silently; EEGPrep deliberately reports it.

The data and ICA rejection menus calculate marks, open scrolling data for
inspection, and retain the calculation commands when you choose **Close (keep
marks)**. The probability and kurtosis **PLOT** buttons calculate marks and open
the same scrolling rejection browser as **Scroll Data** or **Scroll Acts.**,
where you can inspect and change epoch marks interactively. EEGLAB's **PLOT**
opens the interactive ``rejstatepoch`` viewer, which has not been ported to
EEGPrep. Edit thresholds in the rejection menu and calculate again to change
the limits. Cancelling the menu discards its changes.

.. list-table::
   :header-rows: 1

   * - Topic
     - Migration rule
   * - Arrays
     - Use Python/NumPy zero-based indexing when slicing data.
   * - User-facing selectors
     - Keep channel, component, dataset, and epoch numbers one-based in GUI
       dialogs and command strings unless a function documents otherwise.
   * - ``pop_select`` channel arguments
     - Python ``channel``, ``nochannel``, and ``rmchannel`` use zero-based
       indices from ``0`` through ``EEG['nbchan'] - 1``. Subtract 1 from
       EEGLAB channel numbers before passing them to Python, or use labels
       such as ``channel=['Cz', 'Pz']``. Digit strings are labels too.
       For example, ``rmchannel=["5"]`` removes the channel labeled ``"5"``,
       while ``rmchannel=[5]`` removes the sixth channel.
       The GUI uses one-based numbers
       from ``1`` through ``EEG['nbchan']``. After cropping channels, use
       the current dataset's channel count. Python range errors report
       the invalid indices, current count, and both valid ranges. GUI
       errors preserve the entered channel numbers and give the valid
       one-based range.
   * - Globals
     - EEGPrep functions take explicit inputs. The shared console namespace is
       session state, not a hidden global dependency.
   * - Runtime EEGLAB checkout
     - Installed EEGPrep does not read from ``src/eegprep/eeglab``.
   * - Optional toolboxes
     - MATLAB-only LIMO, FieldTrip STUDY source statistics, MRI BEM creation,
       AFNI atlas clipping, and unavailable ICLabel network artifacts fail
       clearly instead of being faked.
   * - DIPFIT MNI model
     - The default head model is the packaged dipoli boundary-element volume
       from DIPFIT ``standard_vol.mat``. Grid search uses EEGLAB's
       ``linspace(-85,85,24)`` and ``linspace(0,85,12)`` points that fall
       inside the brain mesh. Nonlinear refinement follows FieldTrip's
       ``fminunc`` settings: ``TypicalX`` of 10 mm, so the forward difference
       is ``sqrt(eps)*sign'(x)*max(|x|, 10)``, a scaled BFGS inverse Hessian,
       and a cubic Wolfe line search. The bracket end ``a`` is the last step
       that met sufficient decrease. Sectioning keeps a trial at least 10%
       of the interval from ``a`` and 50% from the other end.
       Relative TolFun is ``1e-9`` and TolX is ``1e-6``. ``MaxFunEvals`` is
       ``2*MaxIter*n`` (6000 for one dipole at the default 1000 iterations).
       Component 3 of the MNI fit
       matches EEGLAB and remains inside the brain mesh. Nonlinear
       positions are unconstrained by default, as in FieldTrip. EEGLAB's settings
       dialog switches a channel file whose name contains
       ``standard-10-5-cap385`` to the BESA sphere. EEGPrep keeps the MNI
       model and applies that file's cap385-to-MNI coregistration. A channel
       file that matches no keyword keeps the template transform. An empty
       transform is left unchanged and a fit logs a warning, because those
       electrodes are not rotated into the head model.
       ``standardBESA`` uses the four-shell leadfield (radii 71, 72, 79, and
       85 mm; conductivities 0.33, 1, 0.0042, and 0.33). A custom
       head-model file is a boundary-element volume when it contains
       ``bnd``, ``mat``, and ``cond`` with type dipoli, bemcp, or openmeeg.
       OpenMEEG is recognized and rejected. Any other head-model file raises
       instead of falling back to the sphere. Creating a bemcp or dipoli
       system matrix from an MRI, and eLORETA, stay unsupported.
   * - Scripts
     - Assign return values explicitly outside ``eegprep-console``.

Command Translation Examples
============================

.. list-table::
   :header-rows: 1

   * - Migration intent
     - EEGPrep Python
   * - Load a dataset
     - ``EEG = pop_loadset("sample_data/eeglab_data.set")``
   * - Filter
     - ``EEG = pop_eegfiltnew(EEG, locutoff=1, hicutoff=40, plotfreqz=False)``
   * - Resample
     - ``EEG = pop_resample(EEG, 64)``
   * - Average reference
     - ``EEG = pop_reref(EEG, [])``
   * - Epoch
     - ``EEG = pop_epoch(EEG, ["square"], [-1, 2])``
   * - Run ICA
     - ``EEG = pop_runica(EEG, icatype="picard", gui=False)``
   * - Classify ICs
     - ``EEG = pop_iclabel(EEG, "default")``
   * - Create a STUDY
     - ``STUDY, ALLEEG, com = pop_study(None, ALLEEG, name="My study", return_com=True)``

History Replay
==============

In MATLAB EEGLAB, menu commands appear in the MATLAB command window. In
EEGPrep, use ``LASTCOM`` and ``ALLCOM``:

.. code-block:: python

   EEG, LASTCOM = pop_resample(EEG, 64, return_com=True)
   ALLCOM.append(LASTCOM)

Inside ``eegprep-console``, a bare call can update the current dataset:

.. code-block:: python

   pop_resample(EEG, 64)

In normal Python, assign the return value:

.. code-block:: python

   EEG = pop_resample(EEG, 64)

Indexing Boundaries
===================

EEGPrep intentionally keeps both conventions visible:

* Python arrays are zero-based: ``EEG["data"][0, :]`` is the first channel.
* GUI channel/component/dataset selectors are one-based.
* ``abspeak``, ``matcorr``, ``mapcorr``, ``matperm``, ``hungarian``,
  ``getchanlist``, ``shuffle``, and ``eeg_amplitudearea`` use 1-based indices,
  including ``shuffle``'s dimension. Subtract 1 before indexing a NumPy array.
* Event ``latency`` fields are sample positions in the EEGLAB-facing event
  model.
* ``icachansind`` is normalized after loading so internal indexing is
  consistent, then converted back when saving.

MATLAB Structure Transport
==========================

When passing lists of dictionaries through the MATLAB bridge, numeric and text
values in the same field retain their individual types regardless of record
order. For example, ``42.0`` remains a MATLAB double when another record holds
``"boundary"``; it does not become ``"42.0"``. ``eeg_checkset`` then converts
that mix with the same rules as ``num2str`` (``eeg_checkset.m`` lines
1235-1242): ``65.0`` next to ``boundary`` becomes ``'65'``. A list that is
entirely numeric stays numeric.

Known Differences from EEGLAB
=============================

These are intentional. EEGPrep does not reproduce the EEGLAB result.

.. list-table::
   :header-rows: 1

   * - Topic
     - What EEGPrep does
   * - Empty ``etc``
     - ``eeg_checkset`` stores a missing or empty ``etc`` as ``{}`` and leaves
       ``eeglabvers`` unset. EEGLAB ``eeg_emptyset.m`` line 83 sets ``etc`` to
       ``[]``. ``eeg_checkset.m`` lines 1297-1298 then assign
       ``EEG.etc.eeglabvers``, and ``eeg_checkset(eeg_emptyset)`` on EEGLAB
       ``d0963be9`` returns a struct. That field records the EEGLAB release
       that last checked the dataset. EEGPrep has no EEGLAB release to record.
       A saved empty dictionary is an empty array, which EEGLAB stamps when it
       opens the file. An ``eeglabvers`` value already present is kept.
       ``test_empty_etc_round_trip_is_a_dict`` locks the empty dictionary.
   * - Channel-coordinate validation
     - ``pop_chanedit`` rejects non-numeric or non-finite coordinates with
       an error naming the field; blank values remain allowed. EEGLAB pins
       ``8ac485f6`` and ``d0963be9`` share the same ``pop_chanedit.m`` logic
       and line ranges: ``str2num`` followed by ``reformat``/``eval`` without
       rejecting non-numeric text (lines 681-685 and 1119-1124).
   * - Channel-coordinate transforms
     - ``pop_chanedit`` accepts only numeric assignments supported by its
       restricted syntax-tree parser, such as ``X=-Y`` or
       ``TMP=X; X=-Y; Y=TMP``. Imports, attributes, function calls, and indexed
       assignments raise ``ValueError`` without changing the input locations.
       Constants must be finite numbers; integer literals are limited to
       ±2**53. Powers require literal exponents from -12 to 12, so ``X=Y**2``
       works while power towers and variable exponents are rejected before
       evaluation. EEGLAB pins ``8ac485f6`` and ``d0963be9`` share unrestricted
       ``eval`` of the transform string, with the same logic and line ranges
       (``pop_chanedit.m`` lines 599-643).
   * - BIDS TSV bytes
     - TSV sidecars are decoded as UTF-8, and a leading UTF-8 BOM is removed.
       A file that is not valid UTF-8 is decoded as Latin-1, so ``0xB5`` stays
       µ and ``0x80`` stays U+0080. On MATLAB R2025b with
       ``DefaultCharacterSet`` UTF-8, EEGLAB ``loadtxt`` maps both bytes to
       U+FFFD and leaves the BOM as U+FEFF on the first header. A Windows-1252
       MATLAB session maps ``0x80`` to the euro sign.
   * - BIDS JSON bytes
     - JSON sidecars must be UTF-8. A leading UTF-8 BOM is removed and the
       file is accepted. Bytes that are not UTF-8 raise
       ``UnicodeDecodeError``. EEGLAB ``bids_loadfile`` reads a Latin-1 JSON
       file and replaces the undecodable byte, so the bytes for ``café``
       become ``caf`` followed by U+FFFD. The same reader errors when the
       file starts with a UTF-8 BOM.
   * - STUDY ``pop_clust`` algorithm ``kmeans``
     - EEGLAB calls ``kmeans(data, k, 'replicates', 10, 'emptyaction', 'drop')``.
       Cluster numbers follow MATLAB's random stream and are not reproduced.
       EEGPrep uses a seeded NumPy initialization and Lloyd updates.
   * - STUDY clustering dialog
     - EEGLAB's dialog calls ``kmeans_st(real(clustdata), clus_num, 150)``
       with random restarts. The command-line path calls ``kmeanscluster()``.
       EEGPrep's dialog uses the ``kmeanscluster`` route.
   * - ASR calibration on a short recording
     - ``clean_asr`` still removes high-power calibration windows when
       ``fit_eeg_distribution`` does not return a positive scale. The scale is
       then the median and MAD of each channel's window RMS. EEGLAB's fit
       errors once only a few windows are available, and ``clean_asr`` then
       calibrates on every sample.
   * - ASR on a very short recording
     - With calibration reference selection off, two or three 0.5 s RMS
       windows make ``round(n * width)`` include 0. ``clean_asr`` raises
       ``ASRCalibrationError``. ``pop_clean_rawdata`` skips burst repair,
       keeps the sampling rate, and still runs window removal. EEGLAB's
       calibration fit indexes that width (``asr_calibrate.m`` lines
       392-395, the same index as ``fit_eeg_distribution.m`` lines 112-115).
       ``clean_artifacts.m`` lines 270-275 then ``return``, which leaves the
       rounded sampling rate in place and skips window removal. The
       21-channel, 89-sample recording at 128 Hz has two windows, and eleven
       of those widths round to zero.
   * - ASR reference selection leaving three RMS windows
     - Automatic reference selection can leave three RMS windows.
       ``asr_calibrate.m`` lines 392-395 then index a zero fit width.
       ``clean_asr`` raises ``ASRCalibrationError``. ``clean_artifacts`` and
       ``pop_clean_rawdata`` leave the post-channel samples unrepaired, keep
       the sampling rate, and still run the final window stage.
       ``clean_artifacts.m`` lines 270-275 ``return`` before the sampling-rate
       restore (line 311) and before window removal (line 318) (#651).
   * - ASR flags the whole recording with burst rejection on
     - EEGPrep warns and returns zero samples. Through clean_rawdata 2.13,
       EEGLAB keeps the unrepaired recording under an all-false sample mask
       before window rejection. See
       `sccn/clean_rawdata#64 <https://github.com/sccn/clean_rawdata/issues/64>`_
       for the change to match EEGPrep.
   * - All-zero channel after ASR
     - EEGPrep returns exactly zero. MATLAB's ``sqrtm`` leaves a roundoff
       residual on that channel (#643).
   * - One-channel ``clean_windows`` sort
     - ``clean_windows.m`` line 115 calls ``sort(wz)`` with no dimension.
       One channel is one row, so MATLAB sorts that row across time and the
       fit then fails (#583). EEGPrep sorts across channels, so the loud
       window stays at its time index. When that selection is shorter than
       one 0.5 s RMS window, ``clean_asr`` raises ``ASRCalibrationError``
       with the sample counts. A correct ``sort(wz, 1)`` reaches that same
       short-reference error; MATLAB's sort reaches the fit instead.
   * - One ASR calibration window
     - ``clean_asr`` raises ``ASRCalibrationError`` when fewer than two
       calibration RMS windows are available, and when the calibration is
       shorter than one window. The calibration is the reference
       ``clean_windows`` kept, so a longer recording is not substituted
       when that reference is shorter than one 0.5 s RMS window
       (``asr_calibrate.m`` line 191). The error names the window count or the
       sample counts. EEGLAB's ``asr_calibrate`` asks for different
       ``BurstCriterionRefTolerances`` (``asr_calibrate.m`` lines 189-204).
       ``pop_clean_rawdata`` warns and skips the burst stage. A requested
       window-removal stage still runs. EEGLAB wraps the Euclidean
       ``clean_asr`` call in ``try``/``catch`` (``clean_artifacts.m`` lines
       270-275) and ``return`` leaves before window removal (line 318) and
       before the rounded sampling rate is restored (line 311). Riemannian
       calibration raises the same error, and ``pop_clean_rawdata`` skips
       that burst stage too. EEGLAB's Riemannian call is outside the
       ``try``/``catch`` (lines 267-268).
       Channel cleaning has already run by then. On the 32-channel,
       1024-sample crop of ``eeglab_data.set`` starting at sample 1034,
       with the GUI preset (burst cutoff 20, rejection on, window criterion
       0.25), both sides keep 26 channels. The calibration section is 28
       samples, so ``asr_calibrate.m`` line 190 errors. EEGLAB returns that
       26 by 1024 array. EEGPrep still removes windows and keeps 551
       samples (#663). This is that early return, not the flat-channel
       repair (#649) and not a zero fit width (#655).
   * - Final window removal with a handful of windows
     - ``clean_windows`` raises ``ValueError`` naming ``clean_windows`` when
       the narrowest ``round(n * width)`` is 1 or less, and the message says
       to use a longer recording or set ``WindowCriterion`` to ``'off'``.
       Eleven windows still fit. EEGLAB's ``fit_eeg_distribution.m`` descends
       the same grid. At width 1, ``X(1:m,:)`` is a row when the dropout grid
       has several columns, ``histc`` returns a row, and ``logq(1:end-1,:)``
       is empty, so line 126 raises
       ``MATLAB:bsxfun:arrayDimensionsMustMatch``. The nested copy in
       ``asr_calibrate.m`` transposes a one-row histogram (line 397) and does
       not hit that ``bsxfun``. Burst rejection on the 1024-sample crop
       starting at sample 1183 leaves 5 windows, and the final
       ``clean_windows`` (``clean_artifacts.m`` line 320) is where EEGLAB
       crashes (#664).
   * - ASR at a low sampling rate
     - ``clean_asr`` raises an error naming the sampling rate when the default
       spectral breakpoints are not monotonic. ``pop_clean_rawdata`` warns and
       leaves the recording unchanged. EEGLAB's ``clean_asr`` reports that
       ``yulewalk`` was not found, and ``clean_artifacts`` prints that message
       and returns the recording.
   * - NaNs during re-referencing
     - ``pop_reref`` leaves a NaN on a channel only when that sample or the
       reference subtracted from it is NaN. EEGLAB multiplies by a reference
       matrix that contains explicit zeros, so ``0*NaN`` marks every channel
       at that time. A 12 by 36 crop at 64 Hz that keeps both reference
       channels, with one channel flat and a 4-sample NaN on a different
       non-reference channel, keeps those 4 NaNs. EEGLAB marks all 12
       channels (48 NaNs), so the masks differ at 44 samples. The flat
       channel does not create that gap. ``test_pop_reref_keeps_a_nan_on_its_channel``
       and ``test_pop_reref_keepref_on_keeps_a_four_sample_nan_on_its_channel``
       lock the EEGPrep result. The nightly comparison already treats this
       matrix spread as a match when the finite samples agree.
   * - Float32 reference
     - ``pop_reref`` and ``reref`` sum the reference in float64 and cast once
       back to float32. The EEGLAB develop branch does the same for an average
       reference since November 2026 (``reref.m``, sccn/eeglab#998), and still
       multiplies a single-precision reference matrix for an explicit reference,
       as it did for both before. For an average reference before that change,
       on ds003061 sub-001 (64 channels, 194048 samples, peak
       259369.28125 µV), that single-precision product differed from the
       correctly rounded float32 result by at most 0.15625 µV (RMS
       0.004684294629 µV). An OpenBLAS Haswell single-precision product of the
       same recording differed from it by 0.109375 µV (RMS 0.00235126327796 µV)
       and changed with the thread count. The correctly rounded float32 values are at most
       0.0078125 µV from the exact real average (RMS 0.000584188801266 µV).
       ``test_average_reference_matches_matlab_on_64_channel_float32`` compares
       EEGPrep with the exactly rounded float32 result at 1e-5 µV and checks
       that EEGPrep is at least as close to that result as EEGLAB.
       ``test_float32_average_reference_matches_exact_rounding`` locks the
       same rounding on a large-magnitude input whose float32 channel sum is
       not the real sum.
   * - Repeated ``pop_select`` trials
     - With ``sorttrial='off'``, a repeated trial is kept at its first
       position. ``trial=[5, 4, 3, 2, 1, 5]`` stays ``[5, 4, 3, 2, 1]``.
       EEGLAB ``pop_select.m`` lines 282-286 call ``unique_bc``
       (``unique(..., 'legacy')``), which keeps the last copy, so the same
       input becomes ``[4, 3, 2, 1, 5]``.
       ``test_sorttrial_off_keeps_the_first_copy_of_a_duplicate`` locks the
       EEGPrep order.
   * - Baseline across a boundary
     - Without a boundary event, ``pop_rmbase`` subtracts the baseline mean
       from the whole continuous recording. With a boundary event and a
       text first event type, it corrects only the requested samples, even
       if all boundaries are at the start or end. If the range crosses a
       boundary, each segment uses the mean of its own selected samples.
       EEGLAB revision ``7620314bc`` can apply a range starting after sample
       1 to the wrong points. For example, after a start cut it corrects
       points 1 to 20 for a request of 21 to 40. EEGPrep and EEGLAB revision
       ``311d2fede`` use points 21 to 40.

       With a numeric first event type and ``option_boundary99`` enabled,
       a cut can leave a ``-99`` boundary. If all boundaries are at the
       edges, both programs subtract the baseline mean from the whole
       recording. With an interior numeric boundary, EEGPrep still
       corrects only the selected samples, while EEGLAB shifts the whole
       recording.

       EEGLAB uses ``nan_mean`` and boundary
       segments only on continuous data whose first event type is text
       (``pop_rmbase.m`` lines 176-198, ``rmbase.m`` lines 108-110).
       Otherwise (a numeric first type, no events, or epoched data) it uses
       plain ``mean()`` at ``pop_rmbase.m`` line 202, so one baseline NaN
       turns the channel NaN and boundaries are ignored. EEGPrep ignores
       NaNs when computing the baseline mean.
   * - BDF ``bdfeventmode``
     - ``pop_biosig`` decodes modes 1-8 and 99. EEGLAB passes the mode to
       ``sopen`` as ``BDF:[n]``. The ``sopen`` regexp matches ``BDF:n`` only,
       so the brackets are ignored and EEGLAB always decodes mode 4.
   * - BDF ``blockrange`` event types
     - ``pop_biosig`` keeps each trigger code on the latency of its own edge
       when ``blockrange`` starts after an earlier event.
       ``biosig2eeglabevent`` writes the latency on ``event(count)`` and the
       type on ``event(index)``. After events before the window are skipped,
       ``count`` and ``index`` diverge, so a kept event receives another
       event's type or an empty type that EEGLAB returns as NaN. The
       latencies match.
   * - BDF window shorter than the channel count
     - ``pop_biosig`` keeps a short window channel-major. One second of
       ``jo1_3.bdf`` is 256 channels by 256 samples after ``Status`` is
       removed, at 256 Hz, from sample ``start * srate`` inclusive through
       ``stop * srate`` exclusive. ``biosig2eeglab.m`` lines 72-74 transpose
       ``sread`` output only when ``abs(dat.NS - size(DAT,1)) > 1``. ``sopen``
       has already removed ``Status``, so that window is 256 by 256 while
       ``NS`` is still 257. EEGLAB leaves the matrix sample-major: the
       returned data is the transpose, and ``nbchan``, ``pnts``, the rate,
       ``xmin``, ``xmax``, and the channel labels still match. The ``[3, 4]``
       window keeps trigger 34 at sample 96. The ``[0, 1]`` window has no
       events.
   * - BDF trigger codes
     - ``pop_biosig`` stores the integer Status code, including codes above
       255. With no ``blockrange``, EEGLAB's ``importannot`` (default on)
       maps codes above 255 through BioSig ``eventcodes.txt``, so ``0x105``
       becomes ``artifact:Failing Electrode``. ``eeg_checkset`` then stores
       every event type as a string.
   * - BioSemi Status channel
     - ``pop_biosig`` removes ``Status`` only when ``rmeventchan`` is
       ``on``. ``rmeventchan="off"`` keeps the channel both when triggers are
       imported and when ``importevent="off"``. ``importevent="off"`` leaves
       the events already stored by the file reader. EEGLAB's ``sopen``
       deletes the Status column from ``ReRefMx`` (``sopen.m`` lines
       1037-1038) for every BDF file before the samples are read, so the
       returned data never contains ``Status``.
   * - BDF event modes 3 and 5
     - ``pop_biosig`` keeps each trigger code on the rising or falling edge
       that produced it. ``bdf2biosig_events.m`` lines 88-89 and 104-105 build
       ``POS`` in time order and ``TYP`` as all rises followed by all falls,
       so those two arrays no longer correspond.
   * - EGI ``epoc`` pauses
     - ``pop_readegi`` renames every ``epoc`` event to ``boundary`` when no
       ``tim0`` event is present. EEGLAB's ``for index = indepoc`` walks a
       column vector once. A single pause is renamed. Two or more pauses make
       ``EEG.event(index).type`` fail, the surrounding ``try`` discards the
       error, and every pause stays ``epoc``.
   * - EGI ``epoc`` with ``tim0``
     - ``pop_readegi`` reshapes a continuous recording when both codes are
       present, the sample count divides evenly by the number of ``epoc``
       events plus one, and the ``epoc`` latencies are exactly ``k * pnts``
       for ``k = 1 .. n``. That latency is the last sample of epoch ``k``.
       The ``epoc`` events are then removed; the pauses become the trial
       boundaries, and the other events stay. If the pauses are spaced
       differently, or the length does not divide, the recording stays
       continuous and every event stays. EEGLAB deletes ``EEG.event(1)``
       with the channel-loop index and sets ``trials`` to that epoch count.
       ``eeg_checkset`` then sees two-dimensional data and sets ``trials``
       back to 1, so the samples stay continuous and only the first event
       is removed. When the length does not divide evenly, EEGLAB leaves
       the events in place.
   * - Epoched event sort
     - ``eeg_checkset(..., 'eventconsistency')`` sorts by epoch, then by
       latency. EEGLAB asks ``pop_editeventvals`` to sort on epoch and then
       latency, but that function takes the epoch order from the unsorted
       events and applies it to the latency-sorted list. Events A (epoch 2,
       latency 75), B (1, 15), C (1, 5), D (3, 145) come out C, B, A, D here
       and B, A, C, D in EEGLAB. Events X (2, 85), Y (2, 72), Z (1, 8) come
       out Z, Y, X here and X, Z, Y in EEGLAB.
   * - One-value ``pop_epoch`` ``valuelim``
     - A single limit is a symmetric exclusive bound. ``valuelim=[50]``
       keeps an epoch only when every sample is strictly inside (-50, 50).
       The value 50 itself is an outlier. With limits ``[-0.5, -0.1]`` at
       64 Hz that window is 26 samples, so two ``rt`` events whose samples
       are 10 are returned as shape ``(29, 26, 2)``. A sample of 50 in one
       window drops that epoch, and samples of -60 drop both.
       ``pop_epoch.m`` lines 37-39 and ``epoch.m`` lines 19-21 describe
       this rule on pin ``d0963be9``. ``pop_epoch.m`` line 224 passes a
       one-element limit through unchanged, and ``epoch.m`` lines 133-136
       read the second element only after the first comparison succeeds.
       A scalar 50 therefore rejects every epoch whose minimum is not
       above 50, which is why the same two windows come back empty.
       ``test_single_valuelim_is_a_symmetric_bound`` locks the EEGPrep
       result.
   * - Continuous rejection with ``trials`` 0
     - ``eeg_eegrej`` sets ``trials`` from the data shape before checking
       events, so a stored 0 does not delete events past sample 1.
       ``eeg_checkset.m`` lines 440-449 remove latencies above
       ``pnts*trials+1`` while ``trials`` is still that stored value.
       Lines 821-826 then set ``trials`` from ``size(data,3)``, which is 1
       for a continuous recording. EEGLAB has already dropped the events.
       Lines 792-827 perform that correction only while ``EEG.data`` is
       non-empty. Rejecting every sample leaves the array empty, so the
       stored 0 remains while the xmax snap at line 849 still runs.
       Continuous data is one trial (lines 49-50). ``eeg_eegrej`` reports
       ``trials`` 1 and ``xmax = xmin - 1/srate``, and it keeps the boundary
       at latency 0.5. A full rejection whose stored count is already 1
       stays 1 in EEGLAB as well. A continuous recording carries ``trials`` 1.
   * - Extended properties on the Plot menu
     - EEGLAB ``d0963be9`` shows extended component properties under Tools >
       Classify components using ICLabel. EEGPrep also lists View extended
       channel properties and View extended component properties on the Plot
       menu.
   * - LORETA-KEY leadfield
     - The LORETA-KEY choice builds a 20 mm grid inside a 75 mm radius. The
       leadfield uses the selected head model. FieldTrip's LORETA-KEY atlas and eLORETA source
       analysis are not bundled. ``pop_dipfit_loreta`` asks for
       ``pop_leadfield`` when ``EEG.dipfit.sourcemodel`` is missing, then
       reports the missing FieldTrip backend.
   * - DIPFIT history
     - Settings, fitting, leadfield, and dipole-plot commands are stored as
       Python keywords so ``eegprep-console`` can replay them. EEGLAB stores
       the same calls as ``'key', value`` pairs. A ``linspace`` string entered
       for the coarse-fit grid is kept as that string.
   * - DIPFIT co-registration
     - The Co-register button stays disabled. The FieldTrip coregistration
       window is not bundled. No Co-Reg. remains available for an empty
       transform.
   * - Numeric boundary types
     - Consecutive equal-latency boundaries are merged whether ``type`` is
       the string ``boundary`` or the number ``-99`` with
       ``option_boundary99`` on. EEGLAB skips that merge when the first
       event type is numeric, so two ``-99`` boundaries with durations 1
       and 2 stay separate. EEGPrep keeps one boundary whose duration is 3.
   * - Quoted channel-selection text
     - ``pop_chansel`` keeps an empty quoted token as an empty label, and
       it removes leading and trailing braces. ``'', Cz`` selects an
       empty label and ``Cz``. ``{Cz, Fp1}`` selects ``Cz`` and ``Fp1``.
       EEGLAB ``parsetxt`` treats quotes, spaces, and commas as delimiters
       and drops empty pieces (``parsetxt.m``). That scan keeps ``Cz``
       from ``'', Cz``, and it keeps ``{Cz`` and ``Fp1}`` from
       ``{Cz, Fp1}``.
       ``test_pop_chansel_keeps_an_empty_quoted_token`` and
       ``test_pop_chansel_reads_a_brace_wrapped_channel_list`` lock the
       EEGPrep selections.
   * - Spectrum frequency range
     - ``spectopo`` requires ``freqrange`` as ``[lo hi]`` with
       ``0 <= lo < hi <= Nyquist`` and names the function in the error.
       EEGLAB ``spectopo.m`` line 183 rejects the same input inside
       ``finputcheck`` with a message that does not name the frequency bounds.
   * - Identical dataset comparison
     - ``pop_envtopo`` on two identical datasets plots the near-zero
       difference. EEGLAB can raise an axes-limit error on that difference.
   * - Component-envelope dataset indices
     - ``pop_envtopo`` records ``EEG([i j])`` when the dialog or an explicit
       ``subindices`` value names that pair in ``ALLEEG``. A two-dataset list
       with no indices is recorded as ``pop_envtopo(EEG, ...)``. Replaying
       ``EEG([3 1])`` keeps ``[3 1]``. EEGLAB ``pop_envtopo.m`` lines 170-174
       write ``EEG([subindices])`` only after the dialog creates
       ``subindices``. A scripted two-dataset call leaves that history line
       unset, so the returned command does not name the datasets.
   * - Component head-plot color scale
     - Component ``pop_headplot`` maps use per-map ``absmax`` limits and the
       ``jet`` colormap. EEGLAB ``pop_headplot.m`` lines 424-439 fix component
       ``maplimits`` at ``[-1 1]``. ``icadefs.m`` selects ``turbo`` when
       MATLAB is newer than 20.01 and ``jet`` otherwise. Per-map ``absmax``
       keeps small component weights visible.
   * - Head-plot history assignment
     - EEGLAB prefixes ``EEG =`` when a spline file is computed because
       ``pop_headplot`` returns the dataset. EEGPrep writes the spline file
       onto the dataset during the call and returns the figures, so the
       history command does not assign over ``EEG``.
   * - DIPFIT ``standardBESA`` forward model
     - ``model="standardBESA"`` uses the four-shell concentric sphere in
       ``standard_BESA.mat`` (radii 71, 72, 79, and 85 mm; conductivities
       0.33, 1, 0.0042, and 0.33). The grid and nonlinear fit follow DIPFIT.
       ``model="standardBEM"`` uses the packaged dipoli volume described above.
   * - Degenerate electrode positions
     - ``clean_channels``, spherical ``eeg_interp``, ``spheric_spline``,
       ``sphericalSplineInterpolate``, and ``headplot`` raise ``ValueError``
       when Cartesian electrode positions are identical or collinear. Planar
       or nearly planar positions, including a ring around the head, produce
       a ``UserWarning`` and the call still runs. The test uses singular
       values of the centered position matrix, which are unchanged by
       translation and uniform scaling. A uniform hemispherical shell has
       thickness ratio 1/2; an axis below one quarter of that ratio is
       treated as missing. Inverse-distance and space-time interpolation
       stay quiet on a planar cap and raise when the flat coordinates
       are identical or collinear. For ``invdist`` (``v4``), two source
       channels at the same 2-D position also raise ``ValueError``, where
       EEGLAB averages them. ``eeg_interp`` classifies the channels
       it interpolates from once three or more remain, so a collinear strip
       raises even when the filled-in channels sit off that strip. Two
       distinct source channels are not rejected for collinearity alone.
       The whole located montage is still classified, so an identical or
       collinear montage still raises and a planar montage still warns.
       Two identical source channels raise. EEGLAB
       ``clean_channels`` and
       ``eeg_interp`` do not test the layout, so a collinear montage can
       come back as a channel deletion or an interpolation that does not
       reflect the recording.
   * - Named workspace variables
     - ``importevent`` and ``pop_importdata`` take the event array or data
       array directly. ``importevent.m`` lines 199 and 228 call
       ``evalin('caller', event)`` when the event argument is a character
       name and no file of that name exists. ``pop_importdata.m`` documents
       ``'data'`` as a variable name in the base workspace and
       ``pop_editset`` evaluates it. EEGPrep has no caller workspace.
       ``test_reference_importevent_original_named_workspace_variables``
       passes the same arrays and checks the latencies ``1`` and ``50``.
   * - ``topoplot`` ``plotchans``
     - 1-based indices from ``1`` through ``len(chan_locs)``. Empty draws
       every channel that has ``theta``. This matches EEGLAB ``topoplot.m``
       lines 605-608 and 703-716, including the intersection with located
       channels, and it matches ``envtopo`` and ``headplot``. A value
       outside ``1 .. n`` raises ``ValueError`` naming ``topoplot``, the
       bad values, and that range. ``'plotchans', [1 2 3]`` in
       ``pop_topoplot`` option text selects those channels.
   * - ``topoplot`` common reference
     - When there is one more channel location than value, and the last
       location is selected, that location is dropped. ``topoplot.m`` lines
       749-753 do the same. NaN and Inf values are removed from the
       locations and the values together (lines 760-779). A single
       ``plotchans`` index is kept, including ``[1]`` (``topoplot.m`` lines
       918-923).
   * - One ``topoplot`` location
     - The map needs two distinct sensor locations. One selected channel, or
       sensors that average to one point, raises ``ValueError`` from
       ``topoplot griddata_v4``. MATLAB ``griddata`` returns a non-finite map
       and warns. Duplicate coordinates are averaged when both axis gaps are
       strictly inside ``spacing(0.5 * span) ** (1/3)``; a gap equal to that
       tolerance stays separate, as in ``mergesimpts``.
   * - Empty ``topoplot`` locations
     - An interpolated ``topoplot`` raises ``ValueError`` when channel
       locations are ``None`` or empty. The message names ``topoplot`` and
       says to load locations with ``pop_chanedit`` or ``pop_readlocs``.
       A blank map with an empty location list draws the head.
       ``plot_channel_location`` uses that blank map when a channel has no
       stored location.
       EEGLAB replaces an empty ``loc_file`` with ``DEFAULT_ELOC``
       (``chan.locs``, ``icadefs.m`` line 232) at ``topoplot.m`` lines
       358-362, then passes that filename to ``readlocs``.
       ``test_missing_or_empty_channel_locations_name_the_problem`` locks
       the EEGPrep error.
   * - ``topoplot`` marker options and unknown parameters
     - ``topoplot`` draws ``emarker`` (solid point for ``.`` scaled to
       MATLAB's ``MarkerSize / 3`` diameter with zero linewidth; unfilled line
       markers for ``+``, ``x``, and ``*`` as an 8-spoke asterisk; hollow
       outlines for fillable geometric shapes including ``p``/``pentagram``
       5-point stars and ``h``/``hexagram`` 6-point stars), ``emarker2``
       (filled for fillable shapes and ``.``, still drawn when
       ``electrodes='off'``, and indexed against the filtered plotted channel
       list after located-channel, ``plotchans``, and finite-value filtering
       (with channels outside ``plotrad`` omitted without renumbering, as in
       ``topoplot.m`` lines 885 and 913-914)), ``emarkersize`` / ``emsize``, ``electcolor`` /
       ``ecolor``, and ``emarkersize1chan`` / ``emarkersizemark`` on blank
       selected-channel maps (applied directly without requiring
       ``plotdisk='on'``). Unimplemented EEGLAB ``topoplot.m`` options raise
       ``ValueError`` stating that EEGPrep does not implement the option yet
       (``conv``, ``shading``, ``whitebk``/``whiteback``/``forprint``,
       ``headrad``, ``efontsize``/``efsize``, ``nosedir``,
       ``interplimits``/``headlimits``, ``headcolor``/``hcolor``,
       ``contourcolor``/``ccolor``, ``plotdisk``, ``plotgrid``/``gridplot``,
       ``intsquare``, ``chantype``, ``drawaxis``, ``circgrid``, ``shrink``,
       ``emarkercolors``, ``scatter``, ``dipole``, ``dipsphere``,
       ``dipnorm``/``dipnormmax``, ``diplen``, ``dipscale``, ``diporient``,
       ``dipcolor``, ``contourvals``, ``pmask``); truly unknown parameters
       raise ``ValueError`` naming ``topoplot`` and the key. ``iclabel``,
       ``verbose``, ``chaninfo``, and ``masksurf`` stay allowed for caller
       compatibility.

File menu and data I/O
=======================

Scripts that used ``pop_fileio(path, dataformat=...)`` can call the reader
directly. The old format selectors map to these Python calls.

.. list-table::
   :header-rows: 1

   * - Former ``dataformat`` selector
     - Replacement call
   * - ``"eeglab"``
     - ``pop_loadset(path)``
   * - ``"brainvision"``
     - ``pop_loadbv(path)``, using the ``.vhdr`` or ``.ahdr`` header
   * - ``"neuroscan-cnt"`` or ``"neuroscan-eeg"``
     - ``pop_loadcnt(path)`` for CNT or ``pop_loadeeg(path)`` for EEG
   * - ``"egi-mff"``
     - ``pop_mffimport(path)``, using the ``.mff`` folder
   * - ``"matlab-array"``
     - ``pop_importdata(data=path, dataformat="matlab")``
   * - ``"biosig"``
     - ``pop_mneio(path)`` reads EDF, BDF, or GDF through MNE, as the old
       selector did. Use ``pop_biosig(path)`` for BioSemi Status decoding.

With no selector, choose the reader for the file extension. EGI Simple Binary
``.raw`` files use ``pop_readegi(path)``. For BrainVision, replace
``channels=[1, 2], samples=[2, 5]`` with ``chans=[1, 2], srange=[2, 5]``.
Both ranges include sample 5. For Neuroscan EEG, ``pop_loadeeg`` creates
time-locking and reaction-time events. The former reader stored each sweep
field as a separate event.

When all trials in a segmented MFF recording have the same length,
``pop_mffimport`` uses ``epochs.xml`` to locate each trial and adjust event
times. Pauses between trials add no zeros and remove no recorded samples.
``categories.xml`` supplies the trial labels and time locking events.

A continuous MFF recording that was paused is imported as EEGLAB imports it.
The gap between two ``epochs.xml`` epochs is removed, and a ``boundary`` event
with the gap length as duration marks the cut. Its latency is the last sample
before the cut (300 for a first epoch of 300 samples), not half a sample later
as ``eeg_eegrej`` writes it. A continuous recording whose first epoch does
not start at time 0 is refused, paused or not, as in EEGLAB.

These choices differ from the EEGLAB pin ``8ac485f6`` on purpose.

* ``option_single`` is not shown in Preferences. Scripts set it with
  ``pop_editoptions(option_single=0)``. See :ref:`data_precision` for what it
  does.
* ``pop_chanevent`` accepts comparisons, arithmetic, ``abs``, ``round``,
  ``bitand``, ``&``, ``|``, and parentheses. It does not evaluate arbitrary
  MATLAB text. ``pop_chanevent.m`` line 225 prefixes ``X =`` only when the
  expression contains no ``=``, so ``round(X) == -3``, ``>=``, ``<=``, and
  ``~=`` leave the channel unchanged in EEGLAB. EEGPrep evaluates those
  comparisons. ``bitand`` on a negative or non-integer channel raises an
  error that names ``pop_chanevent`` and tells you to round or take the
  absolute value first. EEGLAB errors on those inputs as well, and it also
  rejects ``bitand(abs(round(X)),1)`` when ``EEG.data`` is single precision.
* ``pop_participantinfo`` records
  ``[EEG, STUDY, command] = pop_participantinfo(EEG, STUDY);``, the line
  EEGLAB writes (``pop_participantinfo.m``). EEGLAB's function is
  interactive-only: a ``'rows'`` argument opens the table and does not apply
  the rows, so a batch MATLAB session hangs. EEGPrep's ``rows`` argument
  scripts that table. Replay the recorded line in EEGLAB to open the dialog.
* A Neuroscan CNT import keeps the file length. EEGLAB's reader can append
  three extra samples. ``loadcnt`` stores the same 0-based sample offset as
  MATLAB ``loadcnt``, and ``pop_loadcnt`` adds 1, matching ``pop_loadcnt.m``
  line 152. The first boundary is kept because its duration is left unset.
* ``pop_read_erpss`` reads channel names from the ERPSS file header.
  The MATLAB erpssimport plugin leaves ``EEG.chanlocs`` empty.
* ``pop_writeeeg(eeg, path, "TYPE", "GDF")`` writes GDF 1.25 and keeps
  the original sample count. Text event types receive numeric codes.
  For ``eeglab_data.set``, MATLAB's ``writeeeg`` writes GDF 2.11 with
  one second per block. It pads the last block with 88 NaN samples per
  channel and rescales the data to the digital range 0 to 100. With
  overflow detection on, the largest sample reads back as NaN.
* File > Import data > Using the BIOSIG interface (``pop_biosig``) reads EDF,
  BDF and GDF with the optional BioSig Python binding. The Extension Manager
  and the import menu can install it. For GDF, the binding always uses
  overflow detection and returns NaN for samples at the digital limits.
* FieldTrip File-IO is unavailable in EEGPrep. Choose the recording format
  under File > Import data > Using EEGPrep functions and plugins. Calling
  ``pop_fileio`` lists native readers for scripts that used FieldTrip.
  For MNE's file and folder readers, choose Using the MNE-IO interface
  (``pop_mneio``).
* ``pop_saveset`` creates a missing folder. EEGLAB errors when the folder does
  not exist. A failed save does not leave a partial ``.set`` or ``.fdt``, and
  it does not replace a file that was already there.
* BIDS import writes the derivative ``.set`` datasets and the ``.study`` file
  to disk under ``derivatives/eeglab``, next to the data. A read-only location
  such as a DataLad or OpenNeuro mount fails because those files cannot be
  written there. Copy the dataset to a writable folder and import that copy.
  The import does not modify the raw BIDS
  folder. Resave of a file inside the raw folder is refused. A folder import
  records ``[STUDY ALLEEG] = pop_importbids(...)`` and does not pass
  ``return_study``, which EEGLAB rejects. A recording with no ``ses-`` folder
  is written under ``sub-<label>/eeg``.
* File > Quit asks before discarding unsaved datasets. EEGLAB's Quit callback
  (``eeglab.m`` line 619) closes the window without asking. Cancel keeps
  EEGPrep open so the datasets can be saved first.
* An MFF clock latency is the exact microsecond difference between the event
  ``beginTime`` and the recording ``recordTime``, times ``srate``. On the
  bundled ``testmff`` recording the first ``stm+`` is 203960 microseconds
  after the record time, which is 50.99 samples at 250 Hz, and the epoch
  latency is -2.042 ms. EEGLAB reports 50.990568 samples.
  ``mff_decodetime.m`` uses ``1.15251e-11`` days per microsecond, about 0.42%
  below ``1e-6/86400`` (``1.157407e-11``). MATLAB's string ``datenum`` then
  mis-parses the timestamp by 0.16 to 2.44 microseconds. EEGPrep does not
  copy either error. ``classid`` is ``EVNT`` when the XML omits it, which is
  ``Event.getClassID()``. ``mffkeys`` is ``char(keylist)`` with a space after
  each colon: ``[cel#: 1, obs#: 3, ...]``. Category events use the same key
  text, for example ``[#seg: 15, subj: ...]``, keep ``classid`` empty, and
  include ``mffkeysbackup``. Category segments keep the ``status`` attribute
  from ``<seg status="...">``, and track events carry the same field.
* The File menu has one BIDS command, **File > Import BIDS folder to STUDY**.
  EEGLAB's File > Import data > From BIDS folder structure, File > Export > To BIDS
  folder structure, and the File > BIDS tools submenu (export wizard, STUDY export,
  the task, participant, and event info editors, and the validator link) are absent.
  For export, scripts and ``eegprep-console`` can call ``pop_exportbids``
  directly and ``bids_exporter`` after
  ``from eegprep.plugins.EEG_BIDS.bids_tools import bids_exporter``.
* The BIDS export wizard (``bids_exporter(gui=True)``) opens from an empty
  session: a welcome page, then a file grid with one task per file. The welcome button is ``Continue``. The
  grid shows 10 numbered rows per page, a ``browse`` column header, a browse
  button and a ``Clear`` button on each row, and ``<`` ``>`` page buttons.
  The Clear column has no header. ``pop_studywizard.m`` writes the button as
  ``CLear``; ``supergui`` displays ``Clear``, and that is the label EEGPrep
  uses. ``Clear`` empties that row. ``pop_studywizard`` has the same per-row
  button, and File > Create study > Browse for datasets opens its grid with
  10 empty rows directly, without a file chooser first.
  Participant info is one row per dataset, and event-field Levels, LongName,
  Description, and Units are written to one ``task-<task>_events.json`` at
  the dataset root. Power-line frequency is stored as a number when the EEG
  or the prompt supplies 50 or 60, and stays ``n/a`` when a scripted export
  has no value. The export asks for the frequency when that field is still
  ``n/a``.
* BIDS coordinate-system names drop ``task-``, ``desc-``, and ``run-``.
  EEGLAB's electrode writer drops only ``task-`` and ``desc-`` and can emit a
  ``run-`` name that the BIDS validator rejects. The ``sample`` column in
  ``events.tsv`` is the integer sample index.
* EDF export keeps events as EDF+ annotations and does not pad the recording.
  EEGLAB can add an event channel and drop annotations.
* ``pop_studyerp`` fills subject codes ``S01``, ``S02``, ... from the subject
  index. EEGLAB does the same with ``sprintf('S%2.2d', index)`` and does not
  wait for those codes to be typed. Each dataset cell has a browse button,
  and the commands are ordered with condition as the outer loop.
* The task-info dialog scrolls. EEGLAB draws a dialog taller than a laptop
  screen.
* ``pop_importerplab`` Cancel returns without changing the dataset. EEGLAB
  errors on Cancel.
* The main-window size in MB rounds half away from zero to one decimal.
  Python object sizes can still differ from MATLAB ``whos``.

Plugin Migration
================

Bundled plugins are importable from ``eegprep``:

.. code-block:: python

   from eegprep import pop_clean_rawdata, pop_eegfiltnew, pop_iclabel, pop_dipfit_settings

External EEGLAB MATLAB plugins are not loaded by path. EEGPrep extensions are
normal Python packages discovered through the ``eegprep.extensions`` entry
point. See :ref:`plugins` and :ref:`extensions` for the package format.

When to Stay in MNE or MATLAB
=============================

Use MNE-Python when your analysis depends on MNE-native object workflows,
forward models, reports, or statistics. Use MATLAB EEGLAB when you need an
unported MATLAB-only plugin or toolbox today. Use EEGPrep when you want
familiar preprocessing and review workflows in Python with standalone package
behavior.
