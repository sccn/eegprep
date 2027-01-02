.. _study_workflows:

===============
STUDY Workflows
===============

EEGPrep includes standalone STUDY/session surfaces for common group-level
workflows. These APIs mirror EEGLAB's STUDY-facing names while storing cached
measure data in EEGPrep-owned JSON-safe structures.

GUI Plus Console Flow
=====================

Load two or more datasets, then use ``File > Create study > Using all loaded
datasets``. ``eegprep-console`` will show ``STUDY`` and ``CURRENTSTUDY`` update
immediately. Continue with ``Study > Precompute channel measures`` and
``Study > Plot channel measures`` when the selected datasets have compatible
metadata and shapes.

The same workflow in Python can reuse the sample epoched ICA dataset:

.. code-block:: python

   from pathlib import Path
   from eegprep import pop_loadset, pop_precomp, pop_study

   ALLEEG = [
       pop_loadset(Path("sample_data") / "eeglab_data_epochs_ica.set"),
       pop_loadset(Path("sample_data") / "eeglab_data_epochs_ica.set"),
   ]
   for index, EEG in enumerate(ALLEEG, start=1):
       EEG["subject"] = f"S{index:02d}"
       EEG["condition"] = "tutorial"

   STUDY, ALLEEG, com = pop_study(None, ALLEEG, name="Tutorial study", return_com=True)
   STUDY, ALLEEG, com = pop_precomp(STUDY, ALLEEG, "channels", erp="on", return_com=True)

While it runs, precomputation logs one line per channel (``std_precomp: channel
3/32 (Cz)``), or for components one line per measure and dataset
(``std_precomp: component erp dataset 2/10 (S02)``), and a final ``std_precomp:
done`` line. ``eegprep-console`` and the terminal that started ``eegprep-gui``
show these messages. In a script, enable them with
``logging.basicConfig(level=logging.INFO, force=True)`` after ``import eegprep``
(``force=True`` replaces the warning-level handler that ``import eegprep``
installs).

Implemented Workflows
=====================

Create a STUDY from loaded datasets:

.. code-block:: python

   from eegprep import pop_study

   STUDY, ALLEEG, com = pop_study(None, ALLEEG, name="My study", return_com=True)

In the ``pop_study`` dialog (``File > Create study > Using all loaded datasets``
and ``Study > Edit study info``), browsing for a ``.set`` file loads its header
and populates subject, session, run, condition, and group immediately. Use
**Select by r.v.** (or ``eeg_dipselect`` and the ``dipselect`` command in
``std_editset``) to pre-select ICA components whose dipole residual variance is
below a percentage threshold; in-brain volume filtering is not implemented yet
and falls back to residual variance with a warning. Editing metadata with
``updatedat="on"`` copies changed ``subject``, ``condition``, ``session``,
``run``, ``group``, and ``task`` fields back to ``ALLEEG`` and marks only
modified datasets ``saved="no"``. ``rmclust`` defaults to ``"on"`` in
``std_editset``, and datasets without channel locations can have numeric labels
generated and resaved via ``addchannellabels="on"`` and ``savedat="on"``. A raw
BIDS file outside ``derivatives/`` is never overwritten: when every dataset of the
STUDY has a ``channels.tsv`` that lists all its channels, the labels come from there, standard
coordinates are added when the labels match a known montage, and the dataset is
saved under ``derivatives/eeglab`` at the same relative path, where the STUDY and
``ALLEEG`` then point.

Create a simple ERP STUDY:

.. code-block:: python

   from eegprep import pop_studyerp

   STUDY, ALLEEG, com = pop_studyerp(ALLEEG, return_com=True)

Build and inspect design variables:

.. code-block:: python

   from eegprep import pop_importgroupvar, pop_listfactors, std_builddesignmat

   STUDY, com = pop_importgroupvar(
       STUDY,
       1,
       variable="age_group",
       values={"S01": "young", "S02": "older"},
       return_com=True,
   )
   factors = pop_listfactors(STUDY, constant="off")
   design_matrix, labels, categorical = std_builddesignmat(
       STUDY["design"][0],
       [{"condition": "target", "rt": 300.0}, {"condition": "standard", "rt": 400.0}],
       expanding=True,
   )

After editing metadata, call ``STUDY = std_rebuilddesign(STUDY, ALLEEG)`` to
keep only the selected levels that still exist. For example, a design restricted
to ``pre`` keeps that selection while the STUDY contains both ``pre`` and ``post``.
If every dataset is now ``pre``, the rebuild removes the constant condition
variable. If one dataset has condition ``pre`` and another has a blank condition,
the rebuild keeps ``pre``. Empty numeric entries do not count as distinct levels.
The rebuild removes a variable if none of its selected levels remain.
It also drops subjects who are no longer in the STUDY. It selects all current
subjects if the selection is empty, the first entry is blank, or none of the
selected subjects remain. A blank later in the list is ignored.
You can also rebuild a reloaded ``.study`` file when epochs contain different
numbers of events.

EEGPrep saves a ``.study`` file in MATLAB v6 format and falls back to v7.3
if the study exceeds the v6 size limit. To write JSON, pass
``fileformat='json'`` or use a ``.json`` filename. Resaving at the existing
path with ``savemode='resave'`` writes MATLAB. In both formats,
``std_rmalldatafields`` strips cached measures from the channel groups and
component clusters on disk. The returned ``STUDY`` keeps those measures.
``pop_loadstudy`` reads MATLAB and JSON, decodes MATLAB character arrays as
Latin-1, and rebases dataset paths when the STUDY directory has moved.

.. code-block:: python

   from eegprep import pop_loadstudy, pop_savestudy

   STUDY, ALLEEG, com = pop_savestudy(STUDY, ALLEEG, "analysis.study")
   STUDY, ALLEEG, com = pop_loadstudy("analysis.study", return_com=True)

Reloading a STUDY preserves the order of numeric levels and keeps pooled
levels together. For example, ``[[1, 2], 3]`` combines positions 1 and 2 in
the first cell and keeps position 3 separate. If a dataset lacks
``trialinfo``, ``pop_loadstudy`` uses the trial information saved in the STUDY
when it has one row per epoch. For factors that vary by trial, recompute
the measures with ``savetrials="on"`` before plotting. For example, to
recompute the ERP at Cz with the full datasets loaded, run

.. code-block:: python

   from eegprep import std_precomp

   STUDY, ALLEEG = std_precomp(STUDY, ALLEEG, ["Cz"], erp="on", savetrials="on")

To save edited datasets with the STUDY, pass ``resavedatasets="on"`` or choose
**Yes** when **File > Save current study** asks to resave modified datasets.
EEGPrep writes only datasets marked ``saved="no"`` and marks each one
``"yes"`` in the returned ``ALLEEG`` after saving it. Datasets marked
``"yes"`` or ``"justloaded"`` are skipped, so you can save edited derivatives
in a study that also contains raw BIDS recordings.
EEGLAB resaves a dataset marked ``"justloaded"``, but EEGPrep skips it
because it has not changed since loading.

Precompute and plot STUDY measures:

.. code-block:: python

   from eegprep import pop_chanplot, pop_precomp, std_erpplot, std_readitc

   STUDY, ALLEEG, com = pop_precomp(
       STUDY,
       ALLEEG,
       "channels",
       erp="on",
       spec="on",
       return_com=True,
   )
   STUDY, com, fig = pop_chanplot(STUDY, ALLEEG, measure="erp", return_com=True)
   STUDY, erpdata, erptimes, fig = std_erpplot(STUDY, ALLEEG, channels=[1])
   STUDY, itcdata, itctimes, itcfreqs = std_readitc(STUDY, ALLEEG, channels=[1])

Plot functions arrange these caches into the selected design before returning
them. A one-factor design returns a list with one array per factor level. A
two-factor design returns ``data[condition][group]``. Samples are the leading
axes and subjects or cluster members are on the last axis; for example, ERP
cells are ``times x cases`` and ERSP cells are ``frequencies x times x cases``.
This matches the cell organization used by EEGLAB while keeping the arrays
directly usable from NumPy.

Channel measures are stored in ``STUDY.changrp``. Component measures are stored
on the parent ``STUDY.cluster[0]`` entry so preclustering can read the same
cached arrays. Cached measure fields follow EEGLAB names such as ``erpdata``,
``specdata``, ``erspdata``, and ``itcdata``. The selected ``design`` is recorded
in each measure group's metadata. EEGPrep stores dataset-level averages, and
optionally single-trial values, in the current standalone cache rather than
EEGLAB sidecar measure files.

Channel precomputation matches channels by label across datasets in the merged
montage order from ``eeg_mergelocs``. Repeated channel labels raise an error.
A missing requested channel also raises an error unless interpolation is on.

If you change the component selection with ``allcomps='on'`` or by editing
``STUDY['datasetinfo'][n]['comps']``, ``std_precomp`` recomputes the requested
measures and removes all stored measures from the previous selection.
With ``allcomps='on'``, each dataset contributes all of its components.
If component counts differ, the component axis spans the largest count,
with ``NaN`` where a dataset lacks a component.
For example, two datasets with 32 and 31 components contribute 63 pairs.
The component axis has 32 positions, and only the second dataset has
``NaN`` in place of component 32.

``std_precomp`` reuses measures only for the same datasets in the same order.
If you add, remove, replace, rename or reorder datasets, the next call for
channels or components recomputes the requested measures and discards the
other stored measures for that target. Changing a subject, condition, group,
session or run in ``STUDY.datasetinfo`` has the same effect. A STUDY from an
earlier version without dataset identities needs this update once.

EEGPrep checks the set name, file name, folder and dataset metadata. If you
change data in memory without changing these values, use ``recompute='on'``
for each measure you need.

The readers such as ``std_readerp``, ``std_readtopo``, the STUDY plots,
``pop_chanplot`` and ``std_preclust`` match each current dataset to its stored
row by subject, condition, group, session and run. Removing, renaming or
reordering datasets returns the stored rows of the current datasets in
``STUDY.datasetinfo`` order. After a dataset is removed, ``std_checkset`` removes
subjects who are no longer in the STUDY from design cases. It logs one warning
per affected design. If it removes child clusters, it logs a separate warning
and keeps stored parent component measures. Replacing a file under the same
subject and metadata returns the old stored rows until ``std_precomp`` runs
again. Adding an uncached dataset,
changing ``subject`` or other metadata to an uncached combination, or reading
measures without dataset identities raises an error that asks you to run
``std_precomp`` again.

For channel measures, ``rmicacomps='on'`` removes flagged ICA components and
``rmicacomps='processica'`` removes unflagged ones. Use ``rmclust=[2, 3]`` to
also remove components from clusters 2 and 3, counting each component once.
EEGPrep then fills missing requested channels by spherical interpolation
when ``interp='on'``. The dialog enables interpolation by default. Scripts
default to off. The original datasets stay unchanged. Set ``recompute='on'``
after changing these options or EEGPrep will keep the cached measures.

``specparams`` selects the spectrum with ``specmode``. Without it, or with
``'psd'``, each trial gets a Welch power spectral density. The ``pop_precomp``
dialog proposes ``'psd'`` when a dataset has a single trial and ``'fft'``
otherwise. With ``'fft'``, each epoch is detrended, tapered with
a Hamming window over its whole length and transformed, and the power is the
squared magnitude of the transform at ``k * srate / nfft`` for ``k`` from 1 to
``nfft // 2 - 1``, without the 0 Hz and Nyquist values, as EEGLAB ``std_spec``
computes it. ``logtrials`` sets the average over trials stored in ``specdata``:
``'on'`` (the default for ``'fft'``) averages the decibels of the trials and
``'off'`` (the default for ``'psd'``) converts the average power to decibels.
``'pmtm'``, ``'pburg'`` and ``'ft_freqanalysis'`` raise an error.

A dataset with a single trial (continuous data) is first cut into 1 s epochs,
one every 0.5 s, as EEGLAB ``std_spec`` does, and the spectrum (``'psd'`` or
``'fft'``) is computed on these epochs. An epoch that contains a boundary
event or runs past the end of the recording is left out, and a recording
that leaves no epoch, for example one shorter than 1 s, raises an error.
With ``savetrials='on'`` the stored trials are these epochs. The spectrum of a
continuous dataset stored by an earlier version of EEGPrep was a Welch estimate
over the whole recording: recompute it with ``recompute='on'``.

Set the units of ERSP plots in ``erspparams``. The default, ``scale="log"``, reports
decibels. Use ``scale="abs"`` for a linear power ratio to baseline, or
``basenorm="on"`` for signed z scores. With ``trialbase="on"``, each trial
uses its own baseline and the average needs no second correction. With
``trialbase="full"``, each trial first uses its entire time range and the
average then uses the requested baseline. Setting ``baseline=np.nan`` with
``trialbase="off"`` gives raw power on the requested scale.

When several whole recordings from one subject share a design cell,
``std_erspplot`` weights each channel's mean power by the number of trials
before applying the cell baseline and output scale. This also works with
``savetrials="off"``. After changing options or loading older measures,
rerun ``std_precomp`` with ``ersp="on", recompute="on"``.

Channel ERSP and ITC require at least two epochs per dataset.
For component ERSP and ITC, a dataset with one epoch can come first
if the next dataset for that subject and session has multiple epochs.
Both must use the same sample rate, epoch limits, ICA decomposition and
selected components. A lone or trailing single epoch raises an error.

Cluster plots pool trials for each component within each design cell,
subject, session and ICA decomposition. For example, combine conditions
with ``values1=[["c1", "c2"]]`` in ``std_makedesign`` to pool their trials.
Separate cells stay separate. An ITC of 1 from a cell with one epoch
cannot show consistency across trials. Raw ``std_readdata`` rows stay
separate by dataset. Recompute older caches with ``recompute="on"``
to store trial counts and ITC phase.

When a cluster plot pools datasets or selects trials within a dataset,
a missing ITC value in any contributing trial leaves that frequency and
time bin missing. ERSP is pooled in linear power, weighted by trial count.
The plot then applies the baseline and the scale to the pooled cell, so every
``scale``, ``basenorm`` and ``trialbase`` setting works. Designs that select
trials need ``savetrials="on"``.

To apply the new frequency, padding and time defaults to ERSP and ITC
measures stored by earlier versions, rerun ``std_precomp`` with
``ersp='on', itc='on', recompute='on'``.
Recomputing a measure removes the single trials stored for it. Add
``savetrials='on'`` when a design variable changes within a dataset: the
plots of such a design need the trials and ask for them when they are missing.

A channel call keeps unrequested measures. On omitted channels, only ERP
images are removed, and only when you force their recomputation.
For example, recomputing ERSP on Ch1 keeps its ERP and spectrum, all measures
on Ch2 and the single trials of each measure you kept. Existing channel groups
keep their positions in ``STUDY.changrp``. New channels appear at the end.
Component measures left out of a call stay in the parent cluster.

When you request all channels, readers and plots use only those with the
requested measure. If you name a channel that lacks it, the error identifies
that channel. Channels computed with different options can have different
time or frequency axes. If the axes differ over the requested range, read
the channels separately or recompute them together in one call.

EEGLAB lists only the channels of the latest call in ``STUDY.changrp``.
Forcing it to recompute ERSP or ITC on a subset also replaces the shared
file for these measures. EEGPrep keeps the other channels and their stored
ERSP and ITC.

ERSP and ITC plots (``std_erspplot``, ``std_itcplot``, the channel plot
dialog and the **Test** button) draw each row at its own frequency. When the
frequencies are logarithmically spaced, the frequency axis is logarithmic
and labelled in Hz. The axis runs from the first stored frequency to the
last, so a list written from high to low is drawn with its first frequency
at the bottom. With ``cycles=0`` a logarithmic grid can hold the same
FFT frequency several times. The plot draws it once. Output times are
rounded to samples, as in EEGLAB, so two of them can be equal when the
requested times are one sample apart or less. The plot draws one column
for them and the stored measure keeps both. On epochs too short
for the 3 Hz window, every row but the last holds the lowest FFT frequency,
as in EEGLAB.

By default, channel ERSP and ITC images show the root mean square across
subjects with the sign of the arithmetic mean (zero when the mean is zero).
For the arithmetic mean, pass ``averagemode="ave"`` to the plot function or
save it with ``study = pop_erspparams(study, averagemode="ave")``. When an
image combines channels, it applies the same rule to channels within each
subject first. Component clusters always use the arithmetic mean. The
setting leaves returned data and statistics unchanged.

The default 3 Hz wavelet spans about 1.11 s, more than the 1 s that selects
it. On epochs between these two lengths ``std_precomp`` and the **Test**
button stop with an error that names both lengths. EEGLAB stops there too.
Set a higher lower limit, such as ``erspparams={"freqs": [4, 50]}``, or use
longer epochs. Times requested with ``timesout`` must lie at least half a
wavelet (about 0.56 s at 3 Hz) from each end of the epoch. When none does,
the error gives the interval that can be computed.

Channel and component precomputation open separate dialogs. Select a measure
to edit its parameters. Component precomputation can include all components or
restrict the calculation to those selected for the study.

Next to each parameter box, **...** opens a small dialog for the parameters of
that measure and writes the text back into the box. **Test**, for the power
spectrum and for ERSPs and ITCs, plots the measure for the first dataset over
its first 20 trials (the spectrum of every channel, or the ERSP of the first
channel), so you can check the parameters before the full run. **Ok** keeps the dialog open and says why when EEGPrep cannot do
what is checked: no measure selected, different channel sets with interpolation
off, a spectral method other than ``'fft'``
and ``'psd'``, or ERPs, ERSPs, ITCs or the ``'fft'`` spectrum asked for a
dataset with a single trial. For such a dataset
write ``'specmode', 'psd'`` in the parameter box of the power spectrum.

In the channel plot dialog each row names one channel across subjects. Select
several rows or use **Sel. all** to include every channel. The subject list names
the subjects of the current design. The measure buttons show which cached results
are available.

``pop_chanplot`` reads cached channel and component measures through the same
``std_readdata``/``std_erpplot``/``std_erspplot`` cache contract used by scripts,
so GUI and console plots slice axes and cached channel groups consistently.

Each enabled plot button in the dialog opens a figure right away on top of the
dialog and leaves the dialog open so you can inspect several channels or
measures one after another. **Ok** closes the window and records one
``pop_chanplot`` history line for each plot you opened, while **Cancel** records
no history and leaves open figures on screen.

ERSP units and baselines
------------------------

``std_readdata(..., datatype="ersp")`` and ``std_readersp`` return **linear power**
by default for channels and components. Component preclustering uses the
reader values.
To get decibels without drawing a figure, call
``std_erspplot(STUDY, ALLEEG, channels=["Pz"], noplot="on")``.

The plot averages the selected trials in each design cell. For each
frequency, the default baseline is the mean power at the selected times
before 0 ms. The plot returns ``10 * log10(power / baseline)``. Channels and cases
stay separate. Statistics use the same values as the plot.

With ``subbaseline="on"``, EEGPrep averages each subject's available
cell baselines across both design factors before taking the logarithm.
For example, a subject with two conditions in each of two sessions
shares one baseline across all four cells. A subject in just one cell
keeps that cell's baseline. For components, EEGPrep matches both the
subject and the component number.

Different subjects never share a baseline, also when groups are compared,
and missing observations stay out of the plot.

Set ``erspparams={"baseline": [-500, -100]}`` in ``std_precomp`` to use a
specific interval in milliseconds. With ``baseline`` set to ``np.nan``, the
plot returns ``10 * log10(power)`` without dividing by a baseline.
Neither setting changes the default linear reader output.

With ``basenorm="on"``, the plot returns signed z-scores when baseline
correction is active. It skips the logarithm. By default the plot
standardizes the trial mean. If you also set ``trialbase="on"``,
``std_precomp`` standardizes each trial over its baseline instead.
With ``trialbase="full"``, it standardizes each trial over the full epoch
and the plot standardizes the mean over the selected baseline. Both trial
modes change the reader values to averages of trial z-scores, or averages
of power ratios if ``basenorm="off"``.

With ``trialbase`` set to ``"on"`` or ``"full"``, a ``timerange`` in a reader
or plot, or a ``timewindow`` in ``std_preclust``, is applied before each trial
is normalized. Only the selected times count. If none of them is before 0 ms,
the default baseline is all of them. ``std_precomp`` keeps the trials of these
modes in the cache for this, even with ``savetrials="off"``.

For caches with missing or inconsistent units, rerun ``std_precomp`` with
``ersp="on", recompute="on"`` and your original settings. Older dB caches
cannot be read or used for preclustering until you recompute them.

Channel scalp maps
------------------

All channel scalp maps in a STUDY figure share one color bar with five
evenly spaced ticks. On a symmetric scale, the middle tick marks zero.
The same color represents the same value across conditions and groups.
By default, the scale runs from the lowest to the highest channel value
across all maps, before interpolation.

For example, pass ``topotime=[100, 200]`` to ``std_erpplot`` with the channels
you want to compare. To use the same scale across figures, set
``caxis=[-7, 14]`` in each call. This overrides the measure limits
(``ylim`` for ERPs and spectra, ``ersplim`` for ERSP, or ``itclim`` for ITC).
The limits must be two finite increasing values, or the function stops with an
error. To hide the bar while keeping the shared scale, pass
``topoplotopt={"colorbar": "off"}``.

For ITC scalp maps and time frequency plots, ``std_itcplot`` uses the last
value of ``itclim`` to set both ends of the color scale. For example,
``itclim=[0, 0.5]`` and ``itclim=0.5`` both give a scale from −0.5 to 0.5,
with zero in the middle. To start the scale at zero, use ``caxis=[0, 0.5]``.

ERP images
----------

For epoched data, compute one image per dataset from the console. The ERP
image controls in the window are disabled. With the sample study above, sort
trials by response time and read the image for FPz:

.. code-block:: python

   from eegprep import std_precomp, std_readdata

   STUDY, ALLEEG = std_precomp(
       STUDY, ALLEEG, ["FPz"], erpim="on",
       erpimparams={"nlines": 10, "smoothing": 10, "sorttype": "rt"},
   )
   STUDY, images, times, lines = std_readdata(
       STUDY, datatype="erpim", channels=["FPz"], timerange=[-200, 800]
   )

Each line averages a window of trials. Both the line count (``nlines``)
and window width in trials (``smoothing``) default to 10. Omit ``sorttype``
to keep trial order. Otherwise, trials without a matching event are dropped.
Use ``sortwin`` to restrict events to a time interval in milliseconds and
``sortfield`` to choose a numeric field (default ``"latency"``).
Only ``concatenate="on"`` is supported. Set ``recompute="on"`` on
``std_precomp`` to replace a cached image after changing parameters.
When you set both ``erpim="on"`` and ``recompute="on"``, include every channel
whose image you want to keep. For example, if you first compute images for
Cz and Pz and then recompute only Cz, Pz loses its image but keeps its ERP
and any saved ERP trials.

Component images are recomputed when the selection changes, even with
``recompute="off"``. ``timerange`` cuts an image in time. ``freqrange`` has no
effect on it, so every line is returned.

Each ``changrp`` entry stores ``erpimdata`` by dataset, line and time.
For components, pass ``"components"`` and ``allcomps="on"`` to ``std_precomp``
and read with ``clusters=1`` in place of ``channels``. The parent cluster
adds a component axis after dataset, with NaN for unselected components.
``erpimtimes`` holds milliseconds and ``erpimtrials`` numbers the lines from 1.
``erpimevents`` holds smoothed sort values by dataset and line, or an empty
list for unsorted trials.

Component ERP images use the same activations as the other component
measures: ``icaact`` when the dataset holds it, otherwise the product of
``icaweights``, ``icasphere`` and the data in double precision.
``pop_loadset`` fills ``icaact`` in the precision of the data. For single
precision (``float32``) data, the last digits of that product depend on the
matrix library, in EEGPrep as in EEGLAB. With OpenBLAS they also changed
with the number of threads. On
``eeglab_data_epochs_ica.set`` (10 lines, smoothing over 10 trials, peak
magnitude 18.97), EEGLAB component images differ by up to 5.72e-6 between
MATLAB with Apple Accelerate and MATLAB with Intel MKL. That is 3 single
precision steps at the peak. EEGPrep images stayed within 2.4 to 3.7 steps
of both, and within one step when given the activations EEGLAB computed.

EEGLAB builds images per subject and design cell when reading. These results
are comparable when each subject contributes one dataset per cell, as in
``n400clustedit.study``. Pooling datasets within a cell or splitting a dataset
by trial variables is unsupported. EEGPrep uses 10 when smoothing is omitted
and raises an error when no trials have a sort value. In the tested EEGLAB
version, omitting smoothing can cause a read error and missing sort values
for every trial can silently disable sorting.

Tutorial-scale workflows
------------------------

The current EEGLAB tutorial-wrapper workflows are covered end to end with
deterministic generated signals. This includes grouped ERP statistics and
topographies, component preclustering for an N400-style study, all-channel
time-frequency analysis, scalp movies, and a generated P300 BIDS pipeline from
export/import through filtering, average reference, rank-reduced Picard ICA,
component rejection, epoching, and STUDY plotting. Generated fixtures keep
ordinary CI independent of large tutorial downloads while retaining numerical
assertions at each processing boundary.

Two optional boundaries remain explicit. ``pop_iclabel`` needs the ICLabel
model runtime; callers that already have compatible seven-class probabilities
can use ``pop_icflag`` and ``pop_subcomp`` independently. Dataset-level
DIPFIT fitting runs standalone for the packaged MNI boundary-element model and
for the four-shell ``standardBESA`` model. MRI head-model creation and eLORETA still fail
clearly.

Store reusable plot and statistics choices on the STUDY before plotting:

.. code-block:: python

   from eegprep import pop_erpparams, pop_statparams

   STUDY = pop_erpparams(STUDY, timerange=[-200, 800], plotconditions="together")
   STUDY = pop_statparams(STUDY, condstats="on", method="perm", naccu=2000)

For channel scalp maps, use ``topotime`` in milliseconds for ERP, ``topofreq``
in Hz for spectra, and both for ERSP and ITC. Each limit selects the nearest
sample on its axis. An exact tie selects the first sample. The map averages
both selected samples and all samples between them. For example, on a 128 Hz
grid with a sample at zero, ``topotime=[100, 200]`` includes 14 samples from
101.5625 through 203.125 ms.

A single limit or two limits nearest the same sample select just that sample.
If the first selected index exceeds the second, the range is empty and the
map values are NaN. This rule applies only to scalp maps. The ``timerange``
and ``freqrange`` filters still restrict the data to the requested interval.

Pass ``return_stats=True`` to ``std_erpplot``, ``std_specplot``,
``std_erspplot``, or ``std_itcplot`` to receive ``pgroup``, ``pcond``, and
``pinter`` before the returned figure. These are p-values when ``threshold``
is NaN and numeric significance masks when a finite ``threshold`` is set,
matching EEGLAB's output contract. A sequence of thresholds produces EEGLAB's
graded masks. ``mcorrect="fdr"`` applies
Benjamini-Hochberg correction. Use ``mcorrect="bonferoni"`` for Bonferroni
or ``mcorrect="holms"`` for Holm. Both count undefined tests in the number
of tests (N) in each map. Without a threshold, Bonferroni can return
adjusted p-values above 1.

All four plots return three empty statistics lists when you request several
clusters. With ``singletrials="off"``, they also skip statistics when you
select one subject or specific components. Use ``components="all"`` to
include all components without restricting the selection. For a single
component, ERSP and ITC plots skip statistics even with ``singletrials="on"``.

For Bonferroni and Holm, ``std_stat`` warns if the permutation or bootstrap
count is below ``floor(2 * N / alpha)``, using the smallest threshold.
For example, 71 channels at one time point and a threshold of 0.05 need
at least 2,840 permutations.

The same masks are attached to ``fig.eegprep_plot_metadata["statistics"]`` so
downstream reporting code can inspect exactly what the plot highlighted.

For ``std_erspplot`` and ``std_itcplot``, set ``maskdata="on"`` to show
nonsignificant pixels as zero. Set a finite ``threshold`` and turn on either
``condstats`` or ``groupstats``. With both on, EEGPrep warns and draws the
full images without outlines. Masking leaves the returned data unchanged.
By default, masked panels share symmetric color limits.

In designs with multiple conditions and groups, ``effect="main"`` (the
default) uses one mask for the selected factor across all panels.
``effect="marginal"`` compares conditions within each group or groups
within each condition. The same choice controls the white outlines when
``maskdata="off"``.

When each nonempty cell has only one case, ``std_erspplot`` and ``std_itcplot``
still draw the images, including with ``plotsubjects="on"`` or ``mode="apart"``.
If you request a condition or group comparison, they warn once with
``No statistics possible for single subject STUDY``. If you select one subject
explicitly, for example with ``subject="C01"``, the warning is
``No statistics for single subject/component``.

The images have no significance masks. With ``return_stats=True``, ``pgroup``,
``pcond`` and ``pinter`` are empty lists. The saved statistics settings stay
in effect for later plots.

Use ``savetrials="on"`` when a design factor varies between trials within one
dataset. The measure plots select trials from ``datasetinfo[*]["trialinfo"]``
and aggregate them within each subject before forming condition and group
cells. As for ``specdata``, ``logtrials="on"`` (the default for ``'fft'``) converts
each trial's power to decibels before averaging. With ``logtrials="off"``
(the default for ``'psd'``), EEGPrep averages power before converting it to
decibels. In both cases, ``specdatatrials`` stores linear power (spectral
density for ``'psd'``, squared FFT magnitude for ``'fft'``).

``erpdatatrials`` stores baseline-corrected amplitudes. ``erspdatatrials`` stores
linear power before any baseline. EEGPrep normalizes these trials if ``trialbase``
asks for it, then averages them in each cell before the plot applies the baseline
and the scale. ITC uses circular averaging of the phases in
``itcdatatrials``, stored in radians. These EEGPrep-owned cache fields remain
independent of an EEGLAB installation. A trial-level design without matching
single-trial caches raises an error instructing you to rerun ``std_precomp``
with ``savetrials="on"`` instead of silently grouping dataset averages.

With ``scalp="on"``, ``std_precomp`` stores the original component maps in
``STUDY["cluster"][0]["topodata"]``. You can plot the parent cluster again
or use ``std_readtopo`` to read the original maps for the parent or a child
cluster from the returned ``STUDY`` without repeating ``std_precomp``.

For component clusters, ``std_topoplot`` draws the mean scalp map or the
individual member maps. It aligns their signs in three passes. Each pass
compares the interpolated maps with their current mean and reverses maps
with a negative Pearson correlation. Changing the display radius does not
affect this calculation.

For a single cluster, ``components`` selects members by position, starting
at 1. For example, ``clusters=2, components=[14, 1]`` draws the 14th member
followed by the first, each on its own axis in one figure. Both modes omit
the mean panel for a numeric selection. Sign alignment and all stored maps
still use the full cluster.

Each plotted cluster stores the final signs in ``topopol`` in member order.
A value of +1 keeps the original map and −1 reverses it. Each row of
``topoall`` holds the signed channel values for one member. The cluster
centroid ``topo`` is the mean of these rows at each channel.

Each map has its own color scale, symmetric around zero. The middle color
always means zero. The same color can represent different magnitudes on
different maps, so compare magnitudes only within a map.

In both views of ``std_topoplot``, the title of a full cluster mean shows the
number of distinct dataset indices in the first row of ``sets`` (Ss) and the
number of components (ICs). Two indices for the same subject in that row
count as two Ss.

For channel scalp maps, ``std_erpplot`` shows the design levels and the
requested ``topotime`` in milliseconds. For example, condition A with
``topotime=[100, 200]`` gives ``ERP - A, 100-200ms`` even when the sample
times differ from the requested endpoints. With two factors, the second
factor appears first, as in ``ERP - Controls, A, 100ms``. Selecting
``subject="S1"`` for condition A gives ``S1 ERP, A, 100-200ms``. The title
rounds fractional times for display, for example ``33.3333-66.6667ms``
for ``topotime=[33.33333, 66.66667]``.

The corresponding ``pop_erpimparams``, ``pop_erspparams``, ``pop_specparams``,
and ``pop_dipparams`` functions store settings under ``STUDY["etc"]`` using
EEGLAB field names. Changing an ERP time range, spectrum frequency range, or
ERSP/ITC time-frequency range invalidates the affected cached measure fields;
run ``pop_precomp(..., recompute="on")`` before plotting them again.

Use ``std_checkfiles``, ``std_checkdatasession``, ``std_uniformfiles``, and
``std_uniformsetinds`` to audit loaded dataset consistency and cached measure
shapes before saving or plotting group-level results. ``std_savedat`` writes
explicit EEGPrep-owned JSON or MATLAB-compatible measure sidecars when a
workflow needs a durable array file alongside the ``.study`` file.

Select datasets or trials from STUDY metadata:

.. code-block:: python

   from eegprep import std_getindvar, std_maketrialinfo, std_selectdataset

   STUDY, trialinfo = std_maketrialinfo(STUDY, ALLEEG)
   factors, factor_values, subjects, paired = std_getindvar(STUDY)
   dataset_indices, trial_indices = std_selectdataset(
       STUDY,
       ALLEEG,
       "condition",
       ["target"],
   )

These helpers return EEGLAB-facing 1-based dataset and trial indices. Trial
metadata may be stored as row dictionaries or as EEGLAB-loaded columnar
``{"factor": [values...]}`` dictionaries; STUDY selectors normalize both forms
before matching factor levels and numerical ranges. ``std_maketrialinfo`` uses
each epoch's time-locking event, including custom fields such as reaction time,
and later STUDY synchronization preserves those derived rows.

When groups vary, ``std_makedesign(STUDY, ALLEEG, 1, variable1="condition")``
creates a separate cell for each combination of condition and group.
To pool groups within each condition, pass ``variable2="none"`` or
``variable2=""``. If you remove group in the editor, replaying the recorded
command keeps it removed.

The Study design editor edits subjects, design names, and independent
variables. **New** under the variable list opens **Add variable**. A continuous
trial factor such as ``rt`` is stored on ``STUDY.design`` with pairing ``off``.
The dialog keeps that factor's value list empty; ``std_makedesign`` fills the
observed values and keeps the first four variables. If the factor is missing
from STUDY trial metadata, OK also runs ``std_maketrialinfo``. **List factors**
shows the first-level and second-level text for the selected design, and the
resave box writes the STUDY when it already has a file name. Cancel leaves the
STUDY unchanged.

Use ``std_substudy`` or
``std_rmdat`` when a workflow needs to remove datasets; EEGPrep remaps STUDY
references and invalidates cached measure arrays after membership changes.
When datasets are deleted from memory through the menu, ``pop_delset``, or
direct ``ALLEEG`` edits, each ``STUDY['datasetinfo']`` row stays with its own
dataset on the next STUDY check or edit. Removing datasets directly from
``ALLEEG`` raises a ``ValueError`` when a remaining dataset cannot be matched
to its row, for example unsaved datasets with the same ``setname``, or a
dataset saved under another path since the STUDY was last checked.

A condition, group, session or run cleared in the STUDY stays empty, even
if you later set it in the loaded dataset. Use ``std_editset`` or the STUDY
dialog to set it in the STUDY.

``std_findsameica`` groups matching ICA decompositions within each subject.
This preserves the subject boundary used by STUDY designs instead of merging
identical test fixtures across subjects.

Precluster and cluster ICA components:

.. code-block:: python

   from eegprep import pop_clust, pop_clustedit, pop_preclust

   STUDY, ALLEEG, com = pop_preclust(
       STUDY,
       ALLEEG,
       preproc=[{"measure": "scalp", "npca": 3, "norm": 1, "weight": 1}],
       return_com=True,
   )
   STUDY, com = pop_clust(STUDY, ALLEEG, clus_num=4, random_state=0, return_com=True)
   STUDY, com, fig = pop_clustedit(STUDY, ALLEEG, action="plot", return_com=True)

Finite ``outliers`` values in ``pop_clust`` use the EEGLAB-compatible
``robust_kmeans`` path and record ``["robust_kmeans", clus_num]`` in each
created cluster's algorithm provenance. Infinite ``outliers`` keeps the plain
k-means path. In both cases command history remains pasteable in
``eegprep-console``.

``algorithm="kmeanscluster"`` numbers ``Cls k`` from the ``k``-th
preclustering row. ``algorithm="kmeans"`` numbers ``Cls k`` from centroid
``k`` of the lowest-SSE seeded start. The same ``random_state`` reproduces
the ``kmeans`` numbering.

DIPFIT Source Localization
==========================

EEGPrep includes standalone DIPFIT workflows for ICA component source
localization. The default head model is the packaged MNI boundary-element
volume. ``standardBESA`` uses the four-shell BESA leadfield. A custom
head-model file is read as a boundary-element volume when it contains
``bnd``, ``mat``, and ``cond`` with type dipoli, bemcp, or openmeeg.
Configure DIPFIT metadata first, then run a coarse grid search, nonlinear
refinement, and dipole plotting:

.. code-block:: python

   from eegprep.plugins.dipfit.pop_dipfit_settings import pop_dipfit_settings
   from eegprep.plugins.dipfit.pop_dipfit_gridsearch import pop_dipfit_gridsearch
   from eegprep.plugins.dipfit.pop_dipfit_nonlinear import pop_dipfit_nonlinear
   from eegprep.plugins.dipfit.pop_dipplot import pop_dipplot

   EEG, com = pop_dipfit_settings(EEG, model="standardBESA", return_com=True)
   EEG, com = pop_dipfit_gridsearch(
       EEG,
       [1],
       [-40, -20, 0, 20, 40],
       [-40, -20, 0, 20, 40],
       [20, 40, 60],
       40,
       return_com=True,
   )
   EEG, com = pop_dipfit_nonlinear(EEG, component=1, return_com=True)
   figures, com = pop_dipplot(EEG, [1], summary="on", projlines="on", return_com=True)

The selected head model produces an average-referenced leadfield. ``standardBESA``
uses the four-shell BESA model. Fitting stores
``posxyz``, ``momxyz``, ``rv``, ``diffmap``, ``sourcepot``, and ``datapot`` in
``EEG.dipfit.model``. Command history stays replayable from
``eegprep-console``. ``pop_multifit`` chains the DIPFIT 24 by 24 by 12 grid
search, nonlinear fitting, RV rejection, optional outside-head removal, and
optional dipole plotting. MNI boundary-element settings do not use that
four-shell model.

The deprecated EEGLAB aliases ``pop_dipfit_batch`` and ``pop_dipfit_manual``
remain available for script compatibility.

``pop_leadfield`` computes leadfields for explicit source points provided as
an ``Nx3`` array, ``{"pos": ...}`` dictionary, or simple file with source
positions. ``standardBEM`` uses the packaged dipoli model and ``standardBESA``
uses the four-shell BESA model. MRI-derived BEM headmodel creation, AFNI atlas
clipping, and LORETA source analysis remain explicit backend limits and fail
clearly rather than producing placeholder source-localization outputs.

Session Synchronization
=======================

The GUI and ``eegprep-console`` share ``STUDY`` and ``CURRENTSTUDY`` through
``EEGPrepSession``. Creating or loading a STUDY from the GUI sets
``CURRENTSTUDY`` to ``1``, and the Datasets menu checks **Select the study
set**. Retrieving a dataset from the Datasets menu returns ``CURRENTSTUDY`` to
``0`` and records that transition in history; **Select the study set** switches
back to the STUDY.

While the STUDY is selected, every STUDY dataset is selected too: ``EEG`` holds
all of them and ``CURRENTSET`` lists all their indices. Creating, loading, or
importing a STUDY selects them, and so does **Datasets > Select the study
set**. Processing menus such as **Tools > Change sampling rate** then apply to
every dataset, as in EEGLAB.

Integration Notes
=================

Component ERP, spectrum, ERSP, and ITC arrays are cached on the parent
``STUDY.cluster[0]`` entry. Preclustering reads those cached component arrays
and can also build scalp-map features directly from loaded ICA maps. MATLAB
parity checks focus on deterministic metadata and cluster structure; exact
numeric clustering labels can differ because EEGPrep uses deterministic
in-package k-means helpers rather than MATLAB's Statistics Toolbox.

PAC, LIMO Design, And Neighbors
===============================

EEGPrep includes a standalone PAC backend for practical channel workflows.
Use ``pac`` for epoched phase-amplitude coupling grids and ``pac_cont`` for
continuous sliding-window PAC. At the STUDY level, ``std_pac`` computes
EEGPrep-owned ``pacdata``, ``pactimes``, and ``pacfreqs`` caches on
``STUDY.changrp``. ``std_readpac`` slices those caches and ``std_pacplot``
plots their magnitude using the same cache-reading contract as the other
STUDY measure plots.

On a STUDY, ``std_pac`` matches amplitude and phase channels across datasets
by label. Numeric channel selections start at 1 in the merged montage from
``eeg_mergelocs``. If a selected channel is missing from any dataset, or if a
dataset repeats a channel label, ``std_pac`` raises an error naming the
channel and datasets. Run ``std_interp`` first or choose channels shared by
all datasets. EEGLAB ``std_pac`` warns when a channel label is missing, while
EEGPrep stops before writing to the STUDY.

For ``pac`` and ``std_pac``, the amplitude and phase time grids must share
at least 10 points if they differ after applying ``subwin``. Identical grids
can be shorter. To request a common grid, pass times in milliseconds that
both wavelets can use, for example ``timesout=[8, 16, 24, 32, 40]``.
A later ``timerange`` selection can contain fewer than 10 points.

A second ``std_pac`` call reuses the stored PAC of a channel only when it was
computed from the same datasets in the same order. After you remove, replace,
or reorder datasets, it computes the PAC again and drops the old PAC of the
other channels. ``std_readpac`` and ``std_pacplot`` raise an error for a stored
PAC from other datasets until you run ``std_pac`` again. A dataset changed in
memory under the same set name, file, subject, and design values looks the
same, so use ``recompute='on'`` in that case.

The stored PAC is also reused only for the same options, phase channels, and
time and frequency ranges. A change of any of them computes the PAC of the
requested channels again, and the other channels keep their own PAC.
``std_readpac`` and ``std_pacplot`` refuse to read together channels computed
with different options, while each channel can still be read on its own. A PAC
stored before this check is computed once more. Run ``std_pac`` again on a
STUDY saved earlier with PAC from differing montages, because ``std_readpac``
returns the old rows until ``std_pac`` updates them. EEGLAB reuses its PAC
file whatever the options and prints a message.

For surrogate tests, ``pac_cont`` and ``stat_surrogate_pvals`` count the observed
statistic as one draw. Each tail has probability ``(count + 1) / (n + 1)``,
where ``n`` is the number of surrogates and ``count`` includes near ties.
This rule also applies to pointwise permutation and bootstrap tests in
``statcond`` and ``std_stat``. The smallest two sided p value is
``2 / (n + 1)``, so use enough draws to reach the corrected threshold when
testing many hypotheses. ``bootstat`` keeps exact proportions.

EEGPrep provides a standalone LIMO-compatible path from design preparation to
core hierarchical statistics. ``std_limodesign`` builds categorical and
continuous matrices from ``pop_listfactors`` output and trial metadata,
including interaction and split-regressor descriptions. ``pop_limo`` uses the
active STUDY design to fit mass-univariate OLS, LIMO PCOut-weighted WLS, or
Tukey-bisquare IRLS models to epoched channel or component data. The
returned model dictionaries contain betas, fitted values, residuals, R²,
residual variance, standard errors, t statistics, p values, robust weights,
and their exact design matrix.

Pass ``outputdir`` to ``pop_limo`` to write versioned ``.npz`` model files.
These files never require pickle and can be reopened with
``std_readfilelimo``. ``std_limoresults`` and ``pop_limoresults`` compute and
store first-level contrasts, one-sample, paired and Welch two-sample tests,
mass-univariate regression, one-way ANOVA, ANCOVA, repeated-measures ANOVA,
and mean or inverse-variance-weighted summaries. Group statistics always use
the first axis as subjects; first-level parameter selection remains 1-based at
the EEGLAB-facing boundary.

``std_prepare_neighbors`` creates a distance-based FieldTrip-like neighbor
list and a LIMO-compatible channel adjacency matrix from loaded channel
locations. ``std_interp`` interpolates requested missing channels across
STUDY datasets using EEGPrep's existing channel interpolation backend.

Plotting localized cluster dipoles
==================================

``std_dipplot`` visualizes DIPFIT models that are already stored in each
dataset's ``EEG["dipfit"]["model"]`` field. Cluster membership is read from
``STUDY["cluster"]`` using EEGLAB-facing 1-based dataset and component
indices. The function returns the exact selected models and computed cluster
centroids alongside the figures, so positions, moments, and residual variance
remain inspectable outside the plot.

Use ``mode="joined"`` to draw selected cluster members and centroids together,
or ``mode="centroid"`` to draw only cluster centroids. The standard
``apart``, ``together``, ``multicolor``, and ``comps`` layouts are also
available. ``comps`` selects 1-based positions within the cluster membership
list, consistent with the EEGLAB ``std_plotcompdip`` convention. Set
``plot=False`` to prepare and validate the same numerical plot inputs without
creating figures.

Limitations
===========

Use ``pop_limo`` for epoched time-domain data (``measure="daterp"`` or its
alias ``"erp"``). Spectral and time-frequency measures are unsupported.
For independent groups, both ``"one-way anova"`` and ``"n-ways anova"`` test
a single factor. Repeated measures ANOVA expects subjects by conditions
for one within-subject factor. Neither multiple between-subject factors
nor factorial repeated measures designs are supported.

``std_readfilelimo`` reads EEGPrep ``.npz`` files. Use external tools for
MATLAB LIMO ``.mat`` interchange, bootstrap inference, TFCE, LIMO plots and
interactive dialogs. EEGPrep does not implement the external ``limo_*``
toolbox functions.

WLS follows LIMO's PCOut residual projection and uses one robust
observation weight across the fitted channel/time grid. IRLS uses feature-wise
Tukey-bisquare weights.

``std_dipplot`` does not compute dipole models: localize components first with
the EEGPrep DIPFIT workflow. The broader FieldTrip-dependent
``std_dipoleclusters`` source workflow remains an explicit backend boundary.

See the :ref:`interactive_console` guide for mixed GUI plus console usage and
the :ref:`gui_help_menus` guide for menu inventory behavior.

In the simple ERP STUDY wizard, prepare one dataset per subject and condition
before entering the subject and condition counts.


The cluster editor supports creating and naming a cluster, renaming a selected
child, and moving selected components to another cluster. Choose the action
and click **Ok** to enter its options. With localized components, the dipole
buttons plot the selected clusters or components.
