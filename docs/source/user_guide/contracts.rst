.. _contracts:

=========================
EEG and Session Contracts
=========================

EEGPrep follows EEGLAB's public data model while keeping Python internals
explicit and testable. These are the shared guarantees you can rely on across
functions, whether you are scripting against EEGPrep or extending it. For an
introduction to the field names and shapes themselves, read :ref:`concepts`
first.

EEG Dictionaries
================

Stored EEG dictionaries are normalized through ``eeg_checkset`` or an
``EEGPrepSession`` storage helper before other code relies on shape or type
invariants. If you build a dataset dictionary by hand, pass it through
``eeg_checkset`` before handing it to other functions.

If the dataset reference is still missing or empty after channel checks,
``eeg_checkset`` sets ``EEG["ref"]`` to ``"common"``. This sets the reference
label without changing the samples.

You can supply lists or NumPy arrays for original event and channel records
(``urevent``, ``urchanlocs``), event and epoch descriptions, spectral caches
(``specdata``, ``specicaact``), and ICA channel indices. The checked dataset
stores these sequences as arrays. A multiline description keeps its place as
one entry. Missing ``session`` and ``run`` labels become empty strings in Python
and are saved as MATLAB ``[]``. Text labels such as ``"01"`` keep their spelling.

``icachansind`` contains integer indices from zero through ``nbchan - 1``.
An empty list becomes an empty integer array. Fractional, nonfinite, or
negative values raise a ``ValueError``. An index above ``nbchan - 1`` raises
while the dataset holds ICA weights. After the weights are removed, for
example when re-referencing drops a channel of a partial decomposition, the
old indices may remain and are ignored, as in EEGLAB.

DIPFIT counts channels from one in ``EEG["dipfit"]["chansel"]``, while
``icachansind`` counts from zero. When ``eeg_interp`` reorders a complete
list of uniquely labeled channels, it updates the numeric DIPFIT indices
to keep the same electrodes in the same selection order. When it restores
missing channels, it leaves the DIPFIT indices unchanged.

Each channel's ``urchan`` index points to a record in ``urchanlocs``. Indices
start at zero in Python and one in SET files. When ``urchanlocs`` is empty,
``eeg_checkset`` removes ``urchan`` from every channel. A populated table
preserves the indices, even when the channel order differs.

If ``urchanlocs`` is missing, the first check adds an empty table and keeps
the indices. The next check removes them. A full ``pop_loadset`` load removes
them immediately. Loading metadata only (``loadmode="info"``) or selecting
channels keeps them until the next check.

Channel locations can be normalized independently with
``eeg_checkchanlocs``. It fills the standard location fields, converts
compatible coordinate systems, moves fiducials and ``IGNORE`` entries to
``EEG["chaninfo"]["nodatchans"]``, and normalizes the recorded nose direction
to ``+X`` when the coordinates allow it.

Use ``eeg_getdatact`` to extract channels, ICA activations, component-removed
data, or component backprojections without mutating the dataset. Its selector
arguments are 1-based at the public API boundary, while stored
``icachansind`` values remain 0-based. The default result is always
``(signals, samples, trials)``; ``reshape="2d"`` concatenates trials in
column-major order for EEGLAB-compatible numerical workflows. A missing
``icaact``, an empty ``icaact``, and ``icaact`` set to ``None`` all compute
component activity from ``icaweights``, ``icasphere``, and the channel data.

In ``eeg_getdatact``, omit ``channel`` or pass an empty list to select all
channels. Otherwise, use positive channel numbers. The function returns
each available channel once in ascending order and ignores numbers beyond
the channel count after any interpolation. For example, on five channels,
``channel=[7, 5, 2, 5]`` returns rows 2 and 5, and ``channel=[7]`` returns
zero rows with the original sample and trial dimensions.
With ``interp``, the numbers are positions in the location list, even when
they cover every recorded channel.

``event`` entries keep EEGLAB-facing ``latency`` values and, when available,
``urevent`` pointers back to ``urevent`` entries. ``urevent`` is the
original-event table; functions that create, delete, or reorder events state
whether they preserve, extend, or rebuild it.

ICA fields are cleared or recomputed consistently when the data, channel order,
or channel count changes, so a stale decomposition is never left attached to
data it no longer describes.

Empty Values
------------

Store a MATLAB ``[]`` as an empty NumPy array. Preserve its shape and type
when creating a dataset. Use ``np.empty((0, 0))`` for a new ``[]``. Empty text may be
stored as ``''``. Use NaN only where EEGLAB writes NaN, such as the duration
of a boundary added by ``pop_mergeset`` or the unknown fields filled by
``eeg_addnewevents``.

When reading a SET file, ``pop_loadset`` preserves matrix dimensions, such
as 4-by-0 for ``icaweights``. It loads an empty ``icaact`` in single precision
and returns empty ``icachansind`` and ``epoch`` fields as one-dimensional
integer and object arrays, respectively.

Do not store ``None`` in a dataset. ``eeg_checkset`` does not replace every
``None`` for you. ``None`` remains the usual default of a function argument
that was not given.

An event field must not mix text and numbers. EEGLAB's
``eeg_checkset(EEG, 'eventconsistency')`` first replaces an empty ``type``
with ``'empty'``, or with NaN if all event types are numeric. It sets an
empty ``duration`` to 0. For other fields, such as a condition label, a
single text value causes EEGLAB to convert the remaining values to text,
including ``[]`` to ``''``. A numeric condition field can contain ``[]``.

Some code does not follow these rules yet. ``eeg_mne2eeg`` stores ``None``
in ``X``, ``Y``, and ``Z`` for channels without a position.
``eeg_checkchanlocs`` stores ``None`` in missing numeric channel fields,
such as ``X`` and ``sph_radius``, and in unset ``plotrad`` and ``shrink``.
EEGPrep's ``'eventconsistency'`` check converts mixed values to text only
in ``type`` and leaves a blank type as ``''``.

Test for an empty value with ``is_matlab_empty`` from
``eegprep.functions.miscfunc.matlab_inputs``. It follows MATLAB ``isempty``,
so the number ``0`` is not empty, and it also accepts ``None``. Do not write
``if value:``, which raises an error for an empty array in NumPy 2.2 and
later, or ``value == ''``, which is not ``True`` for an empty array.

Session Selection
=================

``EEGPrepSession.CURRENTSET`` is always a Python ``list[int]`` of EEGLAB-facing
1-based dataset indices. The console presents it in EEGLAB's shape: ``0`` when
the selection is empty, ``n`` for a single dataset, and ``[n, ...]`` for a
multi-dataset selection. Selection order is preserved, and duplicate dataset
indices are invalid.

Read selection state through ``EEGPrepSession.selected_dataset_indices()`` when
you need the current dataset vector, for example in group-level or STUDY code.

History and Menu Inventory
==========================

User-facing ``pop_*`` functions support ``return_com=True`` and return a history
command that converts to valid ``eegprep-console`` input. GUI and console code
appends each successful command once, through ``EEGPrepSession.add_history`` or
a storage helper, so history never double-records an action.

GUI actions that produce a new EEG dataset — resampling, filtering, cleaning,
epoching, selecting data, rereferencing, interpolation, component removal —
commit through ``pop_newset``, so you choose whether to overwrite the current
dataset or keep the result as a new one. Actions that only update metadata,
marks, history, ICA fields, or STUDY state may store directly, matching
EEGLAB's callback behavior.

``eegprep-console`` and the GUI share one session. Progress messages and
warnings are printed as they are produced, and each GUI command is echoed as
replayable Python input when its function returns. ``eegh()`` prints history
newest-first like EEGLAB, one numbered command per line, while ``EEGPrepSession.ALLCOM`` stays chronological
internally.
``eegh(n)`` for a positive ``n`` runs that history entry in the console and
records the same command once. ``disp`` is available there for history
commands that only display a value.
When one command is applied to a multi-dataset selection, each selected EEG
history records it with the ``% multiple datasets command:`` marker used by
EEGLAB, while the session records the command once in ``ALLCOM``.
A command that is one ``LHS = await pop_NAME_async(ARGS);`` statement,
such as ``EEG = await pop_iclabel_async(EEG, 'default');``, stays in that awaitable form in
``ALLCOM`` and ``LASTCOM`` so that ``await eegh(n)`` can replay it,
but each dataset's own ``history`` receives the EEGLAB form, ``EEG = pop_iclabel(EEG, 'default');``,
through ``eeglab_history_command`` in ``eegprep.functions.guifunc.session``.
A saved ``.set`` file carries the dataset history into MATLAB EEGLAB, which has no ``await``.
Any other command, including one that only mentions ``await`` inside a string, is recorded unchanged.

EEGPrep does not emulate EEGLAB's one-dataset-in-memory ``option_storedisk``
behavior. Saved non-current datasets are represented by explicit offloaded disk
handles and rehydrated through the shared storage path via ``eeg_store`` and
``eeg_retrieve``. Unsaved resident datasets stay resident, or fail clearly,
until you save them.

Asynchronous Results
====================

An awaited computation, such as ICLabel in a browser runtime,
can finish after the GUI or the console has changed the session.
Code that stores such a result captures ``token = session.dataset_state_token()`` before awaiting
and calls ``session.require_dataset_state_unchanged(token, function_name)`` before storing.
The second call raises ``RuntimeError`` naming ``function_name`` when the result would overwrite data it was not computed from,
and says whether the dataset selection changed or a selected dataset was modified.
The GUI ICLabel action and the console wrapper for any coroutine ``pop_*`` function follow this contract;
functions that return a result without storing it, such as ``iclabel_async``, need no check.

The token is a ``DatasetStateToken`` holding ``CURRENTSET``
and a BLAKE2b digest of the current ``EEG`` and the selected ``ALLEEG`` entries, each object hashed once.
It compares content, not identity or change notifications,
so it detects edits made through any alias, including in-place NumPy writes.
Capturing a token reads the selected data once, in fixed-size chunks and without copying the arrays;
an awaited call costs two such passes, because ``require_dataset_state_unchanged`` captures a second token to compare.
Dictionaries, lists, tuples, NumPy arrays, and memory-mapped data are hashed by content.
Any other value, such as a SciPy sparse matrix stored in a dataset field, is hashed by its ``repr``,
so an in-place edit that does not change the ``repr`` is not detected:
replace such objects instead of editing them in place.

The digest skips the top-level ``history`` and ``saved`` fields,
because recording a command or marking the dataset saved does not change the data a result was computed from.
Nested fields with those names are hashed, and unselected datasets are ignored.
Setting the ``saved`` flag alone therefore keeps an in-flight result,
but a Save that assigns a new ``filename`` or ``filepath``, such as the first Save of a dataset,
changes hashed fields and discards it.
An edit that is reverted before the check is not reported, because the content is the same again.

The result of an awaited call still holds the dataset history from before the call.
Code that stores it in place of the current datasets calls ``session.carry_current_history(result)`` after the check and before storing,
which copies the current datasets' ``history`` into the result,
so a command recorded in the dataset history while the call ran is not overwritten.
The GUI ICLabel action does this, and so does the console wrapper when the call's first ``EEG`` argument is the session's current ``EEG``.
A console result computed from another dataset is stored as a new dataset and keeps its own history.

Under Emscripten, ``MenuActionDispatcher.dispatch_gui`` returns the ``dispatch_gui_async`` coroutine for ICLabel instead of running it.
The main window schedules it on the running asyncio event loop, and shows a warning when no loop is running.

Standalone Runtime Boundary
===========================

Runtime package code never reads, imports, or shells out to
``src/eegprep/eeglab``; that tree is a development parity reference only. GUI
Help buttons and Help-menu topics resolve to packaged Markdown files under
``src/eegprep/resources/help`` rather than falling back to the vendored EEGLAB
tree or Python docstrings. ``eeg_helphelp`` and ``helpforexe`` are the
exception used by command history and compiled-style help scripts: they read
the function docstring, which takes the place of an EEGLAB ``.m`` help block.

Menu placeholders are machine-readable: each placeholder action carries either a
target epic phase or an explicit exclusion reason for workflows that cannot be
packaged in EEGPrep.

.. note::

   Extending EEGPrep? When you add an implemented GUI-reachable ``pop_*`` or
   ``eeg_*`` action, add its help resource under
   ``src/eegprep/resources/help`` and extend the menu and help-resource
   inventory tests. See :ref:`development` for the test layout.
