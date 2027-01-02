.. _interactive_console:

===================
Interactive Console
===================

EEGPrep can run the main GUI and a Python console against one shared session.
This is the recommended workflow when you want to move back and forth between
menu-driven actions and Python commands.

Launch it with:

.. code-block:: bash

   uv run eegprep-console

EEGPrep uses IPython for this console because it provides a mature Qt input
hook, tab completion, command history, and rich interactive inspection. If
IPython is not installed, the command fails with an install hint instead of
falling back to a different console.

As you type, the console shows a grey suggestion from your command history,
for example ``eeglab('redraw')`` after typing ``eeglab(``. Press Tab (or the
Right arrow) to accept it. When no suggestion is shown, Tab opens the normal
completion menu.

The console uses Qt file dialogs by default. To use the native file picker
for **File > Load existing dataset** and other file actions, launch:

.. code-block:: bash

   uv run eegprep-console --native-file-dialogs

On macOS, the native picker opens as a sheet attached to the window that
requested it. This setting works with either menu bar layout.

Enter ``eeglab('redraw')`` at the console prompt to bring the main window
to the foreground. If you closed or minimized it, the command restores it.
Your loaded datasets, current selection, menu layout, and file dialog settings
stay with the window.

To import an array, enter ``aa = np.zeros((10, 1000))`` at the console prompt.
Open **File > Import data > From ASCII/float file or array**, enter ``aa``
in **Data file/array**, and press **Ok**. This creates a dataset with ten
channels and 1000 samples. You can also enter ``np.zeros((10, 1000))``
directly in the field. Both **Auto detect** and **Python array** accept these
inputs. Auto detect gives an existing file of the same name priority.
History retains the expression, so a named array must still exist to replay it.
**File > Import event info > From array or ASCII file** resolves console event
arrays, event literals, and NumPy constructors in the same way.

The console starts with familiar workspace names already defined:

.. code-block:: python

   EEG
   ALLEEG
   CURRENTSET
   ALLCOM
   LASTCOM
   STUDY
   CURRENTSTUDY

Actions taken in the GUI update these names in the console. Commands run in the
console update the same GUI session.

For the full mixed workflow and implementation model, see
:ref:`gui_console_session`.

Sample Data Walkthrough
=======================

From a source checkout, ``uv run eegprep-console cont`` opens the continuous
sample recording and ``uv run eegprep-console epoch`` opens the epoched sample
with ICA, as ``eeglab cont`` and ``eeglab epoch`` do in EEGLAB. The GUI and
console start with dataset 1 selected. Add ``--full`` to also show the legacy
and advanced menu items.

The two recordings live in the ``sample_data`` folder of the repository. They
are not part of the ``pip install eegprep`` wheel, which keeps the download
small. ``pip install "eegprep[full]"`` installs them as the separate
``eegprep-sample-data`` package, and ``pip install eegprep-sample-data``
installs them alone, so ``eegprep-console cont`` and ``eegprep-console epoch``
work from an installed EEGPrep too. The console looks in the source checkout
first, then in that package. When neither has them, the console starts
without a dataset and prints how to get them.

At the console prompt, ``eeglab('cont')`` and ``eeglab('epoch')`` start over
with a sample recording. They clear every loaded dataset and any STUDY, load
the recording as dataset 1, and show it in the open main window.

You can also start the console without an argument and load the tutorial
dataset from the GUI with ``File > Load existing dataset``. Select
``sample_data/eeglab_data.set``. Then inspect the shared state:

.. code-block:: python

   EEG["setname"]
   EEG["data"].shape
   CURRENTSET
   LASTCOM

Now run a preprocessing step from the console:

.. code-block:: python

   pop_resample(EEG, 64)

The current dataset is stored back into the session, the GUI refreshes, and the
returned command is appended to ``ALLCOM``. The console-local ``eegprep`` object
wraps ``pop_*`` functions the same way, so this also updates the shared session:

.. code-block:: python

   eegprep.pop_reref(EEG, [])

Assignment-style calls also work:

.. code-block:: python

   EEG, LASTCOM = pop_reref(EEG, [])

This console behavior is specific to ``eegprep-console``. Normal Python imports
keep standard Python semantics, where returned values must be assigned manually.

Browser ICLabel
===============

When the console is hosted inside a Pyodide/Emscripten browser runtime, ICLabel
uses the asynchronous Open Neural Network Exchange (ONNX) Runtime Web path. Run it with ``await`` so the
result is committed to the same GUI/console session:

.. code-block:: python

   EEG = await pop_iclabel_async(EEG, "default")

The browser-specific synchronous calls ``pop_iclabel`` and ``iclabel`` fail
fast with an instruction to use their async counterparts. A browser host must
set ``globalThis.eegprep_iclabel_web`` to the ONNX Runtime Web bridge (see
:doc:`plugins` for its ``run(...)`` contract); placing Pyodide in a Web Worker is
recommended for UI responsiveness. The async history command is recorded in
``ALLCOM`` with ``await`` and can be replayed with:

.. code-block:: python

   await eegh(1)

For an entry that has a top-level ``await``, ``eegh(n)`` returns an awaitable instead of running it,
so always replay such entries with ``await eegh(n)``.
Like EEGLAB's ``eegh``, EEGPrep records a command only once when it is identical to the most recent history entry,
so running ``EEG = await pop_iclabel_async(EEG, 'default');`` twice in a row, or replaying it with ``eegh(1)``, adds a single entry.
``ALLCOM`` keeps the awaitable form for ``await eegh(n)``,
but the dataset's own history records ``EEG = pop_iclabel(EEG, 'default');``,
so a ``.set`` file saved from the browser replays in MATLAB EEGLAB, which has no ``await``.

The result is stored only if the selected datasets are unchanged when classification finishes.
If you select another dataset while it runs,
or edit the data, events, channel locations, or any other field of a selected dataset from the console or the GUI,
``pop_iclabel_async`` raises ``RuntimeError``, keeps your edit, and discards the result;
run it again on the current dataset.
Recording history, a change of the ``saved`` flag, refreshing the GUI, and edits to unselected datasets do not discard it.
When two ``pop_iclabel_async`` calls overlap, the first to finish stores its result and the other is discarded.

The check covers the console's ``pop_iclabel_async`` and ``eegprep.pop_iclabel_async``, which store their result.
``iclabel_async`` only returns a classified copy and stores nothing, so it is not checked.
A function imported from its defining module, as in ``from eegprep.plugins.ICLabel.pop_iclabel import pop_iclabel_async``, is the plain function:
assigning its result to ``EEG`` stores it like any other assignment, without the check.

Channel Locations and Reference
===============================

Open ``Edit > Channel locations`` to read a location file, look up labels in a
montage, plot the channels, or edit coordinates and reference metadata. If only
labels are present, the editor offers a packaged montage for lookup. Type a
channel number and press Enter to navigate; Ok applies edits from every visited
channel and records the actions in order. You can inspect the resulting
``EEG["chanlocs"]``, ``EEG["chaninfo"]``, and ``LASTCOM`` in the console.

When you load a text file with ``pop_chanedit(EEG, "load", filename)``,
``EEG["chaninfo"]["filename"]`` records the path you supplied.
``EEG["chaninfo"]["filecontent"]`` holds the nonblank lines.
``pop_saveset`` saves them as a MATLAB character matrix with each row
padded to the width of the longest line. Loading locations resets
``plotrad`` and ``shrink`` to empty arrays and ``nosedir`` to ``+X``.
The ICA channel indices in ``EEG["chaninfo"]["icachansind"]`` start at 1.
The indices in ``EEG["icachansind"]`` start at 0.

Reference labels describe the recording. To change the signal reference, use
``Tools > Re-reference`` or the console:

.. code-block:: python

   pop_reref(EEG, [], exclude=[2, 6])

This excludes channels 2 and 6 from the reference calculation and leaves their
data unchanged. ``pop_reref``, ``pop_interp``, and ``eeg_interp`` take 1-based
channel numbers, as do the corresponding dialog fields and history commands.
NumPy still uses zero-based rows: channel 2 is ``EEG["data"][1]``. Add 1 when
passing NumPy row indices to these APIs. Replaying their history preserves the
same channel numbers.

The channel editor's Insert/Append buttons add non-data locations, such as a
reference electrode, to ``EEG["chaninfo"]["nodatchans"]``. Use data selection to
remove recorded channels. Coordinate fields accept finite numbers or blank;
invalid text names the field and explains how to correct it.

In-place Workspace Edits
========================

The console also synchronizes known in-place method calls rooted directly in
``EEG``, ``ALLEEG``, ``CURRENTSET``, or ``STUDY``. The recognized method names
are ``append``, ``extend``, ``insert``, ``update``, ``pop``, ``clear``,
``remove``, ``fill``, ``sort``, and ``reverse``. Nested targets retain their
workspace root, so these edits refresh the shared session:

.. code-block:: python

   EEG.update({"setname": "cleaned"})
   EEG["data"].fill(0)
   ALLEEG.append(new_eeg)

When an edit removes or reorders datasets in ``ALLEEG``, the current dataset
stays current and ``CURRENTSET`` follows it to its new index. If the current
dataset itself was removed, the nearest remaining dataset is selected.

Detection is intentionally syntax-based. It does not follow aliases or infer
mutations performed by free functions. Assign the result back to a workspace
root when using either pattern:

.. code-block:: python

   data = EEG["data"]
   data.fill(0)
   EEG["data"] = data

History Replay
==============

Use ``LASTCOM`` for the most recent menu or console command and ``ALLCOM`` for
the ordered session history:

.. code-block:: python

   print(LASTCOM)
   for command in ALLCOM[-5:]:
       print(command)

When you move commands into a script, keep the explicit assignment:

.. code-block:: python

   EEG, com = pop_resample(EEG, 64, return_com=True)

GUI Help, STUDY, and Extensions
===============================

Help and admin menu actions use the same shared session. For example, loading
or creating a STUDY from the GUI updates ``STUDY`` and ``CURRENTSTUDY`` in the
console, while retrieving a dataset from the Datasets menu returns
``CURRENTSTUDY`` to ``0``. Dialog Help buttons and Help-menu topics open
packaged EEGPrep Markdown resources; missing help is treated as a packaging
error rather than falling back to the vendored EEGLAB reference tree.

The same session also tracks Extension Manager metadata. Choose
``File > Manage EEGPrep extensions`` in the GUI, then inspect the mirrored
inventory from the console:

.. code-block:: python

   PLUGINLIST = session.PLUGINLIST
   [plugin["plugin"] for plugin in PLUGINLIST]

Headless scripts can use the same public API without opening Qt:

.. code-block:: python

   import eegprep

   session = eegprep.EEGPrepSession()
   plugins = eegprep.plugin_menu(session=session, show=False)
   eegprep.plugin_status("ICLabel", exactmatch=True)

The inventory lists the bundled and the installed plugins. To find and install
the plugins of the plugin server, see :ref:`plugin_manager`.
