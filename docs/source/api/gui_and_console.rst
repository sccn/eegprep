.. _api_gui_and_console:

GUI and Console
===============

Qt dialogs, console workspace objects, and the entry points that open the graphical interface.

``listdlg2`` accepts either a sequence of labels or one scalar string. A scalar
string is displayed as one choice, returned selections use EEGLAB-facing
1-based positions, and ``okstring`` and ``cancelstring`` customize the action
labels. ``inputgui(..., mode="plot")`` opens a nonmodal preview and returns the
application, dialog, and tagged widget mapping. ``supergui`` exposes the same
renderer-level construction without showing or executing the dialog. On macOS,
a modal dialog opened from ``eegprep-console`` activates the application and
comes to the front of the terminal, while nonmodal previews and plots leave the
terminal focused. On POSIX systems, ``eegprep-console`` registers its own Qt
input hook with IPython so the terminal pipe notifier switches off after its
first wake up. This keeps the main thread idle and redraws responsive while a
modal dialog opened from a menu runs a nested Qt event loop.

A ``DialogSpec`` with ``layout="supergui"`` is drawn from the parameters EEGLAB's
``supergui`` and ``inputgui`` take, with the same meaning and the same defaults:
``geometry`` (the relative widths of the controls of each row), ``geomvert`` (the
relative height of each row), ``borders``, ``spacing``, ``minwidth``, ``skipline``
and ``addbuttons``. Every control fills the rectangle EEGLAB gives it, the window
takes the width of its longest text and the height of its rows, and controls keep
their share of the window when it is resized. The window has the same height on
macOS, Linux and Windows, the one EEGLAB gives it on Linux: EEGLAB makes its own
windows 1.5 times taller on macOS and 1.08 times taller on Windows, EEGPrep does
not. The width follows the font of the system, so it differs by a few percent
between systems. Copy the geometry and the control
list of the EEGLAB function without adjusting them, and leave ``size`` out.
As in EEGLAB, a button label starts with a capital letter and continues in lower
case, and runs of spaces in a label show as one space.
``tools/gui_geometry`` draws fifteen such dialogs in MATLAB and in Python from the
same geometry and compares them. Dialogs without this setting keep the earlier layout,
which sizes rows by their content.

.. autosummary::
   :toctree: generated/

   eegprep.CallbackSpec
   eegprep.ConsoleDatasetResult
   eegprep.ConsolePopResult
   eegprep.ControlSpec
   eegprep.DialogSpec
   eegprep.EEGPrepConsoleWorkspace
   eegprep.bundled_plugins
   eegprep.eeg_multieegplot
   eegprep.eegplot
   eegprep.errordlg2
   eegprep.finputcheck
   eegprep.format_plugin_menu
   eegprep.gui
   eegprep.inputdlg2
   eegprep.inputgui
   eegprep.listdlg2
   eegprep.plugin_menu
   eegprep.plugin_status
   eegprep.pophelp
   eegprep.questdlg2
   eegprep.select_multiple_datasets
   eegprep.supergui
   eegprep.warndlg2
