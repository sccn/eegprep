.. _plugin_manager:

Installing and Writing Plugins
==============================

A plugin adds functions and menu items to EEGPrep. It is a Python package of its
own, released by its author. EEGPrep lists the plugins of the plugin server in
its plugin manager and installs them for you.

Installing and removing plugins
-------------------------------

Open **File > Manage EEGPrep extensions**. The table lists three kinds of plugins:

- **Bundled** plugins come with EEGPrep (ICLabel, clean_rawdata, DIPFIT and
  others). They have no buttons: they are updated when EEGPrep is updated.
- **Installed** plugins are in this Python environment. **Uninstall** removes one.
  When the server has a newer version, the state is *Update available* and
  **Update** installs it.
- **Not installed** plugins are on the plugin server. **Install** installs one.

The manager cannot be closed while it installs, updates or removes a plugin. It
asks you to wait, and closes as usual once the operation has finished.

When you close the manager, the menus of the plugins you installed appear, and
those of the plugins you removed are gone. The ``eegprep-console`` workspace
follows at the same time: the functions of a new plugin can be typed at once,
and those of a removed plugin are gone.

After an update, EEGPrep uses the new version the next time one of the plugin's
functions is called, without a restart. When the plugin had already been used in
this session, the message also asks you to restart EEGPrep. A restart is the
only way to be sure that nothing still uses the code loaded before.

An install is checked before and after. Before, EEGPrep refuses a plugin that
needs another EEGPrep version, and asks you before it changes packages that are
already installed. After, it checks that the plugin works and removes it again
if it does not. When the failed install was an update, the version you had is
put back instead, from a copy of its files that EEGPrep keeps during the update.
This also works for a version installed from a local file. The restored version
is checked too, and the message says plainly if it could not be put back. When
an install fails, the message gives the cause: no
connection, package not found, a conflict between packages, or a Python
environment that cannot be changed. The full output is saved in a log file
named in the message. Each operation has its own log, which only you can read,
and the password of a private package index is left out of it.

Without a connection the manager still opens. It lists the bundled and the
installed plugins and says that the server cannot be reached.

A plugin belongs to one Python environment. If you use several environments,
install the plugin in each.

Without the window
------------------

A plugin is a normal package, so ``pip`` (or ``uv``) installs it too. EEGPrep
finds it at its next start:

.. code-block:: bash

   pip install eeglab_biopac

When the manager offers **Install** or **Update** for a plugin, its details give
this command with the version of the server, such as
``pip install eeglab_biopac==1.1``. A plugin that needs another EEGPrep
version has no command, as it has no button.

The same operations are available as functions:

.. code-block:: python

   from eegprep.functions.adminfunc.plugin_getweb import plugin_getweb
   from eegprep.functions.adminfunc.plugin_install import plugin_install
   from eegprep.functions.adminfunc.plugin_remove import plugin_remove

   for plugin in plugin_getweb():
       print(plugin["plugin"], plugin["version"], plugin["status"])
   result = plugin_install("eeglab_biopac")
   print(result.message)
   plugin_remove("eeglab_biopac")

Both functions take the package name alone. The version is the second argument
of ``plugin_install``. A name that carries a version or an option, such as
``numpy>=2``, is refused with the reason ``invalid_name`` and nothing is changed.

Using a plugin's functions
--------------------------

The functions of an installed plugin are available from ``eegprep`` itself. The
plugin is imported the first time one of its functions is used:

.. code-block:: python

   import eegprep

   EEG = eegprep.pop_biopac("recording.mat")

They are also in the ``eegprep-console`` workspace, and their commands are
recorded in the history like those of EEGPrep's own functions.

Writing a plugin
----------------

A plugin is a Python package with a manifest file. Copy
``examples/extensions/eeglab_example`` to start. It has three parts.

1. ``eeglab_plugin.json``, the manifest, inside the package. It names the plugin
   and lists each function with the menu where it appears:

   .. code-block:: json

      {
        "manifest_version": 1,
        "name": "biopac",
        "display_name": "BIOPAC",
        "description": "Import BIOPAC AcqKnowledge MATLAB data files.",
        "functions": [
          {
            "name": "pop_biopac",
            "target": "eeglab_biopac.pop_biopac:pop_biopac",
            "menu": ["File", "Import data"],
            "label": "From BIOPAC MATLAB files",
            "kind": "import",
            "file_title": "Choose a BIOPAC MATLAB file",
            "file_patterns": ["*.mat", "*.MAT"]
          }
        ]
      }

   ``target`` is ``module:function`` and the module must be inside the package.
   ``menu`` and ``label`` are optional: a function without them has no menu
   item. ``kind`` is ``process`` (the default: the function takes the current
   dataset), ``import`` (EEGPrep asks for a file to open and stores the result
   as a new dataset, so the datasets already loaded are kept) or ``export``
   (EEGPrep asks where to save).

   Only imports can set the optional fields ``file_title`` and ``file_patterns``.
   Use a nonblank title and a nonempty list of filename patterns. Each pattern
   must be a nonempty string without whitespace, parentheses or semicolons.
   EEGPrep groups the patterns in the order given and keeps **All files**
   available. You can set either field on its own.

   The path ``["File", "Import data"]`` puts the reader in
   File > Import data > Using EEGPrep functions and plugins. A separator
   marks the start of each plugin's group. Readers appear in the order
   listed in the manifest.

2. One help file per function, ``help/<function>.md``, inside the package.

3. An entry point in ``pyproject.toml`` that names the manifest, and a
   dependency on EEGPrep:

   .. code-block:: toml

      [project]
      name = "eeglab_biopac"
      version = "1.1"
      dependencies = ["eegprep>=0.6.0"]

      [project.entry-points."eeglab.plugins"]
      biopac = "eeglab_biopac:eeglab_plugin.json"

      [tool.setuptools.package-data]
      eeglab_biopac = ["eeglab_plugin.json", "help/*.md"]

The version and the required EEGPrep version are read from the package's own
metadata, so they are written once. EEGPrep reads the manifest without running
the plugin's code: a plugin cannot slow down or break the start of EEGPrep.

A function follows the rules of EEGPrep's ``pop_*`` functions: it accepts
``return_com=True`` and then returns ``(EEG, command)``. An import function
takes the file as its first argument, named ``filename``.

By default, name the package and its folder ``eeglab_<name>``, such as
``eeglab_biopac``. This is a convention, not a requirement: EEGPrep finds a
plugin by its manifest and entry point, not by its name, so a plugin may keep a
custom name. A library that is also useful without EEGPrep can keep its own name
and add the manifest and the entry point.

Checking a plugin
-----------------

Install the plugin and run the check EEGPrep itself runs after an install:

.. code-block:: bash

   pip install -e .
   eegprep-check-plugin eeglab_biopac

It verifies that the plugin is found, that its manifest is valid, and that every
function imports and has its help file. It also fails a plugin whose name, or
one of whose functions or menu items, is already used by a plugin bundled with
EEGPrep, because the menus would leave such a plugin out.

Submitting a plugin
-------------------

Publish the package on PyPI, then give its name in the form at
https://sccn.ucsd.edu/eeglab/plugin_uploader/python/upload_form.php. The package
is checked at once, without being installed, and the form tells you what to
correct if it does not pass. It is then installed and checked on Linux, Windows
and macOS, and an administrator reviews it. Once approved, it is in the plugin
manager of every EEGPrep.

A new version needs no submission. Once a day, the catalog reads the latest
version of each plugin on PyPI and publishes it when it passes the same check.
The quick form and the API described on that page remain for a version that
needs release notes or the critical flag, or that cannot wait for the daily
run. A pre-release is never picked up by itself.

The same repository can hold the MATLAB plugin for EEGLAB and the Python plugin
for EEGPrep: the MATLAB files stay at the root and the Python package is a
folder beside them, as in https://github.com/sccn/eeglab_plugin_biopac. The two
then share their test data, and a test can compare their results.
