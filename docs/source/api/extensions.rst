.. _api_extensions:

Extension SDK and Registry
==========================

EEGPrep discovers external Python extensions through the
``eegprep.extensions`` entry-point group. An entry point should load a lightweight
``register()`` function, and that function must return an
``eegprep.ExtensionSpec``. The register function may import the SDK, read small
metadata constants, and declare lazy targets, but it should not import heavy
processing, GUI, or machine-learning modules.

Extension specs are declarative. Actions and ``pop_*`` functions use
``LazyImport("package.module", "callable_name")`` so GUI startup and registry
inspection do not import the callable modules. Packaged help and data resources
are checked during validation because missing user-facing resources should be
visible before an extension is activated.

For a file import, ``ExtensionAction`` accepts a ``file_title`` string and
a ``file_patterns`` tuple such as ``("*.csv", "*.CSV")``. The default empty
string and empty tuple give **Import data** and **All files**. For the
Neuroscan 1.9 CNT and EEG manifest targets, EEGPrep supplies the reader's
title and patterns for any fields the manifest omits. These settings affect
only the file picker.

Minimal extension entry point
=============================

.. code-block:: python

   from eegprep import ExtensionAction, ExtensionSpec, LazyImport

   def register():
       return ExtensionSpec(
           name="my_extension",
           display_name="My Extension",
           version="1.0.0",
           api_version="1",
           package_name="eegprep-ext-my-extension",
           actions=(
               ExtensionAction(
                   name="my_extension.run",
                   target=LazyImport("my_extension.actions", "run"),
               ),
           ),
       )

The package advertises the function through standard Python package metadata:

.. code-block:: toml

   [project.entry-points."eegprep.extensions"]
   my_extension = "my_extension.register:register"

Status model
============

``ExtensionRegistry.discover()`` returns deterministic ``ExtensionRecord``
objects. Records remain visible when an extension fails so one broken package
does not crash EEGPrep startup. Status values are ``bundled``, ``installed``,
``curated``, ``disabled``, ``incompatible``, ``failed_import``,
``invalid_spec``, ``missing_dependency``, and ``unknown``.

Bundled EEGPrep plugin ports are exposed as bundled extension records for
inventory purposes. The GUI menu builder, Extension Manager, help lookup, and
``eegprep-console`` all consume the shared runtime registry so bundled and
external extension contributions follow one status and lazy-loading model.

Author Test Harness
===================

``ExtensionTestHarness`` provides reusable assertions for extension authors. It
checks that a spec validates, menus reference declared actions or ``pop_*``
functions, help resources exist, lazy targets load, and callable actions or
``pop_*`` functions return history-aware ``(EEG, com)`` results when tested by
the author.

Extension Manager
=================

``plugin_menu(show=False)`` returns the Extension Manager inventory for scripts
and ``eegprep-console``. The inventory is built from registry records. To find
and install the plugins of the plugin server, see :ref:`plugin_manager`.

Authoring examples
==================

Checked-in authoring packages live under
`examples/extensions <https://github.com/sccn/eegprep/tree/develop/examples/extensions>`__.
Start with the template package there, then compare the focused variants for
signal transforms, file import/export, GUI dialogs, plot/browser callbacks, and
optional dependencies. The same directory includes a developer checklist for
GUI parity, console/history behavior, EEG data semantics, package data,
dependencies, tests, and version compatibility.

API Reference
=============

.. autosummary::
   :toctree: generated/

   eegprep.EXTENSION_COMPATIBILITY_POLICY
   eegprep.EXTENSION_NAMING_PREFIX
   eegprep.EXTENSION_TRUST_MESSAGE
   eegprep.ExtensionSpec
   eegprep.ExtensionRegistry
   eegprep.ExtensionRecord
   eegprep.ExtensionStatus
   eegprep.ExtensionSourceType
   eegprep.ExtensionAction
   eegprep.ExtensionPopFunction
   eegprep.ExtensionMenu
   eegprep.ExtensionDependency
   eegprep.ExtensionResource
   eegprep.ExtensionLoadError
   eegprep.ExtensionValidationResult
   eegprep.ExtensionTestHarness
   eegprep.LazyImport
   eegprep.assert_extension_entry_point_loads
   eegprep.check_extension_compatibility
   eegprep.discover_extensions
   eegprep.extension_version_satisfies
   eegprep.validate_extension_spec

.. automodule:: eegprep.extensions
   :no-index:
   :members:
   :undoc-members:

.. automodule:: eegprep.extension_testing
   :no-index:
   :members:
   :undoc-members:
