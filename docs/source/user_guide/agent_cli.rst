.. _agent_cli:

==========================
Agent-Friendly EEGPrep CLI
==========================

EEGPrep includes a headless ``eegprep`` command for agents, batch jobs, and
reproducible preprocessing pipelines. It complements the human-facing
``eegprep-gui`` and ``eegprep-console`` entry points; it does not replace the
shared GUI plus console workspace.

To get started, point your AI agent at this page or at the EEGPrep repository.
The documentation, bundled CLI skill, and repository ``AGENTS.md`` file provide
the context agents need to use EEGPrep commands safely and reproducibly.

The CLI is organized around researcher workflows rather than internal modules:
inspect, validate, filter, rereference, resample, epoch, ICA, QC, reports,
pipelines, BIDS, and EEGLAB migration helpers.

For EEG Researchers Working With Agents
=======================================

Start agents from EEGPrep's machine-readable CLI instead of asking them to guess
Python calls from prose documentation. A practical workflow is:

* use ``eegprep skills get eegprep-cli`` to give the agent version-matched
  EEGPrep CLI rules and examples;
* use ``eegprep inspect`` and ``eegprep validate`` before changing data;
* use ``eegprep pipeline plan`` or ``--dry-run`` before expensive processing;
* use ``--json`` and manifests so the agent can make decisions from structured
  results and provenance;
* review generated HTML reports and QC summaries before accepting changes.

When an agent is working inside the EEGPrep source repository rather than on
your research data, use the project skills under ``.agents/skills/``:
``eegprep-extension-development`` for creating extensions,
``eegprep-feature-development`` for contributing EEGPrep features, and
``eeglab-gui-visual-parity`` for GUI parity work.

Agent Contract
==============

Use these rules when automating EEGPrep:

* Use ``--json`` for machine-readable output.
* Treat stdout as the result stream. Progress, warnings, and logs go to stderr.
* Use stable error codes for recovery, such as ``INPUT_FILE_NOT_FOUND``,
  ``OUTPUT_EXISTS``, ``CONFIG_SCHEMA_ERROR``, ``ICA_NOT_FOUND``, and
  ``BIDS_VALIDATION_FAILED``.
* Prefer non-destructive outputs. Commands require ``--output`` unless
  ``--overwrite`` is explicit.
* Inspect plans and schemas before running expensive or mutating workflows.
* Read manifest files for provenance after commands that write artifacts.

The root help includes an agent start section:

.. code-block:: bash

   eegprep --help
   eegprep skills get eegprep-cli

Discovery Commands
==================

.. code-block:: bash

   eegprep capabilities --json
   eegprep schema command filter --json
   eegprep schema pipeline --json
   eegprep examples pipeline --json
   eegprep skills list --json
   eegprep skills get eegprep-cli

These commands let agents discover supported operations and version-matched
usage guidance without scraping docs.

Dataset Inspection And Validation
=================================

.. code-block:: bash

   eegprep inspect dataset sample_data/eeglab_data.set --json
   eegprep inspect events sample_data/eeglab_data.set --json
   eegprep inspect channels sample_data/eeglab_data.set --json
   eegprep inspect ica sample_data/eeglab_data.set --json
   eegprep validate sample_data/eeglab_data.set --json

Transform Commands
==================

Transform commands load an EEGLAB ``.set`` dataset, call the existing EEGPrep
``pop_*`` implementation, save an output dataset, and write a manifest.

.. code-block:: bash

   eegprep resample input.set --freq 128 --output resampled.set --json
   eegprep rereference input.set --method average --output reref.set --json
   eegprep filter input.set --highpass 1 --lowpass 40 --output filtered.set --json
   eegprep epoch input.set --event-type target --tmin -0.2 --tmax 0.8 --output epochs.set --json
   eegprep ica input.set --method runica --maxsteps 64 --output ica.set --json

Pipeline Configs
================

Use YAML pipelines for multi-step preprocessing because they can be validated,
planned, reviewed, and rerun. Save pipeline files as UTF-8.

.. code-block:: yaml

   schema_version: eegprep.pipeline.v1
   input:
     path: sub-01.set
     format: eeglab
   output:
     directory: derivatives/eegprep/sub-01
     overwrite: false
   steps:
     - name: filter
       highpass: 1
       lowpass: 40
     - name: rereference
       method: average
     - name: resample
       freq: 128
     - name: qc
     - name: report
       format: html

.. code-block:: bash

   eegprep pipeline validate preprocess.yaml --json
   eegprep pipeline plan preprocess.yaml --json
   eegprep pipeline run preprocess.yaml --dry-run --json
   eegprep pipeline run preprocess.yaml --json
   eegprep batch run sub-01.set sub-02.set --pipeline preprocess.yaml --output-dir derivatives/eegprep --json

``eegprep batch run`` fills in ``input.path`` for each input file, and sets
``output.directory`` when ``--output-dir`` is given. If an ``input`` or
``output`` section is present in the pipeline file, it must be a YAML mapping
or the command stops with ``CONFIG_SCHEMA_ERROR``.

Pipeline transform steps use the same defaults as the matching direct CLI
commands. In particular, ``clean`` defaults to ASR burst correction with
``burst_criterion: 20`` and leaves flatline, channel, line-noise, window, and
high-pass cleaning criteria off unless the YAML config sets them explicitly.
Set ``burst_rejection`` to ``true`` or ``'on'`` to reject bursts, or to ``false``,
``'off'`` or ``null`` to repair them. ``pipeline validate`` rejects other values.
Set ``highpass`` as a two-value transition band, for example
``highpass: [0.25, 0.75]``.

For ``minphase``, ``usefftfilt``, ``keep_ref`` (or ``keepref``), ``refica``,
``deterministic``, ``reorder``, and ``output.overwrite``, use ``true``, ``false``,
``'on'``, ``'off'`` (any case), or ``null`` to use the default. The default is
on for ``refica``, ``deterministic``, and ``reorder`` and off for the others.
``refica`` also accepts ``'backwardcomp'`` and ``'remove'``.
``eegprep batch run`` reads ``output.overwrite`` in the same way, and
``--overwrite`` switches it on for every input.

Manifest Portability And Migration
==================================

The ``eegprep.manifest.v2`` schema stores the ``path`` fields in
``input_files`` and ``output_files`` relative to the manifest file whenever the
file lives inside the manifest's directory. Stored relative paths always use
forward slashes. Runtime manifests created by ``build_manifest()`` use absolute
paths, and ``read_manifest()`` restores v2 relative paths to absolute paths for
the current machine.

Outputs written next to the manifest, the default for every EEGPrep writer,
therefore stay valid when the output folder is copied elsewhere. Files outside
that folder, typically the raw inputs or a path on another Windows drive, are
recorded as absolute paths: they remain valid on the machine that produced the
manifest but are not portable.

Version 1 and unknown schema versions keep their original path strings when
read or written; EEGPrep cannot infer what their relative paths were relative
to. Consumers that need resolved v2 paths should use ``read_manifest()``
instead of loading the JSON directly. Path serialization does not alter or
verify the recorded SHA-256 values.

QC And Reports
==============

.. code-block:: bash

   eegprep qc input.set --json
   eegprep qc report input.set --html qc.html --manifest qc.manifest.json --json
   eegprep report input.set --output report.html --manifest report.manifest.json --json

QC results include stable recommendation codes that an agent can reason over.
HTML reports are for human review; the paired JSON and manifests are for
automation.

BIDS And Migration
==================

.. code-block:: bash

   eegprep bids validate bids_root --json
   eegprep bids import bids_root --subject 01 --task rest --output sub-01.set --json
   eegprep bids export clean.set --bids-root bids_out --subject 01 --task rest --json
   eegprep migrate history old_pipeline.set --json
   eegprep migrate compare matlab_output.set eegprep_output.set --json
   eegprep migrate convert-script old_pipeline.m --output preprocess.yaml --json

``migrate convert-script`` reads the input path from literal text in
``pop_loadset`` calls, so if the filename is a variable, replace
``input.set`` in the YAML file with the actual path.

Migration helpers can inspect EEGLAB command histories and compare datasets
without making normal EEGPrep CLI usage depend on MATLAB or an EEGLAB checkout.
Script conversion is intentionally best-effort and reports unsupported commands
instead of silently inventing behavior.
Save the script as UTF-8 first, or the command reports
``UNSUPPORTED_FORMAT`` with the path of the script.
