# EEGPrep example plugin

The smallest plugin EEGPrep can load. Copy it to start your own.

A plugin is a normal Python package with three things:

1. `eeglab_plugin.json`, the manifest: the plugin's name and each function it
   adds, with the menu where the function appears.
2. One Markdown help file per function, `help/<function>.md`.
3. One entry point in `pyproject.toml` that names the manifest:

   ```toml
   [project.entry-points."eeglab.plugins"]
   example = "eeglab_plugin_example:eeglab_plugin.json"
   ```

EEGPrep reads the manifest without running the plugin's code. A function is
imported the first time it is used. The version and the required EEGPrep
version come from `pyproject.toml`, so they are written once.
