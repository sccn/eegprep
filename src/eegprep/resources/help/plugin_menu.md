PLUGIN_MENU - EEGPrep Extension Manager

Use `plugin_menu` to inspect EEGPrep extensions from scripts, the console, or
the GUI Extension Manager.

Examples:

```python
plugins = plugin_menu(show=False)
status, names, pluginstruct = plugin_status("ICLabel", exactmatch=True)
print(format_plugin_menu())
```

In the GUI, the manager also lists the plugins of the plugin server. Select one
and choose **Install**, **Update** or **Uninstall**. Bundled plugins have no
buttons: they are updated with EEGPrep. An install is checked afterwards and a
plugin that does not work is removed again. After a failed update, the version
you had is put back. A failure message gives its cause and names a log file.
The manager stays open until an install, update or removal has finished.
The menus and the console functions of installed and removed plugins follow
when the manager closes. An updated plugin is used at its new version at once. If
the plugin had already been used in this session, the message asks you to restart
EEGPrep, to be sure that nothing still uses the code loaded before. Without a
connection, the installed and bundled plugins are still listed.

From a script, use `plugin_getweb()` for the server's list with the status of
each plugin, and `plugin_install(name)` and `plugin_remove(name)`.

The Extension Manager combines installed extension records from the EEGPrep
extension registry with optional curated catalog metadata. Catalog entries point
to package names, repositories, documentation, maintainers, and capabilities.
They do not contain extension code, zip archives, or automatic installers.

Status meanings:

- `bundled`: shipped with EEGPrep.
- `installed`: discovered from a Python package entry point.
- `curated`: listed in the metadata catalog but not installed.
- `disabled`: installed but disabled by registry configuration.
- `incompatible`: installed but incompatible with the current EEGPrep version or
  extension API version.
- `failed_import`: entry-point discovery failed.
- `invalid_spec`: the extension returned invalid metadata.
- `missing_dependency`: a required dependency is not installed.

The GUI details panel shows description, version, maintainer, package name,
documentation URL, source, capabilities, errors, catalog conflicts, and
copyable install/update commands when catalog metadata is available.

Installing Python packages executes third-party code. Review the package,
maintainer, source repository, and documentation before running any command.
Choose **Install reader** for BioSig or MNE-IO to install its Python packages in
the running environment. For MNE-IO this installs the nine packages of the
`mne-io` extra. The MNE-IO import menu needs only MNE and offers to install MNE
alone when it is missing. When MNE is installed but some of the other packages
are not, the MNE-IO row reads Partly installed and still offers **Install reader**.
For a catalog extension, copy its install or update
command and run it in that environment. BioSig needs libbiosig development files
on Linux and macOS.
