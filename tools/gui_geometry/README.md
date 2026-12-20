# Dialog geometry test suite

EEGLAB dialogs drawn from the same geometry and the same list of controls by EEGLAB (MATLAB) and by
EEGPrep (Python), with no data. It checks that EEGPrep's `supergui` and `inputgui` place controls where
MATLAB's do: rows that mix a checkbox and an edit box, edit boxes sized by `supergui`, blank rows, the row
of Help, Cancel and Ok. The checks include the basic FIR, moving-average, Parks–McClellan and Kaiser beta
functions. Their public calls are recorded on the epoched and continuous samples where they take a dataset.

| File | Role |
| --- | --- |
| `cases/<function>.json`, `cases/<function>.<variant>.json` | Geometry, `geomvert` and uicontrol list the EEGLAB pop function passes to `inputgui`, recorded by `matlab/record_geometry.m` on the epoched sample, and on other data for the variants (continuous sample, ICA components, two datasets, an average reference, a CTF head model) |
| `reference/<function>.json` | Pixel position MATLAB R2025b gives every control on Linux, written by `matlab/draw_geometry.m` |
| `matlab/draw_geometry.m` | Draws one case with EEGLAB's `inputgui` and `supergui`; writes the image and the positions |
| `draw_geometry.py` | Draws the same case with EEGPrep's `inputgui`; writes the image and the positions |
| `compare_positions.py` | Differences in pixels between the two drawings: window size, edit box alignment, rows, heights |
| `pair_images.py`, `vision_rules.md` | One image per case with EEGLAB beside EEGPrep, and the rules a vision model checks on it |
| `run_linux.sh` | The whole run on Linux: revisions of both checkouts, both drawings, comparison, pairs |

`tests/test_gui_geometry.py` runs without MATLAB: the port returns the reference positions when given
MATLAB's text extents, each EEGPrep pop function opens the dialog recorded for the same call (rows, column
shares, labels, default values, hidden controls), and on Linux the drawn dialogs have MATLAB's rows and
aligned edit boxes.

From a clean EEGPrep checkout, run
`PYTHONPATH="$PWD/src" tools/gui_geometry/run_linux.sh /path/to/eeglab /path/to/output`.
Use an output directory outside both checkouts. The runner fetches both develop branches,
checks their history and working trees, and checks the imported package before starting MATLAB.
Use the two commits in `revisions.txt` on the first page of the comparison report.

To add a dialog, add its call to the list in `matlab/record_geometry.m`, run it against the EEGLAB
develop branch (`record_geometry(eeglabroot, 'tools/gui_geometry/cases')`, no window opens), run
`run_linux.sh`, copy `<output>/matlab/<function>.json` to `reference/`, and add the same call to
`PUBLIC_CALLS` in the test. A variant needs its line in the recorder and in `PUBLIC_CALLS` only.

The reference positions and the fit of text widths hold for Linux, where MATLAB draws controls in
Helvetica 12 points. The Mac and Windows height factors of `supergui.m` are ported and not yet compared.
