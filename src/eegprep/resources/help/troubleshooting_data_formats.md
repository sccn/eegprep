# TROUBLESHOOTING_DATA_FORMATS - Troubleshooting data formats

EEGPrep can import EEGLAB `.set` files, MATLAB arrays, text/NumPy arrays,
EDF/BDF/GDF files, BrainVision headers, EGI MFF folders, Neuroscan CNT/EEG
files, and BIDS EEG datasets when the required Python dependencies are
installed.

If import fails:

- Confirm the file extension matches the selected menu action.
- Use `pop_loadset` for EEGLAB `.set` files.
- Use `pop_importdata` for numeric arrays and text/NumPy/MATLAB array files.
- Use File > Import data > Using the MNE-IO interface (`pop_mneio`) for
  continuous recordings supported by MNE, including EDF, BDF, GDF, and FIF.
- Under File > Import data > Using EEGPrep functions and plugins, choose the
  BrainVision Recorder header (`pop_loadbv`) or Analyzer MATLAB export
  (`pop_loadbva`), Neuroscan CNT (`pop_loadcnt`) or EEG (`pop_loadeeg`),
  or EGI Simple Binary RAW (`pop_readegi`).
- For an MFF folder, choose File > Import data > Using EEGPrep functions and
  plugins > Import Magstim/EGI .mff file.
- Use `pop_importbids` for BIDS folders or supported BIDS EEG files.
- Check that MNE is installed in the environment used to launch EEGPrep.
  `pop_biosig` reads EDF, BDF, and GDF, including BIDS EDF and BDF files.
  pyEDFlib is used when writing EDF or BDF.

See also: POP_LOADSET, POP_IMPORTDATA, POP_LOADBV, POP_BIOSIG, POP_IMPORTBIDS
