# pop_fileio

FieldTrip File-IO is unavailable in EEGPrep. Under File > Import data, choose
the reader for your file format. Use `pop_loadbv` or `pop_loadbva` for BrainVision,
`pop_loadcnt` or `pop_loadeeg` for Neuroscan, and `pop_readegi` or `pop_mffimport`
for EGI. Use `pop_loadset` for EEGLAB datasets, `pop_biosig` for EDF, BDF and
GDF recordings, `pop_importdata` for arrays, and `pop_mneio` for continuous
recordings supported by MNE.

For Neuroscan CNT and EEG files, run `pip install eeglab_neuroscanio` or
use File > Manage EEGPrep extensions.
