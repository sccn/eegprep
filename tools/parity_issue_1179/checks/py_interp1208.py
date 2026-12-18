"""EEGPrep eeg_interp on the step 5 file of the MATLAB reference: the function alone, on the input EEGLAB had.

Usage: python py_interp1208.py OUTROOT SUB [SUB ...]   (PYTHONPATH selects the EEGPrep source)
Writes OUTROOT/SUB/step6.set (two files, float32).
"""

import logging
import os
import sys

from eegprep import eeg_checkset_strict_mode, pop_loadset, pop_saveset
from eegprep.functions.popfunc.eeg_interp import eeg_interp

R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat'
logging.disable(logging.CRITICAL)
for sub in sys.argv[2:]:
    out = f'{sys.argv[1]}/{sub}'
    os.makedirs(out, exist_ok=True)
    with eeg_checkset_strict_mode(False):
        full = pop_loadset(f'{R}/{sub}_run-1_step2.set')
        EEG = pop_loadset(f'{R}/{sub}_run-1_step5.set')
    print(f'RESULT {sub} step 5 loaded as {EEG["data"].dtype}', flush=True)
    EEG = eeg_interp(EEG, list(full['chanlocs']))
    print(f'RESULT {sub} after eeg_interp {EEG["data"].dtype}', flush=True)
    pop_saveset(EEG, f'{out}/step6.set', savemode='twofiles')
    print(f'RESULT {sub} DONE', flush=True)
