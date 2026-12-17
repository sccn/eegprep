"""Issue 1179, December 17, 2026: each EEGPrep step run alone on the EEGLAB reference input of that step.

Step 5 (ICLabel, flag, component removal) from the reference step 4 file, step 6 (interpolation) from the
reference step 5 file, step 7 (epochs and baseline) from the reference step 6 file. The output is compared
with the reference file of the same step, so a difference comes from that one EEGPrep function, not from
what the earlier steps handed over.

Usage: python swapin.py sub-001 [sub-002 ...]
"""

import os
import sys

import numpy as np
from eegprep import eeg_checkset_strict_mode, pop_epoch, pop_loadset, pop_rmbase, pop_saveset
from eegprep.functions.popfunc.eeg_interp import eeg_interp
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.plugins.ICLabel.eeg_icflag import eeg_icflag
from eegprep.plugins.ICLabel.iclabel import iclabel

REF = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat'
OUT = '/mnt/v1/arno/parity_ica/fix1179/dec17/swapin'
FLAGS = np.array(
    [[np.nan, np.nan], [0.9, 1.0], [0.9, 1.0], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]]
)
os.makedirs(OUT, exist_ok=True)


def load(sub, step):
    with eeg_checkset_strict_mode(False):
        return pop_loadset(f'{REF}/{sub}_run-1_step{step}.set')


for sub in sys.argv[1:]:
    path = lambda n: f'{OUT}/{sub}_run-1_step{n}.set'  # noqa: E731
    EEG = iclabel(load(sub, 4))
    EEG = eeg_icflag(EEG, FLAGS)
    reject = [i + 1 for i, v in enumerate(EEG.get('reject', {}).get('gcompreject', [])) if v]
    if reject:
        EEG = pop_subcomp(EEG, reject)
    pop_saveset(EEG, path(5), savemode='twofiles')
    EEG = eeg_interp(load(sub, 5), list(load(sub, 2)['chanlocs']))
    pop_saveset(EEG, path(6), savemode='twofiles')
    EEG, _ = pop_epoch(load(sub, 6), ['standard', 'oddball', 'oddball_with_reponse'], [-0.5, 1.0])
    EEG = pop_rmbase(EEG, [-500, 0])
    pop_saveset(EEG, path(7), savemode='twofiles')
    print(f'RESULT {sub} rejected {reject} DONE', flush=True)
