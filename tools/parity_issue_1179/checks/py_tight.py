"""Issue 1179, December 17, 2026: steps 4 to 7 of the parity harness in EEGPrep, with the stopping rule of Picard as the only change.

Same calls, same save and reload between steps as run_pipeline_eegprep.py. The step 3 input is EEGPrep's own file
(source "own", the harness condition) or the EEGLAB reference file (source "matlab", identical input on both sides).
A tolerance of 0 runs eeg_picard(EEG) with its defaults (tol 1e-7, 512 iterations): the control.

Usage: python py_tight.py sub-001 own|matlab MAXIT TOL [TOL ...]
"""

import os
import sys
import time

import numpy as np
from eegprep import eeg_checkset_strict_mode, pop_epoch, pop_loadset, pop_rmbase, pop_saveset
from eegprep.functions.popfunc.eeg_interp import eeg_interp
from eegprep.functions.popfunc.eeg_picard import eeg_picard
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.plugins.ICLabel.eeg_icflag import eeg_icflag
from eegprep.plugins.ICLabel.iclabel import iclabel

ROOT = '/mnt/v1/arno/parity_ica/fix1179'
SOURCES = {
    'own': f'{ROOT}/develop/python_eegprep',
    'matlab': '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat',
}
FLAGS = np.array(
    [[np.nan, np.nan], [0.9, 1.0], [0.9, 1.0], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]]
)
sub, source, maxit = sys.argv[1], sys.argv[2], int(sys.argv[3])


def load(path):
    with eeg_checkset_strict_mode(False):
        return pop_loadset(path)


for tol in map(float, sys.argv[4:]):
    out = f'{ROOT}/dec17/tight/python_{source}/tol{tol:g}'
    os.makedirs(out, exist_ok=True)
    path = lambda n: f'{out}/{sub}_run-1_step{n}.set'  # noqa: E731
    EEG = load(f'{SOURCES[source]}/{sub}_run-1_step3.set')
    print(f'RESULT {sub} {source} tol {tol:g} PICARD START', flush=True)
    t0 = time.time()
    EEG = eeg_picard(EEG) if tol == 0 else eeg_picard(EEG, tol=tol, max_iter=maxit)
    print(f'RESULT {sub} {source} tol {tol:g} PICARD END {time.time() - t0:.1f} s', flush=True)
    pop_saveset(EEG, path(4), savemode='twofiles')
    EEG = load(path(4))
    EEG = iclabel(EEG)
    np.save(f'{out}/{sub}_probs.npy', np.asarray(EEG['etc']['ic_classification']['ICLabel']['classifications']))
    EEG = eeg_icflag(EEG, FLAGS)
    reject = [i + 1 for i, v in enumerate(EEG.get('reject', {}).get('gcompreject', [])) if v]
    print(f'RESULT {sub} {source} tol {tol:g} rejected components: {reject}', flush=True)
    if reject:
        EEG = pop_subcomp(EEG, reject)
    pop_saveset(EEG, path(5), savemode='twofiles')
    EEG = load(path(5))
    full = load(f'{SOURCES[source]}/{sub}_run-1_step2.set')
    EEG = eeg_interp(EEG, list(full['chanlocs']))
    pop_saveset(EEG, path(6), savemode='twofiles')
    EEG = load(path(6))
    EEG, _ = pop_epoch(EEG, ['standard', 'oddball', 'oddball_with_reponse'], [-0.5, 1.0])
    EEG = pop_rmbase(EEG, [-500, 0])
    pop_saveset(EEG, path(7), savemode='twofiles')
    print(f'RESULT {sub} {source} tol {tol:g} DONE', flush=True)
