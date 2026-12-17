"""EEGPrep chain of the parity harness with every step saved and reloaded (two files, float32).

Usage: python chain_py.py SUB OUTROOT [--trim N] [--stop STEP] [--memory]
Writes OUTROOT/SUB/step{3,4,5,6,7}.set. PYTHONPATH selects the EEGPrep source.
With --memory every step is still saved, but the chain goes on with the dataset kept in memory.
"""

import argparse
import copy
import logging
import os

import numpy as np
from eegprep import clean_artifacts, eeg_checkset_strict_mode, pop_epoch, pop_loadset, pop_rmbase, pop_saveset, pop_select
from eegprep.functions.popfunc.eeg_interp import eeg_interp
from eegprep.functions.popfunc.eeg_picard import eeg_picard
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.plugins.ICLabel.eeg_icflag import eeg_icflag
from eegprep.plugins.ICLabel.iclabel import iclabel

p = argparse.ArgumentParser()
p.add_argument('sub')
p.add_argument('outroot')
p.add_argument('--trim', type=int, default=0)
p.add_argument('--stop', type=int, default=7)
p.add_argument('--memory', action='store_true')
a = p.parse_args()
logging.disable(logging.CRITICAL)
src = f'/mnt/v1/arno/parity_ica/fix1179/develop/python_eegprep/{a.sub}_run-1_step2.set'
out = f'{a.outroot}/{a.sub}'
os.makedirs(out, exist_ok=True)


def keep(EEG, step):
    print(f'RESULT {a.sub} step {step} in memory: data {EEG["data"].dtype}', flush=True)
    if a.memory:
        pop_saveset(copy.deepcopy(EEG), f'{out}/step{step}.set', savemode='twofiles')
        return EEG
    pop_saveset(EEG, f'{out}/step{step}.set', savemode='twofiles')
    with eeg_checkset_strict_mode(False):
        return pop_loadset(f'{out}/step{step}.set')


with eeg_checkset_strict_mode(False):
    EEG = pop_loadset(src)
    full = pop_loadset(src)
if a.trim:
    EEG = pop_select(EEG, point=[1, a.trim])
EEG, *_ = clean_artifacts(
    EEG,
    FlatlineCriterion=5,
    ChannelCriterion=0.8,
    LineNoiseCriterion=4,
    Highpass=[0.25, 0.75],
    BurstCriterion=20,
    WindowCriterion=0.25,
    BurstRejection='on',
    Distance='Euclidian',
    WindowCriterionTolerances=[-np.inf, 7],
)
EEG = keep(EEG, 3)
print(f'RESULT {a.sub} step 3 shape {np.shape(EEG["data"])}', flush=True)
if a.stop > 3:
    EEG = keep(eeg_picard(EEG), 4)
    EEG = iclabel(EEG)
    np.save(f'{out}/labels.npy', np.asarray(EEG['etc']['ic_classification']['ICLabel']['classifications']))
    flags = np.full((7, 2), np.nan)
    flags[1:3] = [0.9, 1.0]
    EEG = eeg_icflag(EEG, flags)
    rej = [i + 1 for i, v in enumerate(EEG.get('reject', {}).get('gcompreject', [])) if v]
    print(f'RESULT {a.sub} rejected {rej}', flush=True)
    if rej:
        EEG = pop_subcomp(EEG, rej)
    EEG = keep(EEG, 5)
    EEG = keep(eeg_interp(EEG, list(full['chanlocs'])), 6)
    EEG, _ = pop_epoch(EEG, ['standard', 'oddball', 'oddball_with_reponse'], [-0.5, 1.0])
    EEG = keep(pop_rmbase(EEG, [-500, 0]), 7)
print(f'RESULT {a.sub} DONE', flush=True)
