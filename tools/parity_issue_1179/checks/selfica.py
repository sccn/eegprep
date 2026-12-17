"""Issue 1179 and 1182, December 17, 2026: is the ICA of EEGPrep the same decomposition when the cleaned data are
kept in memory (float64) and when they are saved and reloaded (float32)? Components are matched before comparing.

Usage: python selfica.py sub-008 [TOL MAXIT]   (writes dec17/selfica/sub-008.npz, or sub-008_tol<TOL>.npz with another Picard tolerance)
"""

import copy
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from eegprep import clean_artifacts, eeg_checkset_strict_mode, pop_loadset, pop_saveset
from eegprep.functions.popfunc.eeg_picard import eeg_picard
from scipy.optimize import linear_sum_assignment

ROOT = '/mnt/v1/arno/parity_ica/fix1179'
sub = sys.argv[1]
kwargs = {'tol': float(sys.argv[2]), 'max_iter': int(sys.argv[3])} if len(sys.argv) > 2 else {}
tag = f'_tol{kwargs["tol"]:g}' if kwargs else ''
with eeg_checkset_strict_mode(False):
    EEG = pop_loadset(f'{ROOT}/develop/python_eegprep/{sub}_run-1_step2.set')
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
os.makedirs(f'{ROOT}/dec17/selfica', exist_ok=True)
tmp = Path(tempfile.mkdtemp(dir=f'{ROOT}/dec17/selfica'))
pop_saveset(copy.deepcopy(EEG), str(tmp / 'cleaned.set'), savemode='twofiles')
with eeg_checkset_strict_mode(False):
    reloaded = pop_loadset(str(tmp / 'cleaned.set'))
for f in tmp.iterdir():
    f.unlink()
tmp.rmdir()
print(
    f'RESULT {sub} input: memory {EEG["data"].dtype}, reloaded {reloaded["data"].dtype}, largest difference '
    f'{np.abs(np.asarray(EEG["data"], float) - np.asarray(reloaded["data"], float)).max():.2e} uV',
    flush=True,
)
res = {}
runs = (
    (('memory', EEG), ('reloaded', reloaded))
    if kwargs
    else (('memory', EEG), ('reloaded', reloaded), ('memory_again', EEG))
)
for name, E in runs:
    print(f'RESULT {sub}{tag} PICARD {name} START', flush=True)
    E = eeg_picard(E, **kwargs)
    res[name] = (
        np.asarray(E['icaweights'], float) @ np.asarray(E['icasphere'], float),
        np.asarray(E['icawinv'], float),
    )
for a, b in [pair for pair in (('memory', 'reloaded'), ('memory', 'memory_again')) if pair[1] in res]:
    (u, m), (ur, mr) = res[a], res[b]
    c = (mr / np.linalg.norm(mr, axis=0)).T @ (m / np.linalg.norm(m, axis=0))
    rows, cols = linear_sum_assignment(-np.abs(c))
    match = np.abs(c[rows, cols])
    sign = np.sign(c[rows, cols])
    u2 = u[cols] * sign[:, None]
    print(
        f'RESULT {sub}{tag} {a} against {b}: unmixing error as stored {np.linalg.norm(u - ur) / np.linalg.norm(ur):.3e}, after matching '
        f'{np.linalg.norm(u2 - ur) / np.linalg.norm(ur):.3e}, same order {np.array_equal(rows, cols)}, components with map correlation under 0.99: '
        f'{np.count_nonzero(match < 0.99)} of {len(match)}, under 0.9: {np.count_nonzero(match < 0.9)}, smallest {match.min():.3f}',
        flush=True,
    )
np.savez(
    f'{ROOT}/dec17/selfica/{sub}{tag}.npz',
    **{f'{k}_{n}': v for k, (u, m) in res.items() for n, v in (('unmix', u), ('mix', m))},
)
