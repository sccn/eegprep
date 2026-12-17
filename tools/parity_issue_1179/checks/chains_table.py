"""Issue 1182: compare the EEGLAB chains (single or double session, with or without reload), the reference and EEGPrep.

Usage: python chains_table.py SUB [SUB ...]   Prints one line per pair, recording and step.
"""

import sys

import numpy as np
from scipy.io import loadmat

D = '/mnt/v1/arno/parity_ica/fix1179'
SETS = {
    'ref': '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat/{sub}_run-1_step{step}',
    'eegprep': D + '/develop/python_eegprep/{sub}_run-1_step{step}',
    'single_reload': D + '/dbl/single_reload/{sub}/step{step}',
    'single_memory': D + '/dbl/single_memory/{sub}/step{step}',
    'double_reload': D + '/dbl/double_reload/{sub}/step{step}',
    'double_memory': D + '/dbl/double_memory/{sub}/step{step}',
}
PAIRS = [
    ('single_reload', 'ref'),
    ('double_reload', 'ref'),
    ('double_reload', 'single_reload'),
    ('single_memory', 'single_reload'),
    ('double_memory', 'double_reload'),
    ('eegprep', 'ref'),
    ('eegprep', 'single_reload'),
    ('eegprep', 'double_reload'),
]


def read(prefix):
    head = loadmat(prefix + '.set', simplify_cells=True)
    head = head.get('EEG', head)
    return np.fromfile(prefix + '.fdt', dtype='<f4').reshape(int(head['nbchan']), -1, order='F')


print('pair,recording,step,samples,identical_pct,over_one_step_pct,over_1e-5_pct,largest_uV,rms_uV')
for a, b in PAIRS:
    for sub in sys.argv[1:]:
        for step in (3, 5, 6, 7):
            try:
                x, y = read(SETS[a].format(sub=sub, step=step)), read(SETS[b].format(sub=sub, step=step))
            except FileNotFoundError:
                print(f'{a} vs {b},{sub},{step},missing')
                continue
            if x.shape != y.shape:
                print(f'{a} vs {b},{sub},{step},shapes {x.shape[0]}x{x.shape[1]} and {y.shape[0]}x{y.shape[1]}')
                continue
            d = np.abs(x.astype(float) - y.astype(float))
            ulp = np.spacing(np.abs(y)).astype(float)
            print(
                f'{a} vs {b},{sub},{step},{d.size},{100 * np.mean(d == 0):.4f},{100 * np.mean(d > ulp):.4f},'
                f'{100 * np.mean(d > 1e-5):.4f},{d.max():.3e},{np.sqrt(np.mean(d**2)):.3e}'
            )
