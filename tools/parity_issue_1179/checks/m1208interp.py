"""Pull request 1208, eeg_interp in double: the 12 recordings against EEGLAB today and EEGLAB with the fix of issue 1039.

Usage: python m1208interp.py NEW OLD   (commit tags, for example beca0d0af d5878a88a; run in fix1179/dbl)
Reads py_<TAG>_reload, py_<TAG>_memory, same_<TAG> (py_interp1208.py), mat_today and mat_fix (matl_interp1208.m).
Prints markdown tables and writes m1208interp_<NEW>.json.
"""

import json
import sys

import numpy as np
from scipy.io import loadmat

R = '/mnt/v1/arno/parity_ica'
REF = R + '/clean53-before.xucvKTHx/run/matlab_eeglabcompat/{sub}_run-1_step{step}'
new, old = sys.argv[1], sys.argv[2]
SUBS = [f'sub-{i:03d}' for i in range(1, 14) if i != 12]
STEP = '/{sub}/step{step}'
P = {
    'new': f'py_{new}_reload' + STEP,
    'old': f'py_{old}_reload' + STEP,
    'memory': f'py_{new}_memory' + STEP,
    'today': 'mat_today' + STEP,
    'fix': 'mat_fix' + STEP,
    'same_new': f'same_{new}' + STEP,
    'same_old': f'same_{old}' + STEP,
    'ref': REF,
}


def data(prefix):
    values = loadmat(prefix + '.set', simplify_cells=True)
    e = values.get('EEG', values)
    return np.fromfile(prefix + '.fdt', dtype='<f4').reshape(int(e['nbchan']), -1, order='F')


def ordered(x):
    u = x.view(np.uint32).astype(np.int64)
    return np.where(u >= 2**31, -(u - 2**31), u)


def signal(a, b, sub, step):
    x, y = data(P[a].format(sub=sub, step=step)), data(P[b].format(sub=sub, step=step))
    if x.shape != y.shape:
        return {'shapes': [list(x.shape), list(y.shape)]}
    d = np.abs(x.astype(float) - y.astype(float))
    steps = np.abs(ordered(x) - ordered(y))
    return {
        'largest': float(d.max()),
        'rms': float(np.sqrt(np.mean(d**2))),
        'identical': bool(np.array_equal(x, y)),
        'differ': int(np.count_nonzero(steps)),
        'over_one_step': int(np.count_nonzero(steps > 1)),
        'samples': int(x.size),
        'largest_abs': float(np.abs(y).max()),
    }


PAIRS = [
    ('new', 'old', (3, 4, 5, 6, 7)),
    ('memory', 'new', (3, 4, 5, 6, 7)),
    ('new', 'ref', (3, 5)),
    ('fix', 'ref', (6, 7)),
    ('today', 'fix', (6, 7)),
    ('old', 'today', (6, 7)),
    ('old', 'fix', (6, 7)),
    ('new', 'today', (6, 7)),
    ('new', 'fix', (6, 7)),
    ('same_old', 'today', (6,)),
    ('same_old', 'fix', (6,)),
    ('same_new', 'today', (6,)),
    ('same_new', 'fix', (6,)),
]
result = {sub: {f'{a}_vs_{b}': {s: signal(a, b, sub, s) for s in steps} for a, b, steps in PAIRS} for sub in SUBS}
json.dump(result, open(f'm1208interp_{new}.json', 'w'), indent=1)


def cell(v):
    if 'shapes' in v:
        return f'shapes {v["shapes"]}'
    return 'identical' if v['identical'] else f'{v["largest"]:.1e}'


def table(title, columns):
    print(f'\n**{title}**\n')
    print('| Recording | ' + ' | '.join(name for name, _, _ in columns) + ' |')
    print('|---|' + '---:|' * len(columns))
    for sub in SUBS:
        print(f'| {sub} | ' + ' | '.join(cell(result[sub][pair][step]) for _, pair, step in columns) + ' |')
    worst = []
    for _, pair, step in columns:
        values = [result[sub][pair][step] for sub in SUBS]
        if any('shapes' in v for v in values):
            worst.append('shapes differ')
        elif all(v['identical'] for v in values):
            worst.append('identical')
        else:
            worst.append(f'{max(v["largest"] for v in values):.1e}')
    print('| **largest** | ' + ' | '.join(f'**{w}**' for w in worst) + ' |')


table(
    f'What moves in EEGPrep: {new} against {old}, saved steps, largest difference in microvolts',
    [(f'step {s}', 'new_vs_old', s) for s in (3, 4, 5, 6, 7)],
)
table(f'EEGPrep {new}, kept in memory against saved and reloaded', [(f'step {s}', 'memory_vs_new', s) for s in (3, 4, 5, 6, 7)])
table(
    'EEGLAB side: the fixed copy against the December 10 reference, and EEGLAB today against the fixed copy',
    [
        ('fix against reference, step 6', 'fix_vs_ref', 6),
        ('step 7', 'fix_vs_ref', 7),
        ('today against fix, step 6', 'today_vs_fix', 6),
        ('step 7', 'today_vs_fix', 7),
    ],
)
table(
    'The chain against EEGLAB (steps 3 and 5 do not use eeg_interp: one column each)',
    [
        ('step 3', 'new_vs_ref', 3),
        ('step 5', 'new_vs_ref', 5),
        (f'step 6, {old} against EEGLAB today', 'old_vs_today', 6),
        (f'step 6, {new} against EEGLAB today', 'new_vs_today', 6),
        (f'step 6, {new} against EEGLAB with the fix', 'new_vs_fix', 6),
        (f'step 7, {old} against EEGLAB today', 'old_vs_today', 7),
        (f'step 7, {new} against EEGLAB today', 'new_vs_today', 7),
        (f'step 7, {new} against EEGLAB with the fix', 'new_vs_fix', 7),
    ],
)
table(
    'eeg_interp alone, on the step 5 file EEGLAB had (step 6, microvolts)',
    [
        (f'{old} against EEGLAB today', 'same_old_vs_today', 6),
        (f'{old} against EEGLAB with the fix', 'same_old_vs_fix', 6),
        (f'{new} against EEGLAB today', 'same_new_vs_today', 6),
        (f'{new} against EEGLAB with the fix', 'same_new_vs_fix', 6),
    ],
)
print('\n**eeg_interp alone: samples more than one float32 step apart, of all samples**\n')
print('| Recording | ' + ' | '.join(p for p in ('same_old_vs_today', 'same_old_vs_fix', 'same_new_vs_today', 'same_new_vs_fix')) + ' |')
print('|---|---:|---:|---:|---:|')
for sub in SUBS:
    row = [result[sub][p][6] for p in ('same_old_vs_today', 'same_old_vs_fix', 'same_new_vs_today', 'same_new_vs_fix')]
    print(f'| {sub} | ' + ' | '.join(f'{v["over_one_step"]} of {v["samples"]} ({v["differ"]} differ)' for v in row) + ' |')
