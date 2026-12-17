"""Issue 1182: compare the branch outputs of the 12 recordings with the MATLAB reference, with develop, and memory with reload.

Usage: python m1182.py TAG   (reads py_<TAG>_reload and py_<TAG>_memory in the current folder)
Prints one markdown table per comparison and writes m<TAG>.json.
"""

import json
import sys

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

R = '/mnt/v1/arno/parity_ica'
REF = R + '/clean53-before.xucvKTHx/run/matlab_eeglabcompat/{sub}_run-1_step{step}'
DEV = R + '/fix1179/develop/python_eegprep/{sub}_run-1_step{step}'
LABELS = R + '/clean53-before.xucvKTHx/run/labels/matlab-{sub}.npy'
tag = sys.argv[1]
NEW, MEM = f'py_{tag}_reload/{{sub}}/step{{step}}', f'py_{tag}_memory/{{sub}}/step{{step}}'
SUBS = [f'sub-{i:03d}' for i in range(1, 14) if i != 12]


def head(prefix):
    values = loadmat(prefix + '.set', simplify_cells=True)
    return values.get('EEG', values)


def data(prefix, e):
    return np.fromfile(prefix + '.fdt', dtype='<f4').reshape(int(e['nbchan']), -1, order='F')


def signal(pa, pb, sub, step):
    a, b = pa.format(sub=sub, step=step), pb.format(sub=sub, step=step)
    ea, eb = head(a), head(b)
    x, y = data(a, ea), data(b, eb)
    if x.shape != y.shape:
        return {'shapes': [list(x.shape), list(y.shape)]}
    d = np.abs(x.astype(float) - y.astype(float))
    return {'largest': float(d.max()), 'rms': float(np.sqrt(np.mean(d**2))), 'identical': bool(np.array_equal(x, y))}


def unmix(e):
    return np.asarray(e['icaweights'], dtype='d') @ np.asarray(e['icasphere'], dtype='d')


def unitrows(x):
    c = x - x.mean(1, keepdims=True)
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def ica(sub):
    ref, new, mem = head(REF.format(sub=sub, step=4)), head(NEW.format(sub=sub, step=4)), head(MEM.format(sub=sub, step=4))
    um, up = unmix(ref), unmix(new)
    corr = unitrows(np.linalg.pinv(um).T) @ unitrows(np.linalg.pinv(up).T).T
    rows, perm = linear_sum_assignment(-abs(corr))
    sign = np.where(corr[rows, perm] < 0, -1, 1)
    out = {'unmix_rel': float(np.linalg.norm(up[perm] * sign[:, None] - um) / np.linalg.norm(um))}
    lm = np.load(LABELS.format(sub=sub)).argmax(axis=1)
    lp = np.load(f'py_{tag}_reload/{sub}/labels.npy').argmax(axis=1)
    out['iclabel_changed'] = int(np.count_nonzero(lm != lp[perm]))
    out['components'] = int(len(rows))
    out['memory_unmix_identical'] = bool(np.array_equal(unmix(new), unmix(mem)))
    lq = np.load(f'py_{tag}_memory/{sub}/labels.npy')
    out['memory_labels_identical'] = bool(np.array_equal(lq, np.load(f'py_{tag}_reload/{sub}/labels.npy')))
    return out


result = {}
for sub in SUBS:
    r = {'ica': ica(sub)}
    for name, pa, pb in [('ref', NEW, REF), ('develop', NEW, DEV), ('memory', MEM, NEW)]:
        r[name] = {step: signal(pa, pb, sub, step) for step in range(3, 8)}
    result[sub] = r
json.dump(result, open(f'm{tag}.json', 'w'), indent=1)


def cell(v):
    if 'shapes' in v:
        return f'shapes {v["shapes"]}'
    return 'identical' if v['identical'] else f'{v["largest"]:.1e}'


for name, title in [
    ('ref', 'Branch (saved and reloaded) against the MATLAB reference, largest difference in microvolts'),
    ('develop', 'Branch against develop, both saved and reloaded, largest difference in microvolts'),
    ('memory', 'Branch kept in memory against branch saved and reloaded, largest difference in microvolts'),
]:
    print(f'\n{title}\n\n| Recording | step 3 | step 4 | step 5 | step 6 | step 7 |\n|---|---|---|---|---|---|')
    for sub in SUBS:
        print(f'| {sub} | ' + ' | '.join(cell(result[sub][name][s]) for s in range(3, 8)) + ' |')
print('\nICA against the MATLAB reference\n\n| Recording | unmixing, relative | ICLabel classes changed | memory: same unmixing | memory: same ICLabel output |\n|---|---|---|---|---|')
for sub in SUBS:
    i = result[sub]['ica']
    print(f'| {sub} | {i["unmix_rel"]:.1e} | {i["iclabel_changed"]} of {i["components"]} | {i["memory_unmix_identical"]} | {i["memory_labels_identical"]} |')
ref57 = max(v['largest'] for sub in SUBS for s in (5, 6, 7) for v in [result[sub]['ref'][s]] if 'largest' in v)
ref3 = max(v['largest'] for sub in SUBS for v in [result[sub]['ref'][3]] if 'largest' in v)
print(f'\nLargest against the reference: step 3 {ref3:.1e}, steps 5 to 7 {ref57:.1e}, ICA {max(result[s]["ica"]["unmix_rel"] for s in SUBS):.1e}')
