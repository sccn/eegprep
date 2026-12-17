"""December 17, 2026: EEGPrep develop with runica (reloaded branch of savechain_runica.py) against the EEGLAB
runica outputs of November 28, 2026 on jamming (/mnt/v1/arno/parity_ica/runica/matlab_eeglabcompat).
Usage: python cmp_nov28.py   (prints one line per recording, writes runica17/cmp_nov28.json)
"""

import json
import logging

import numpy as np
from eegprep import eeg_checkset_strict_mode, pop_loadset
from scipy.optimize import linear_sum_assignment

logging.disable(logging.CRITICAL)
R = '/mnt/v1/arno/parity_ica'
out = []
for sub in [f'sub-{i:03d}' for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13)]:
    try:
        z = np.load(f'{R}/fix1179/runica17/out/{sub}.npz')
    except FileNotFoundError:
        print(f'{sub}: no EEGPrep result yet', flush=True)
        continue
    row = {'recording': sub}
    for step in (3, 4, 5, 6, 7):
        with eeg_checkset_strict_mode(False):
            M = pop_loadset(f'{R}/runica/matlab_eeglabcompat/{sub}_run-1_step{step}.set')
        d = np.asarray(M['data'], np.float32)
        d = d.reshape(d.shape[0], -1, order='F')
        if step == 4:
            um = np.asarray(M['icaweights'], float) @ np.asarray(M['icasphere'], float)
            mm = np.asarray(M['icawinv'], float)
            u, m = z['rel_unmix'], z['rel_mix']
            c = (mm / np.linalg.norm(mm, axis=0)).T @ (m / np.linalg.norm(m, axis=0))
            rows, cols = linear_sum_assignment(-np.abs(c))
            sign = np.sign(c[rows, cols])
            row['ica_same_order'] = bool(np.array_equal(rows, cols))
            row['ica_min_map_corr'] = float(np.abs(c[rows, cols]).min())
            row['ica_unmix_maxabs'] = float(np.abs(u[cols] * sign[:, None] - um).max())
            row['ica_unmix_rel'] = float(np.linalg.norm(u[cols] * sign[:, None] - um) / np.linalg.norm(um))
            row['ica_mix_maxabs'] = float(np.abs(m[:, cols] * sign[None, :] - mm).max())
            continue
        p = z[f'rel_{step}']
        if p.shape != d.shape:
            row[f'step{step}'] = f'shapes differ {p.shape} {d.shape}'
            continue
        diff = np.abs(p.astype(float) - d.astype(float))
        row[f'step{step}_max'] = float(diff.max())
        row[f'step{step}_rms'] = float(np.sqrt((diff**2).mean()))
    row['rejected_eegprep'] = z['rel_reject'].tolist()
    out.append(row)
    print(json.dumps(row), flush=True)
json.dump(out, open(f'{R}/fix1179/runica17/cmp_nov28.json', 'w'), indent=1)
