"""Issue 1179, December 17, 2026: step 5 with the back projection of pop_subcomp computed in double on both sides.

For each tolerance of the Picard experiment, the step 4 files of both sides (EEGLAB and EEGPrep, each with its own ICA)
are projected in NumPy in double precision, rounded to float32 as a saved file, and compared. subcomp_check.py shows
that this NumPy projection gives the samples that EEGLAB saves in a double precision session.

Usage: python double_projection.py OUT.json sub-001 sub-003 sub-009
"""

import json
import os
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from errdist import dist, read  # noqa: E402

T = '/mnt/v1/arno/parity_ica/fix1179/dec17/tight'
rows = []
for sub in sys.argv[2:]:
    for tol in ('0', '1e-09', '1e-10', '1e-11', '1e-12'):
        g = float(tol)
        sides = {
            'matlab': f'{T}/matlab/tol{g:g}/{sub}_run-1_step',
            'python_own': f'{T}/python_own/tol{g:g}/{sub}_run-1_step',
        }
        if not all(os.path.exists(p + '5.fdt') for p in sides.values()):
            continue
        rej = np.atleast_1d(loadmat(f'{T}/matlab/tol{g:g}/{sub}_ica.mat')['rej']).ravel().astype(int) - 1
        out = {}
        for name, prefix in sides.items():
            data, h = read(prefix + '4')
            w = np.asarray(h['icaweights'], float) @ np.asarray(h['icasphere'], float)
            winv = np.asarray(h['icawinv'], float)
            keep = np.setdiff1d(np.arange(len(w)), rej)
            out[name] = (winv[:, keep] @ (w[keep] @ data.astype(np.float64))).astype(np.float32)
        d = dist(out['python_own'], out['matlab'])
        a, _ = read(sides['python_own'] + '5')
        b, _ = read(sides['matlab'] + '5')
        s = dist(a, b)
        rows.append({'recording': sub, 'tol': g, 'removed': (rej + 1).tolist(), 'double': d, 'as_is': s})
        print(
            f"RESULT {sub} tol {g:g} removed {(rej + 1).tolist()}: as the programs compute it, largest {s['max_abs']:.2e} uV, over 1e-5 uV {s['over_threshold'] / s['samples']:.3%} | "
            f"back projection in double on both sides, largest {d['max_abs']:.2e} uV, over 1e-5 uV {d['over_threshold'] / d['samples']:.3%}, identical {d['identical'] / d['samples']:.1%}",
            flush=True,
        )
json.dump({'rows': rows}, open(sys.argv[1], 'w'))
