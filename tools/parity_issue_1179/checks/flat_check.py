"""Longest stretch where every channel is constant at the same time, in the 13 step 2 inputs."""

import numpy as np
from scipy.io import loadmat

R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat'
for k in range(1, 14):
    sub = f'sub-{k:03d}'
    head = loadmat(f'{R}/{sub}_run-1_step2.set', simplify_cells=True)
    head = head.get('EEG', head)
    x = np.fromfile(f'{R}/{sub}_run-1_step2.fdt', dtype='<f4').reshape(int(head['nbchan']), -1, order='F')
    out = []
    for name, tol in (('exact', 0.0), ('20 eps', 20 * np.finfo(float).eps), ('1e-6', 1e-6)):
        same = np.all(np.abs(np.diff(x.astype(float), axis=1)) <= tol, axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False, same, False].astype(int)))
        runs = edges[1::2] - edges[::2]
        longest = int(runs.max()) if runs.size else 0
        start = int(edges[::2][np.argmax(runs)]) + 1 if runs.size else 0
        out.append(
            f'{name}: longest {longest} transitions from sample {start}, runs over 5 s: {int(np.sum(runs > 5 * 256))}'
        )
    print(f'{sub} {x.shape[0]} x {x.shape[1]}, srate {head["srate"]}: ' + ' | '.join(out), flush=True)
