"""Compare saved two file datasets sample by sample.

Usage: python cmp.py A_PATTERN B_PATTERN STEPS SUBS   (patterns use {sub} and {step}, without extension)
Prints per recording and step: shape, identical share, share over one float32 step of B, share over 1e-5 uV,
largest difference and RMS difference in microvolts.
"""

import sys

import numpy as np
from scipy.io import loadmat


def read(prefix):
    head = loadmat(prefix + '.set', simplify_cells=True)
    head = head.get('EEG', head)
    return np.fromfile(prefix + '.fdt', dtype='<f4').reshape(int(head['nbchan']), -1, order='F')


pa, pb, steps, subs = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(',')
for sub in subs:
    for step in steps:
        try:
            a, b = read(pa.format(sub=sub, step=step)), read(pb.format(sub=sub, step=step))
        except FileNotFoundError as err:
            print(f'{sub} step {step}: missing {err.filename}')
            continue
        if a.shape != b.shape:
            print(f'{sub} step {step}: shapes {a.shape} and {b.shape}')
            continue
        d = np.abs(a.astype(float) - b.astype(float))
        ulp = np.spacing(np.abs(b)).astype(float)
        print(
            f'{sub} step {step}: {a.shape[0]} x {a.shape[1]}, identical {100 * np.mean(d == 0):.4f}%, '
            f'over one step {100 * np.mean(d > ulp):.4f}%, over 1e-5 {100 * np.mean(d > 1e-5):.4f}%, '
            f'largest {d.max():.3e}, rms {np.sqrt(np.mean(d**2)):.3e}'
        )
