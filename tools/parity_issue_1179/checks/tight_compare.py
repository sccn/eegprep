"""Issue 1179, December 17, 2026: results of the Picard stopping rule experiment (matl_tight.m, py_tight.py).

For each recording, tolerance and EEGPrep input (own step 3 file, or the EEGLAB step 3 file): the ICA error against
MATLAB at the same tolerance (components matched as in measure.py), the ICLabel classes, and the distribution of the
sample differences at steps 5, 6 and 7. Controls: MATLAB with default settings against the December 10 reference,
EEGPrep with default settings against the develop files of December 16.

Usage: python tight_compare.py OUT.json sub-001 sub-003 sub-009
"""

import json
import os
import re
import sys

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from errdist import dist, read  # noqa: E402

ROOT = '/mnt/v1/arno/parity_ica/fix1179'
REF = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat'
T = f'{ROOT}/dec17/tight'
TOLS = ['0', '1e-09', '1e-10', '1e-11', '1e-12']


def ica(prefix):
    """Unmixing and mixing matrices of a saved step 4 dataset.

    The step 4 file that matl_tight.m writes holds the ICA before eeg_checkset scales it to RMS microvolts
    (the scaling is applied when the file is loaded), so for those files the matrices come from the
    <recording>_ica.mat written after the reload. The reference file and the EEGPrep files hold the scaled ICA.
    """
    if '/tight/matlab/' in prefix:
        s = loadmat(prefix.replace('_run-1_step4', '_ica.mat'))
        return np.asarray(s['u'], float), np.asarray(s['m'], float)
    h = loadmat(prefix + '.set', simplify_cells=True)
    h = h.get('EEG', h)
    return np.asarray(h['icaweights'], float) @ np.asarray(h['icasphere'], float), np.asarray(h['icawinv'], float)


def ica_error(a_prefix, b_prefix):
    """Relative Frobenius error of a against b after matching components and signs on the mixing columns."""
    (u, m), (ur, mr) = ica(a_prefix), ica(b_prefix)
    c = (mr / np.linalg.norm(mr, axis=0)).T @ (m / np.linalg.norm(m, axis=0))
    rows, cols = linear_sum_assignment(-np.abs(c))
    sign = np.sign(c[rows, cols])
    u2, m2 = u[cols] * sign[:, None], m[:, cols] * sign[None, :]
    return {
        'unmix': float(np.linalg.norm(u2 - ur) / np.linalg.norm(ur)),
        'mix': float(np.linalg.norm(m2 - mr) / np.linalg.norm(mr)),
        'same_order': bool(np.array_equal(rows, cols)),
        'order': cols.tolist(),
    }


def samples(a_prefix, b_prefix):
    a, _ = read(a_prefix)
    b, _ = read(b_prefix)
    return dist(a, b)


def picard_log(path, marker):
    """Iterations and last gradient norm of one Picard run, from the log lines between its START and END markers."""
    text = open(path, errors='replace').read()
    block = text.split(f'{marker} PICARD START')[1].split('PICARD END')[0]
    its = re.findall(r'iteration (\d+), gradient norm = ([0-9.e+-]+)', block)
    conv = re.search(r'Converged at iteration (\d+), gradient norm = ([0-9.e+-]+)', block)
    last = conv.groups() if conv else its[-1]
    return {
        'iterations': int(last[0]),
        'last_gradient': float(last[1]),
        'line_search_failures': block.count('line search failed'),
        'seconds': float(text.split(f'{marker} PICARD END')[1].split()[0]),
    }


out = {'rows': []}
for sub in sys.argv[2:]:
    for tol in TOLS:
        g = float(tol)
        mat = f'{T}/matlab/tol{g:g}/{sub}_run-1_step'
        if not os.path.exists(mat + '7.fdt'):
            continue
        row = {'recording': sub, 'tol': g, 'matlab_picard': picard_log(f'{T}/log/matlab-{sub}.log', f'{sub} tol {g:g}')}
        if g == 0:
            row['control_matlab_against_reference'] = {
                'ica': ica_error(mat + '4', f'{REF}/{sub}_run-1_step4'),
                **{str(s): samples(mat + str(s), f'{REF}/{sub}_run-1_step{s}') for s in (5, 6, 7)},
            }
        else:
            row['matlab_against_matlab_default'] = {
                'ica': ica_error(mat + '4', f'{T}/matlab/tol0/{sub}_run-1_step4'),
                **{str(s): samples(mat + str(s), f'{T}/matlab/tol0/{sub}_run-1_step{s}') for s in (5, 6, 7)},
            }
        for source in ('own', 'matlab'):
            py = f'{T}/python_{source}/tol{g:g}/{sub}_run-1_step'
            if not os.path.exists(py + '7.fdt'):
                continue
            probs = np.load(f'{T}/python_{source}/tol{g:g}/{sub}_probs.npy')
            mp = loadmat(f'{T}/matlab/tol{g:g}/{sub}_ica.mat')
            e = ica_error(py + '4', mat + '4')
            pm = np.asarray(mp['probs'], float)
            r = {
                'ica': e,
                'picard': picard_log(f'{T}/log/python_{source}-{sub}.log', f'{sub} {source} tol {g:g}'),
                'iclabel_changed': int(np.count_nonzero(probs[e['order']].argmax(1) != pm.argmax(1))),
                'components': int(len(pm)),
                'max_probability_change': float(np.abs(probs[e['order']] - pm).max()),
                **{str(s): samples(py + str(s), mat + str(s)) for s in (5, 6, 7)},
            }
            if g == 0 and source == 'own':
                r['control_against_develop_files'] = {
                    str(s): samples(py + str(s), f'{ROOT}/develop/python_eegprep/{sub}_run-1_step{s}')['max_abs']
                    for s in (5, 6, 7)
                }
            row[f'python_{source}'] = r
        out['rows'].append(row)
        line = f"{sub} tol {g:g}: MATLAB {row['matlab_picard']['iterations']} it, grad {row['matlab_picard']['last_gradient']:.1e}"
        for source in ('own', 'matlab'):
            r = row.get(f'python_{source}')
            if r:
                line += (
                    f" | EEGPrep on {source} input: {r['picard']['iterations']} it, grad {r['picard']['last_gradient']:.1e}, ICA {r['ica']['unmix']:.1e}/{r['ica']['mix']:.1e}, "
                    f"ICLabel {r['iclabel_changed']}/{r['components']}, max uV step 5 {r['5']['max_abs']:.1e} 6 {r['6']['max_abs']:.1e} 7 {r['7']['max_abs']:.1e}"
                )
        print(line, flush=True)
        c = row.get('control_matlab_against_reference')
        if c:
            print(
                f"   control MATLAB default against reference: ICA {c['ica']['unmix']:.1e}/{c['ica']['mix']:.1e}, samples that differ step 5 {c['5']['samples'] - c['5']['identical']}, "
                f"6 {c['6']['samples'] - c['6']['identical']}, 7 {c['7']['samples'] - c['7']['identical']}; EEGPrep default against develop files: {row.get('python_own', {}).get('control_against_develop_files')}",
                flush=True,
            )
json.dump(out, open(sys.argv[1], 'w'))
