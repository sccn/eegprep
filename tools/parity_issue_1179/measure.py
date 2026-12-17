"""Measure the requested bounds directly in each pair of saved outputs."""

import json
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

base = Path(sys.argv[1]).resolve()


def header(side, sub, step):
    f = base / side / f'{sub}_run-1_step{step}.set'
    values = loadmat(f, simplify_cells=True)
    return values.get('EEG', values)


def labels(e):
    return [x['labels'] for x in np.atleast_1d(e['chanlocs'])]


def ordered(samples):
    bits = samples.view('<u4').astype(np.int64)
    mag = bits & 0x7FFFFFFF
    return np.where(bits & 0x80000000, -mag, mag)


def compare_signal(ref, py, step):
    dims = tuple(int(ref[k]) for k in ('nbchan', 'pnts', 'trials'))
    other = tuple(int(py[k]) for k in ('nbchan', 'pnts', 'trials'))
    if dims != other or labels(ref) != labels(py):
        return dict(step=step, shape_or_order_mismatch=[dims, other])
    m, p = [
        np.memmap(base / s / str(e['data']), dtype='<f4', mode='r')
        for s, e in [('matlab_eeglabcompat', ref), ('python_eegprep', py)]
    ]
    assert m.size == p.size == np.prod(dims)
    worst = outside = nonfinite = 0
    max_abs = 0.0
    for start in range(0, m.size, 500000):
        a, b = m[start : start + 500000], p[start : start + 500000]
        good = np.isfinite(a) & np.isfinite(b)
        nonfinite += int(np.count_nonzero(~good))
        diffs = np.abs(ordered(a[good]) - ordered(b[good]))
        worst = max(worst, int(np.max(diffs, initial=0)))
        outside += int(np.count_nonzero(diffs > 1))
        max_abs = max(
            max_abs, float(np.max(np.abs(a[good].astype(np.float64) - b[good].astype(np.float64)), initial=0))
        )
    return dict(
        step=step, max_ulp=worst, samples_over_one=outside, nonfinite=nonfinite, size=int(m.size), max_abs_uv=max_abs
    )


def rel(new, ref):
    return float(np.linalg.norm(new - ref, 'fro') / np.linalg.norm(ref, 'fro'))


def measure(sub):
    res = {'recording': sub, 'notes': [], 'steps': []}
    for step in range(1, 8):
        paths = [base / s / f'{sub}_run-1_step{step}.set' for s in ['matlab_eeglabcompat', 'python_eegprep']]
        if not all(p.exists() for p in paths):
            res['notes'].append(f"step {step} files present: MATLAB {paths[0].exists()}, Python {paths[1].exists()}")
            continue
        ref, py = [header(s, sub, step) for s in ['matlab_eeglabcompat', 'python_eegprep']]
        res['steps'].append(compare_signal(ref, py, step))
        if step == 5:
            classes = [[str(k).strip() for k in e['etc']['ic_classification']['ICLabel']['classes']] for e in (ref, py)]
            assert classes[0] == classes[1] and len(classes[0]) == 7, classes
        if step != 4:
            continue
        if labels(ref) != labels(py):
            res['notes'].append('different ICA input channels')
            continue

        def matrices(e):
            return np.asarray(e['icaweights'], dtype='d') @ np.asarray(e['icasphere'], dtype='d'), np.asarray(
                e['icawinv'], dtype='d'
            )

        um, im = matrices(ref)
        up, ip = matrices(py)
        if um.shape != up.shape or im.shape != ip.shape:
            res['notes'].append(f'ICA shape mismatch {um.shape} versus {up.shape}')
            continue

        # Match ICA components by absolute mixing-map correlation, as in the harness, and correct sign only.
        def unitrows(x):
            c = x - x.mean(1, keepdims=True)
            return c / np.linalg.norm(c, axis=1, keepdims=True)

        corr = unitrows(np.linalg.pinv(um).T) @ unitrows(np.linalg.pinv(up).T).T
        rows, perm = linear_sum_assignment(-abs(corr))
        assert np.array_equal(rows, np.arange(len(rows)))
        sign = np.where(corr[rows, perm] < 0, -1, 1)
        res['unmix_rel'] = rel(up[perm] * sign[:, None], um)
        res['mix_rel'] = rel(ip[:, perm] * sign[None, :], im)
        res['raw_unmix_rel'] = rel(up, um)
        res['raw_mix_rel'] = rel(ip, im)
        res['components'] = len(rows)
        res['permutation'] = perm.tolist()
        res['sign'] = sign.tolist()
        a, b = [base / 'labels' / f'{s}-{sub}.npy' for s in ['matlab', 'python']]
        if a.exists() and b.exists():
            lm, lp = [np.load(x).argmax(axis=1) for x in [a, b]]
            assert lm.size == lp.size == len(rows)
            res['iclabel_changed'] = int(np.count_nonzero(lm != lp[perm]))
            res['raw_iclabel_changed'] = int(np.count_nonzero(lm != lp))
    return res


if __name__ == '__main__':
    subs = sys.argv[2:] or [f'sub-{i:03d}' for i in range(1, 14)]
    result = [measure(s) for s in subs]
    print(json.dumps(result, indent=2, allow_nan=False))
