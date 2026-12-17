"""Distribution of the sample differences between two saved datasets (issue 1179, December 17, 2026).

For each recording and step: the count of identical samples, a histogram of the absolute
difference in microvolts on logarithmic bins, the same difference divided by the standard
deviation of its channel in the second (reference) file, and the size of one float32 step
of the reference samples (the resolution of the saved file), for context only.

Usage: python errdist.py OUT.json LABEL A_PATTERN B_PATTERN STEPS [RECORDINGS]
  patterns use {sub} and {step}, for example develop/python_eegprep/{sub}_run-1_step{step}
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.io import loadmat

ABS_EDGES = np.logspace(-14, 2, 16 * 8 + 1)  # microvolts
REL_EDGES = np.logspace(-16, 0, 16 * 8 + 1)  # fraction of the channel standard deviation
THRESHOLD = 1e-5  # microvolts
QUANTILES = [0.5, 0.9, 0.99, 0.999, 0.9999]


def read(prefix):
    """Samples of a two file dataset as (channels, points * trials), float32, and its header."""
    head = loadmat(prefix + '.set', simplify_cells=True)
    head = head.get('EEG', head)
    nbchan = int(head['nbchan'])
    data = np.fromfile(prefix + '.fdt', dtype='<f4').reshape(nbchan, -1, order='F')
    return data, head


def dist(a, b):
    """Statistics of a - b, sample by sample. Both arrays are (channels, samples); b is the reference."""
    if a.shape != b.shape:
        return {'shapes': [list(a.shape), list(b.shape)]}
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(a64 - b64)
    sd = b64.std(axis=1, keepdims=True)
    rel = d / sd
    nz = d > 0
    q = np.quantile(d, QUANTILES)
    qr = np.quantile(rel, QUANTILES)
    worst = np.unravel_index(np.argmax(d), d.shape)
    return {
        'samples': int(d.size),
        'channels': int(d.shape[0]),
        'identical': int(d.size - np.count_nonzero(nz)),
        'over_threshold': int(np.count_nonzero(d > THRESHOLD)),
        'max_abs': float(d.max()),
        'max_rel': float(rel.max()),
        'quantiles': dict(zip(map(str, QUANTILES), map(float, q))),
        'quantiles_rel': dict(zip(map(str, QUANTILES), map(float, qr))),
        'abs_hist': np.histogram(d[nz], ABS_EDGES)[0].tolist(),
        'rel_hist': np.histogram(rel[nz], REL_EDGES)[0].tolist(),
        'below_abs_range': int(np.count_nonzero(d[nz] < ABS_EDGES[0])),
        'below_rel_range': int(np.count_nonzero(rel[nz] < REL_EDGES[0])),
        'step_hist': np.histogram(np.spacing(np.abs(b).astype(np.float32)).astype(np.float64), ABS_EDGES)[0].tolist(),
        'channel_sd_min_median_max': [float(sd.min()), float(np.median(sd)), float(sd.max())],
        'rms_reference': float(np.sqrt(np.mean(b64**2))),
        'rms_difference': float(np.sqrt(np.mean(d**2))),
        'worst_channel': int(worst[0]),
        'worst_value_reference': float(b64[worst]),
    }


def one(job):
    a_pattern, b_pattern, sub, step = job
    try:
        a, _ = read(a_pattern.format(sub=sub, step=step))
        b, _ = read(b_pattern.format(sub=sub, step=step))
    except FileNotFoundError as err:
        return {'recording': sub, 'step': step, 'missing': str(err)}
    return {'recording': sub, 'step': step, **dist(a, b)}


if __name__ == '__main__':
    out, label, a_pattern, b_pattern, steps = sys.argv[1:6]
    subs = sys.argv[6].split(',') if len(sys.argv) > 6 else [f'sub-{i:03d}' for i in range(1, 14) if i != 12]
    jobs = [(a_pattern, b_pattern, s, int(t)) for s in subs for t in steps.split(',')]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(one, jobs))
    json.dump(
        {
            'label': label,
            'a': a_pattern,
            'b': b_pattern,
            'abs_edges_log10': [-14, 2, 8],
            'rel_edges_log10': [-16, 0, 8],
            'threshold': THRESHOLD,
            'rows': rows,
        },
        open(out, 'w'),
    )
    for r in rows:
        if 'samples' in r:
            print(
                f"{r['recording']} step {r['step']}: identical {r['identical'] / r['samples']:.1%}, over 1e-5 uV {r['over_threshold'] / r['samples']:.2%}, "
                f"median {r['quantiles']['0.5']:.1e}, 99.9% {r['quantiles']['0.999']:.1e}, max {r['max_abs']:.2e} uV, max relative {r['max_rel']:.1e}",
                flush=True,
            )
        else:
            print(r, flush=True)
