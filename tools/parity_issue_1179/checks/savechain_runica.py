"""Issue 1179, December 17, 2026, runica instead of Picard (Arno, 11:56 AM): EEGPrep against itself, in memory against saved and reloaded.

After the cleaning step the dataset is kept in memory (float64) and also saved as two files and reloaded
(float32). The rest of the chain runs on both. Each pair of results is compared as it would be saved
(float32), with the same statistics as errdist.py. Same calls as checks/savechain.py of December 16.

Usage: python savechain2.py sub-001   (writes runica17/out/sub-001.json)
"""

import copy
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from eegprep import clean_artifacts, eeg_checkset_strict_mode, pop_epoch, pop_loadset, pop_rmbase, pop_saveset
from eegprep.functions.popfunc.eeg_interp import eeg_interp
from eegprep.functions.popfunc.eeg_runica import eeg_runica
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.plugins.ICLabel.eeg_icflag import eeg_icflag
from eegprep.plugins.ICLabel.iclabel import iclabel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from errdist import dist  # noqa: E402

logging.disable(logging.CRITICAL)
ROOT = '/mnt/v1/arno/parity_ica/fix1179'
sub = sys.argv[1]
src = f'{ROOT}/develop/python_eegprep/{sub}_run-1_step2.set'
with eeg_checkset_strict_mode(False):
    EEG = pop_loadset(src)
    full = pop_loadset(src)
EEG, *_ = clean_artifacts(
    EEG,
    FlatlineCriterion=5,
    ChannelCriterion=0.8,
    LineNoiseCriterion=4,
    Highpass=[0.25, 0.75],
    BurstCriterion=20,
    WindowCriterion=0.25,
    BurstRejection='on',
    Distance='Euclidian',
    WindowCriterionTolerances=[-np.inf, 7],
)
os.makedirs(f'{ROOT}/runica17/out', exist_ok=True)
tmp = Path(tempfile.mkdtemp(dir=f'{ROOT}/runica17/out'))
pop_saveset(copy.deepcopy(EEG), str(tmp / 'cleaned.set'), savemode='twofiles')
with eeg_checkset_strict_mode(False):
    reloaded = pop_loadset(str(tmp / 'cleaned.set'))
for f in tmp.iterdir():
    f.unlink()
tmp.rmdir()
flags = np.array(
    [[np.nan, np.nan], [0.9, 1.0], [0.9, 1.0], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]]
)
as_saved = lambda x: np.asarray(x).astype(np.float32).reshape(np.shape(x)[0], -1, order='F')  # noqa: E731
out = []
for E in (EEG, reloaded):
    r = {'3': as_saved(E['data'])}
    E = eeg_runica(E, extended=1)
    r['unmix'] = np.asarray(E['icaweights'], float) @ np.asarray(E['icasphere'], float)
    r['mix'] = np.asarray(E['icawinv'], float)
    E = iclabel(E)
    r['probs'] = np.array(E['etc']['ic_classification']['ICLabel']['classifications'], float)
    E = eeg_icflag(E, flags)
    r['reject'] = [i + 1 for i, v in enumerate(E.get('reject', {}).get('gcompreject', [])) if v]
    if r['reject']:
        E = pop_subcomp(E, r['reject'])
    r['5'] = as_saved(E['data'])
    E = eeg_interp(E, list(full['chanlocs']))
    r['6'] = as_saved(E['data'])
    E, _ = pop_epoch(E, ['standard', 'oddball', 'oddball_with_reponse'], [-0.5, 1.0])
    E = pop_rmbase(E, [-500, 0])
    r['7'] = as_saved(E['data'])
    out.append(r)
    print(f"RESULT {sub} branch done", flush=True)
m, r = out
np.savez(
    f"{ROOT}/runica17/out/{sub}.npz",
    **{f"{b}_{k}": np.asarray(v) for b, d in (("mem", m), ("rel", r)) for k, v in d.items() if k != "reject"},
    mem_reject=np.array(m["reject"]),
    rel_reject=np.array(r["reject"]),
)
rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))  # noqa: E731
res = {
    'recording': sub,
    'unmix_rel': rel(m['unmix'], r['unmix']),
    'mix_rel': rel(m['mix'], r['mix']),
    'iclabel_changed': int(np.count_nonzero(m['probs'].argmax(1) != r['probs'].argmax(1))),
    'components': int(len(m['probs'])),
    'max_probability_change': float(np.abs(m['probs'] - r['probs']).max()),
    'rejected': [m['reject'], r['reject']],
    'rows': [{'recording': sub, 'step': int(s), **dist(m[s], r[s])} for s in '3567'],
}
json.dump(res, open(f'{ROOT}/runica17/out/{sub}.json', 'w'))
print(
    f"RESULT {sub} ICA {res['unmix_rel']:.2e} {res['mix_rel']:.2e}, ICLabel {res['iclabel_changed']} of {res['components']}, rejected {res['rejected']}, "
    + ', '.join(
        f"step {x['step']} max {x['max_abs']:.2e} uV over {x['over_threshold'] / x['samples']:.1%}" for x in res['rows']
    ),
    flush=True,
)
