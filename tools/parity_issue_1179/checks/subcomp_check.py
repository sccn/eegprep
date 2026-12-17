"""Issue 1179, December 17, 2026: the back projection of pop_subcomp in double and in single precision, in NumPy,
against the three saved results (EEGLAB reference session, EEGLAB double precision session, EEGPrep on the EEGLAB input).

Usage: python subcomp_check.py sub-001 4,6
"""

import sys

import numpy as np

sys.path.insert(0, "/mnt/v1/arno/parity_ica/fix1179/dec17")
from errdist import read  # noqa: E402

REF = "/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat"
D = "/mnt/v1/arno/parity_ica/fix1179/dec17"
sub, rej = sys.argv[1], [int(c) - 1 for c in sys.argv[2].split(",")]
data, h = read(f"{REF}/{sub}_run-1_step4")
w = np.asarray(h["icaweights"], float) @ np.asarray(h["icasphere"], float)
winv = np.asarray(h["icawinv"], float)
keep = np.setdiff1d(np.arange(len(w)), rej)
double = (winv[:, keep] @ (w[keep] @ data.astype(np.float64))).astype(np.float32)
act32 = (w[keep] @ data.astype(np.float64)).astype(
    np.float32
)  # activations held as single, as eeg_checkset does with option_single = 1
single = winv[:, keep].astype(np.float32) @ act32  # MATLAB computes double * single in single precision
mixed = (winv[:, keep] @ act32.astype(np.float64)).astype(np.float32)  # single activations, product in double
files = {
    "EEGLAB reference session": f"{REF}/{sub}_run-1_step5",
    "EEGLAB double precision session": f"{D}/subcomp_double/{sub}_run-1_step5",
    "EEGPrep on the EEGLAB input": f"{D}/swapin/{sub}_run-1_step5",
}
for name, path in files.items():
    f, _ = read(path)
    for label, x in (
        ("NumPy all double", double),
        ("NumPy single activations and single product", single),
        ("NumPy single activations, double product", mixed),
    ):
        d = np.abs(x.astype(np.float64) - f.astype(np.float64))
        print(f"RESULT {sub} {name} against {label}: identical {np.mean(d == 0):.1%}, largest {d.max():.2e} uV")
