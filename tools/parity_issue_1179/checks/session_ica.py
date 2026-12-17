"""ICA and ICLabel of the single precision EEGLAB session (matl_session.m) against the parity reference.

Run in ``fix1179`` on jamming: ``python session_ica.py sub-001 sub-002 sub-009``.
Components are paired by the absolute correlation of their scalp maps.
"""

import sys

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

REFERENCE = "/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat"

for recording in sys.argv[1:]:
    header = loadmat(f"{REFERENCE}/{recording}_run-1_step4.set", simplify_cells=True)
    header = header.get("EEG", header)
    unmix_ref = np.asarray(header["icaweights"], float) @ np.asarray(header["icasphere"], float)
    mix_ref = np.asarray(header["icawinv"], float)
    session = loadmat(f"mat_session/{recording}/ica.mat")
    unmix, mix, probs = (np.asarray(session[name], float) for name in ("u", "m", "probs"))
    correlation = (mix_ref / np.linalg.norm(mix_ref, axis=0)).T @ (mix / np.linalg.norm(mix, axis=0))
    rows, columns = linear_sum_assignment(-np.abs(correlation))
    sign = np.sign(correlation[rows, columns])
    unmix = unmix[columns] * sign[:, None]
    mix = mix[:, columns] * sign[None, :]
    labels = np.load(f"develop/labels/matlab-{recording}.npy")
    changed = np.count_nonzero(probs[columns].argmax(1) != labels.argmax(1))
    print(
        f"{recording}: same order {np.array_equal(columns, rows)}, "
        f"unmixing {np.linalg.norm(unmix - unmix_ref) / np.linalg.norm(unmix_ref):.3e}, "
        f"mixing {np.linalg.norm(mix - mix_ref) / np.linalg.norm(mix_ref):.3e}, "
        f"ICLabel classes changed {changed} of {len(labels)}, "
        f"largest probability change {np.abs(probs[columns] - labels).max():.2e}"
    )
