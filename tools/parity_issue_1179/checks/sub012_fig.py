"""sub-012 (issue 1179): amplitude over time before cleaning, and the samples each program keeps. Writes sub012.json."""

import json
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, "/mnt/v1/arno/parity_ica/fix1179/dec17")
from errdist import read  # noqa: E402

REF = "/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat"
PY = "/mnt/v1/arno/parity_ica/fix1179/develop/python_eegprep"
d, h = read(f"{REF}/sub-012_run-1_step2")
fs = int(h["srate"])
x = d.astype(float)
n = x.shape[1] // fs
sd = x[:, : n * fs].reshape(len(x), n, fs).std(2)
out = {
    "seconds": n,
    "median_sd_per_second": np.median(sd, 0).tolist(),
    "max_sd_per_second": sd.max(0).tolist(),
    "events_s": [float(e["latency"]) / fs for e in h["event"]],
    "last_changing_sample_s": float((np.flatnonzero(np.abs(np.diff(x, axis=1)).max(0) > 0).max() + 1) / fs),
}
for name, root in (("eeglab", REF), ("eegprep", PY)):
    s = loadmat(f"{root}/sub-012_run-1_step3.set", simplify_cells=True)
    s = s.get("EEG", s)
    mask = np.asarray(s["etc"]["clean_sample_mask"]).astype(bool).ravel()
    d3 = np.fromfile(f"{root}/sub-012_run-1_step3.fdt", dtype="<f4")
    out[name] = {
        "kept_samples": int(mask.sum()),
        "mask_length": int(mask.size),
        "kept_per_second": mask[: n * fs].reshape(n, fs).mean(1).tolist(),
        "first_kept_s": float(np.flatnonzero(mask)[0] / fs),
        "kept_before_96s": int(mask[: 96 * fs].sum()),
        "largest_abs_after_cleaning": float(np.abs(d3).max()),
    }
    print(name, {k: v for k, v in out[name].items() if k != "kept_per_second"})
json.dump(out, open("/mnt/v1/arno/parity_ica/fix1179/dec17/sub012.json", "w"))
print("signal ends at", out["last_changing_sample_s"], "s of", n)
