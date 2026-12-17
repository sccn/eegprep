"""Issue 1182: is the chain the same from a cleaned dataset kept in memory and from its saved copy?

Run in a variant folder parent (``fix1179`` on jamming) with ``PYTHONPATH`` set
to the variant's ``src``: ``python savechain.py develop sub-002``. It cleans the
saved step 2 dataset, keeps the result, saves and reloads it, then runs the
rest of the parity pipeline on both copies without any further save.
"""

import copy
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

from eegprep import clean_artifacts, eeg_checkset_strict_mode, pop_epoch, pop_loadset, pop_rmbase, pop_saveset
from eegprep.functions.popfunc.eeg_interp import eeg_interp
from eegprep.functions.popfunc.eeg_picard import eeg_picard
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.plugins.ICLabel.eeg_icflag import eeg_icflag
from eegprep.plugins.ICLabel.iclabel import iclabel

FLAGS = np.array([[np.nan, np.nan], [0.9, 1.0], [0.9, 1.0]] + [[np.nan, np.nan]] * 4)
SIGN = 0x80000000
MAGNITUDE = 0x7FFFFFFF


def float32_steps(a, b):
    """Distance between two arrays in float32 steps, after rounding both to float32."""
    ordered = []
    for values in (a, b):
        bits = values.astype(np.float32).view("<u4").astype(np.int64)
        ordered.append(np.where(bits & SIGN, -(bits & MAGNITUDE), bits & MAGNITUDE))
    return np.abs(ordered[0] - ordered[1])


def report(label, a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        print(f"{label}: shapes differ {a.shape} {b.shape}")
        return
    largest = np.abs(a.astype(np.float64) - b.astype(np.float64)).max()
    steps = float32_steps(a, b)
    print(
        f"{label}: {a.dtype} in memory, {b.dtype} reloaded, largest difference {largest:.2e} microvolts, "
        f"as float32 {np.count_nonzero(steps):,} of {steps.size:,} samples differ, "
        f"{np.count_nonzero(steps > 1):,} by more than one step"
    )


def relative(x, y):
    return np.linalg.norm(x - y) / np.linalg.norm(y)


def rest_of_chain(eeg, full_chanlocs):
    eeg = eeg_picard(eeg)
    unmix = np.asarray(eeg["icaweights"], float) @ np.asarray(eeg["icasphere"], float)
    mix = np.asarray(eeg["icawinv"], float)
    eeg = iclabel(eeg)
    probs = np.array(eeg["etc"]["ic_classification"]["ICLabel"]["classifications"], float)
    eeg = eeg_icflag(eeg, FLAGS)
    reject = [i + 1 for i, flag in enumerate(eeg.get("reject", {}).get("gcompreject", [])) if flag]
    if reject:
        eeg = pop_subcomp(eeg, reject)
    removed = np.array(eeg["data"])
    eeg = eeg_interp(eeg, full_chanlocs)
    interpolated = np.array(eeg["data"])
    eeg, _ = pop_epoch(eeg, ["standard", "oddball", "oddball_with_reponse"], [-0.5, 1.0])
    eeg = pop_rmbase(eeg, [-500, 0])
    return {
        "unmix": unmix,
        "mix": mix,
        "probs": probs,
        "reject": reject,
        "removed": removed,
        "interpolated": interpolated,
        "final": np.array(eeg["data"]),
    }


def main():
    logging.disable(logging.CRITICAL)
    variant, recording = sys.argv[1:3]
    source = f"{variant}/python_eegprep/{recording}_run-1_step2.set"
    with eeg_checkset_strict_mode(False):
        eeg = pop_loadset(source)
        full = pop_loadset(source)
    eeg, *_ = clean_artifacts(
        eeg,
        FlatlineCriterion=5,
        ChannelCriterion=0.8,
        LineNoiseCriterion=4,
        Highpass=[0.25, 0.75],
        BurstCriterion=20,
        WindowCriterion=0.25,
        BurstRejection="on",
        Distance="Euclidian",
        WindowCriterionTolerances=[-np.inf, 7],
    )
    folder = Path(tempfile.mkdtemp(dir="."))
    pop_saveset(copy.deepcopy(eeg), str(folder / "cleaned.set"), savemode="twofiles")
    with eeg_checkset_strict_mode(False):
        reloaded = pop_loadset(str(folder / "cleaned.set"))
    report("after cleaning", eeg["data"], reloaded["data"])
    memory = rest_of_chain(eeg, list(full["chanlocs"]))
    disk = rest_of_chain(reloaded, list(full["chanlocs"]))
    print(
        f"Picard: unmixing {relative(memory['unmix'], disk['unmix']):.3e}, mixing {relative(memory['mix'], disk['mix']):.3e}"
    )
    changed = np.count_nonzero(memory["probs"].argmax(1) != disk["probs"].argmax(1))
    print(
        f"ICLabel: {changed} of {len(memory['probs'])} classes change, "
        f"largest probability difference {np.abs(memory['probs'] - disk['probs']).max():.2e}, "
        f"rejected {memory['reject']} and {disk['reject']}"
    )
    report("after component removal", memory["removed"], disk["removed"])
    report("after interpolation", memory["interpolated"], disk["interpolated"])
    report("after epoching and baseline removal", memory["final"], disk["final"])


if __name__ == "__main__":
    main()
