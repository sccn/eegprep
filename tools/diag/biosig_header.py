"""Temporary diagnostic for issue 1068: print the BioSig JSON headers that fail to parse on Windows."""

import copy
import json
import tempfile
from pathlib import Path

import biosig
import numpy as np

from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_writeeeg import pop_writeeeg

eeg = pop_loadset("sample_data/eeglab_data.set")
eeg = copy.deepcopy(eeg)
eeg["data"] = eeg["data"][:2, :256]
eeg["nbchan"], eeg["pnts"] = 2, 256
eeg["xmax"] = (eeg["pnts"] - 1) / eeg["srate"]
eeg["times"] = np.arange(eeg["pnts"]) / eeg["srate"] * 1000
eeg["chanlocs"] = eeg["chanlocs"][:2]
eeg["event"] = []
folder = Path(tempfile.mkdtemp())
for suffix in ("edf", "bdf", "gdf"):
    path = folder / f"sample.{suffix}"
    pop_writeeeg(eeg, path, "TYPE", suffix.upper())
    texts = [biosig.jsonheader(path.as_posix(), "utf-8") for _ in range(40)]
    distinct = sorted(set(texts), key=texts.index)
    print(f"== {suffix}: {len(distinct)} distinct headers in 40 reads")
    for text in distinct:
        try:
            json.loads(text, strict=False)
            status = "parses"
        except json.JSONDecodeError as err:
            status = f"fails: {err}"
        print(f"-- {texts.count(text)} reads, {status}")
        print(repr(text))
