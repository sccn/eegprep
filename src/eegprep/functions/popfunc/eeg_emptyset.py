"""Create an empty EEGLAB-like EEG dataset."""

from __future__ import annotations

import numpy as np


def eeg_emptyset() -> dict:
    """Return an empty EEG dictionary with EEGLAB core fields."""
    return {
        "setname": "",
        "filename": "",
        "filepath": "",
        "subject": "",
        "group": "",
        "condition": "",
        "session": "",
        "comments": "",
        "nbchan": 0,
        "trials": 0,
        "pnts": 0,
        "srate": 0,
        "xmin": 0,
        "xmax": 0,
        "times": np.array([]),
        "data": np.array([]),
        "chanlocs": [],
        "urchanlocs": np.array([]),
        "ref": "common",
        "event": [],
        "urevent": np.array([]),
        "eventdescription": np.array([], dtype=object),
        "epoch": [],
        "epochdescription": np.array([], dtype=object),
        "history": "",
        "saved": "yes",
        "run": "",
        "icaact": np.array([]),
        "icawinv": np.array([]),
        "icasphere": np.array([]),
        "icaweights": np.array([]),
        "icachansind": np.array([], dtype=int),
        "chaninfo": {},
        "reject": {},
        "stats": {},
        "specdata": np.array([]),
        "specicaact": np.array([]),
        "splinefile": "",
        "icasplinefile": "",
        "dipfit": {},
        "datfile": "",
        "roi": {},
        "etc": {},
    }
