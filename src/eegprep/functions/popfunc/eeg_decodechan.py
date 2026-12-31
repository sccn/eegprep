"""EEG channel decoding functions."""

import numpy as np

from eegprep.functions.miscfunc.matlab_inputs import cell_items, is_cell
from eegprep.functions.popfunc._chanutils import chanlocs_as_list


def eeg_decodechan(
    chanlocs,
    chanstr,
    field="labels",
    ignoremissing=False,
):
    """Resolve channel identifiers to 0-based indices and labels.

    Supports:
      - chanlocs as a list-like of dicts, a struct array, or a dict with key "chanlocs".
      - chanstr as an iterable of strings/integers, a MATLAB cell, or a space-separated string.
      - Matching on the specified field (e.g., "labels" or "type").
      - Numeric 0-based indices as input (returned directly after validation).
      - Empty chanlocs with purely numeric input (indices passthrough).

    Parameters
    ----------
    chanlocs : list of dict or dict
        Channel locations or {'chanlocs': [...]}
    chanstr : iterable or str
        In a sequence or MATLAB cell, strings match the requested field.
        With the default field, ``["5"]`` matches label ``"5"`` and ``[5]``
        selects the sixth channel. In a standalone string, square brackets
        are ignored and whitespace separates words. Words are zero-based
        indices only when each consists entirely of digits. Otherwise every word,
        including digits, is matched against the requested field.
    field : str, optional
        Field to match on (default 'labels')
    ignoremissing : bool, optional
        Ignore missing channels (default False)

    Returns
    -------
    chaninds : list
        Sorted list of 0-based indices
    chanlist_out : list
        List of labels/types from chanlocs for those indices or indices if empty
    """
    if isinstance(chanlocs, dict) and "chanlocs" in chanlocs:
        chanlocs = chanlocs["chanlocs"]
    if isinstance(chanlocs, np.ndarray):
        chanlocs = chanlocs_as_list(chanlocs)

    # Basic indexability check
    if not hasattr(chanlocs, "__len__") or not hasattr(chanlocs, "__getitem__"):
        raise TypeError("chanlocs must be an indexable sequence of dictionaries or {'chanlocs': [...]}")

    nchan = len(chanlocs)

    if isinstance(chanstr, str):
        tokens = chanstr.replace("[", "").replace("]", "").split()
        seq = [int(token) for token in tokens] if all(token.isdigit() for token in tokens) else tokens
    elif is_cell(chanstr) or isinstance(chanstr, np.ndarray):
        seq = _channel_names(chanstr)
    else:
        try:
            seq = list(chanstr)
        except Exception as e:
            raise TypeError("chanstr must be an iterable of strings/integers") from e

    numeric_req = []
    nonnum_req = []
    for x in seq:
        if isinstance(x, (int, np.integer)) or (isinstance(x, float) and x.is_integer()):
            numeric_req.append(int(x))
        else:
            nonnum_req.append(str(x).strip())

    # Case 1: purely numeric input → treat as 0-based indices
    if len(nonnum_req) == 0:
        chaninds = sorted(int(i) for i in numeric_req)
        if nchan == 0:
            # passthrough when chanlocs is empty
            return chaninds, chaninds[:]
        if any(i < 0 or i >= nchan for i in chaninds):
            raise ValueError("Channel index out of range")
        chanlist_out = [str(chanlocs[i][field]) for i in chaninds]
        return chaninds, chanlist_out

    # Case 2: name/type matching (optionally mixed with numeric indices)
    # Start with validated numeric indices (if any)
    chaninds = []
    if numeric_req:
        if nchan == 0:
            # cannot validate numbers without chanlocs
            raise ValueError("Numeric indices cannot be validated because chanlocs is empty")
        if any(i < 0 or i >= nchan for i in numeric_req):
            raise ValueError("Channel index out of range")
        chaninds.extend(int(i) for i in numeric_req)

    if nchan == 0:
        # Nothing to match against
        if ignoremissing:
            chaninds = sorted(set(chaninds))
            return chaninds, chaninds[:]
        raise ValueError("chanlocs is empty; cannot resolve non-numeric channel names")

    try:
        alllabs = [str(c[field]).strip().lower() for c in chanlocs]
    except Exception as e:
        raise ValueError(f"Field '{field}' not found in chanlocs dictionaries") from e

    # Match each requested name (case-insensitive), keep duplicates if any
    for name in (s.lower().strip() for s in nonnum_req):
        matches = [i for i, lab in enumerate(alllabs) if lab == name]
        if matches:
            chaninds.extend(matches)
        elif not ignoremissing:
            raise ValueError(f"Channel '{name}' not found")

    # Final validations and outputs
    if any(i < 0 or i >= nchan for i in chaninds):
        raise ValueError("Channel index out of range")

    chaninds = sorted(chaninds)
    chanlist_out = [str(chanlocs[i][field]) for i in chaninds]
    return chaninds, chanlist_out


def _channel_names(chanstr):
    if is_cell(chanstr):
        items = cell_items(chanstr)
    else:
        items = list(np.asarray(chanstr).reshape(-1))
    if len(items) == 1 and isinstance(items[0], (list, tuple, np.ndarray)) and not isinstance(items[0], str):
        return _channel_names(items[0])
    return items
