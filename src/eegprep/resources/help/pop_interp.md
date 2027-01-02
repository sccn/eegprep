POP_INTERP - interpolate data channels.

Usage:

    EEGOUT = pop_interp(EEG, badchans, method, t_range)

Calling `pop_interp(EEG)` opens the interactive channel interpolation dialog.

If interpolation changes samples used to compute ICA, EEGPrep removes the decomposition and its component results. One warning lists the affected ICA channels. Restoring channels outside the ICA keeps it intact. Compute ICA and subtract unwanted components before interpolating, or compute ICA again afterward. The matching EEGLAB change is tracked in [issue 1476](https://github.com/sccn/eeglab/issues/1476).

Inputs:

- `EEG`: input EEG dataset.
- `badchans`: 1-based channel indices (channel 1 is the first channel), channel labels, or channel-location dictionaries.
- `method`: interpolation method. Defaults to `"spherical"`.
- `t_range`: inclusive `[start, end]` time range in seconds. Samples on `EEG.times` inside the range are interpolated; samples outside it stay unchanged, including epoched data. Omit it, or leave the dialog field empty, to interpolate the whole recording.

The EEGLAB develop branch keeps a scripted fourth argument since November 2026, and its GUI history holds the range, as in EEGPrep. Before, `pop_interp.m` discarded the range and interpolated the whole recording.

Interpolation methods:

- `spherical`: spherical interpolation.
- `sphericalKang`: Kang et al. spherical interpolation for epoched data.
- `invdist` or `v4`: biharmonic spline on the 2-D scalp positions (MATLAB `griddata` `'v4'`, named inverse distance in EEGLAB).
- `spacetime`: space-time interpolation.

Identical or collinear electrode positions raise `ValueError`. A planar layout, including a ring around the head, warns and spherical interpolation still runs. With three or more channels left to interpolate from, a collinear strip raises even when the filled-in channels sit off that strip. Two distinct source channels are not rejected for collinearity alone; the whole montage is still checked and can raise or warn. Two identical source channels raise. For `invdist` (`v4`), two source channels at the same 2-D position also raise `ValueError`, whereas EEGLAB averages them. `invdist` and `spacetime` do not warn on a planar layout. EEGLAB does not check these cases.

Leave at least one channel with a location out of the interpolation request or `pop_interp` raises `ValueError`.

Graphic interface:

- "Select from removed channels" uses channels stored as removed/non-data channels.
- "Select from data channels" selects currently present data channels.
- "Use specific channels of other dataset" selects missing channels from another dataset.
- "Use all channels from other dataset" uses all missing channels from another dataset.
- "Interpolation method" selects the interpolation method.
- "Time range [min max] (s)" limits continuous-data interpolation to a time range.

Output:

- `EEGOUT`: EEG dataset with selected channels interpolated.

See also: EEG_INTERP
