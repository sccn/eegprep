"""Port of Zapline-plus ``find_next_noisefreq`` (MIT, Marius Klug)."""

from __future__ import annotations

import numpy as np

from ._zapline import matlab_round

DEFAULT_LOWER_THRESHDIFF = 1.76091259055681  # 10*log10(1.5): 1.5 times the center power


def find_next_noisefreq(
    pxx: np.ndarray,
    f: np.ndarray,
    minfreq: float = 0.0,
    threshdiff: float = 5.0,
    winsizeHz: float = 3.0,
    maxfreq: float | None = None,
    lower_threshdiff: float = DEFAULT_LOWER_THRESHDIFF,
) -> tuple[float | None, float | None]:
    """Find the next noise frequency above ``minfreq`` in a log power spectrum.

    A window of ``winsizeHz`` slides over the channel-mean spectrum. A frequency
    is flagged when its power exceeds the window's center power (mean of the
    outer thirds) by ``threshdiff`` dB, and the flagged run ends when it falls
    below center + ``lower_threshdiff`` dB. The peak of the first complete run is
    returned.

    Args:
        pxx: Log power spectrum in dB, shaped ``(frequencies, channels)``.
        f: Frequencies in Hz.
        minfreq: Lower frequency of the search.
        threshdiff: Detection threshold above the center power, in dB.
        winsizeHz: Width of the sliding window in Hz.
        maxfreq: Upper frequency of the search; defaults to 85% of the highest frequency.
        lower_threshdiff: Threshold that ends a detected run, in dB.

    Returns:
        ``(noisefreq, threshold)``: the frequency in Hz and the detection
        threshold in dB, or ``(None, None)`` when nothing is found.
    """
    f = np.asarray(f, dtype=np.float64)
    if maxfreq is None:
        maxfreq = float(f.max()) * 0.85
    winsize = matlab_round(pxx.shape[0] / (f.max() - f.min()) * winsizeHz)
    half = matlab_round(winsize / 2)
    meandata = np.mean(pxx, axis=1)

    above, below = np.flatnonzero(f > minfreq), np.flatnonzero(f < maxfreq)
    if above.size == 0 or below.size == 0:
        return None, None  # MATLAB fails here; nothing lies in the search range.
    # 1-based indices, as in the MATLAB source.
    i_start = max(int(above[0]) + 1 + 1, half)
    i_end = min(int(below[-1]) + 1, len(f) - half)

    detectionstart = False
    detected = True
    i_startdetected = 0
    i_enddetected = 0
    threshfound = None
    for i in range(i_start - half, i_end - half + 2):
        thisdata = meandata[i - 1 : i - 1 + winsize]
        third = matlab_round(len(thisdata) / 3)
        center = float(np.mean(np.r_[thisdata[:third], thisdata[2 * third - 1 :]]))
        middle = thisdata[matlab_round(len(thisdata) / 2) - 1]
        thresh = center + threshdiff

        if not detected:
            detectednew = bool(middle > thresh)
            if detectednew:
                i_startdetected = matlab_round(i + (winsize - 1) / 2)
                threshfound = thresh
        else:
            detectednew = bool(middle > center + lower_threshdiff)
            i_enddetected = matlab_round(i + (winsize - 1) / 2)

        if not detectionstart and detected and not detectednew:
            detectionstart = True
        elif detectionstart and detected and not detectednew:
            peak = meandata[i_startdetected - 1 : i_enddetected].max()
            return float(f[np.flatnonzero(meandata == peak)[0]]), threshfound
        detected = detectednew
    return None, None
