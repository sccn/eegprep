"""ZapLine core: fit and apply the line-noise spatial filter on one chunk.

ZapLine (de Cheveigne 2020) splits the data ``x`` into a smoothed part, which a
boxcar of one line period cancels at the line frequency and its harmonics, and
a residual ``r = x - smooth(x)``. Denoising source separation (DSS; de Cheveigne
and Simon 2008) finds the spatial components of the residual whose power is
most concentrated at the line frequency and its harmonics; the first few are
regressed out of the residual and the smoothed part is added back.

The steps follow the NoiseTools functions that Zapline-plus bundles
(``nt_smooth``, ``nt_pca``, ``nt_bias_fft``, ``nt_dss0``, ``nt_tsr``, by Alain
de Cheveigne) closely, including their numerical conventions (Hann window,
frame layout, column normalization, eigenvalue floors), so that results match
the MATLAB plugin. They are distributed with Zapline-plus under its MIT
License; see ``THIRD_PARTY_NOTICES.md``.

Data here are time-major, ``(samples, channels)``, as in the MATLAB code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter, welch

logger = logging.getLogger(__name__)

# Relative eigenvalue floors used by ZapLine's DSS and regression steps.
DSS_EIGENVALUE_FLOOR = 1e-9
REGRESSION_PCA_FLOOR = 1e-6
REGRESSION_EIGENVALUE_FLOOR = 1e-20
DEFAULT_NFFT = 1024
# Zapline-plus never removes more than (number of DSS components) / MAX_REMOVED_DIVISOR components.
MAX_REMOVED_DIVISOR = 5


@dataclass(frozen=True)
class ChunkFit:
    """Result of fitting ZapLine on one chunk."""

    n_removed: int
    scores: np.ndarray
    # Time-major factors of the removal: removed = (residual @ to_reference) @ weights.
    # to_reference is (channels, k) and weights (k, channels), k <= n_removed; k = 0 when n_removed == 0.
    to_reference: np.ndarray
    weights: np.ndarray

    @property
    def projector(self) -> np.ndarray:
        """``to_reference @ weights``: the (channels, channels) removal matrix."""
        return self.to_reference @ self.weights


def matlab_round(value: float) -> int:
    """Round half away from zero, as MATLAB ``round`` does."""
    return int(np.sign(value) * np.floor(abs(value) + 0.5))


def matlab_hanning(n: int) -> np.ndarray:
    """MATLAB ``hanning(n)``: symmetric Hann window without zero end points."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1, n + 1) / (n + 1))


def matlab_quantile(values: np.ndarray, q: float) -> float:
    """MATLAB ``quantile`` of a vector (midpoint plotting positions)."""
    return float(np.quantile(np.asarray(values, dtype=np.float64), q, method="hazen"))


def pwelch(data: np.ndarray, window_length: int, srate: float) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB ``pwelch(data, hanning(L), [], [], srate)`` for time-major data.

    Returns ``(pxx, f)`` with ``pxx`` shaped ``(frequencies, channels)``.
    """
    nfft = max(256, 1 << (int(window_length) - 1).bit_length())
    f, pxx = welch(
        data,
        fs=srate,
        window=matlab_hanning(window_length),
        nperseg=window_length,
        noverlap=window_length // 2,
        nfft=nfft,
        detrend=False,
        return_onesided=True,
        scaling="density",
        axis=0,
    )
    return pxx, f


def smooth(x: np.ndarray, period: float) -> np.ndarray:
    """Causal boxcar of ``period`` samples (fractional last tap), per channel.

    The first ``floor(period) + 1`` samples' mean is removed before filtering and
    added back afterwards, which keeps the start-up transient small.
    """
    integer = int(np.floor(period))
    if integer >= x.shape[0]:
        return np.broadcast_to(x.mean(axis=0), x.shape).copy()
    kernel = np.r_[np.ones(integer), period - integer] / period
    offset = x[: integer + 1].mean(axis=0)
    return lfilter(kernel, 1.0, x - offset, axis=0) + offset


def _eig_descending(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values, kind="stable")[::-1]
    return values[order], vectors[:, order]


def _bias_covariance(z: np.ndarray, fline: float, nfft: int) -> np.ndarray:
    """Covariance of ``z`` restricted to the FFT bins of ``fline`` and its harmonics."""
    n_harmonics = int(np.floor(0.5 / fline))
    half = np.zeros(nfft // 2 + 1)
    for harmonic in range(1, n_harmonics + 1):
        half[matlab_round(fline * harmonic * nfft + 0.5) - 1] = 1
    mask = np.r_[half, half[1:-1][::-1]]
    window = matlab_hanning(nfft)[:, None]
    n_samples = z.shape[0]
    hop = nfft // 2
    n_frames = int(np.ceil((n_samples - hop) / hop))
    biased = np.zeros((z.shape[1], z.shape[1]))
    # One frame at a time keeps memory at one frame's spectrum instead of a multiple of the chunk.
    for k in range(n_frames):
        start = min(k * hop, n_samples - nfft)
        spectrum = np.fft.fft(z[start : start + nfft] * window, axis=0) * mask[:, None]
        biased += np.real(spectrum.conj().T @ spectrum)
    return biased


def _dss(c0: np.ndarray, c1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return DSS unmixing matrix (columns) and the bias/baseline power score per component."""
    values0, vectors0 = _eig_descending(c0)
    keep = values0 / values0[0] > DSS_EIGENVALUE_FLOOR
    values0, vectors0 = np.abs(values0[keep]), vectors0[:, keep]
    whitener = vectors0 / np.sqrt(values0)
    c2 = whitener.T @ c1 @ whitener
    values2, vectors2 = _eig_descending(c2)
    vectors2 = vectors2[:, values2 / values2[0] > DSS_EIGENVALUE_FLOOR]
    todss = whitener @ vectors2
    todss = todss / np.sqrt(np.diag(todss.T @ c0 @ todss))
    power0 = np.sqrt(np.sum((c0.T @ todss) ** 2, axis=0))
    power1 = np.sqrt(np.sum((c1.T @ todss) ** 2, axis=0))
    return todss, power1 / power0


def _unit_columns(x: np.ndarray) -> np.ndarray:
    """Per-column factor that scales each column to unit mean square (0 for zero columns)."""
    power = np.sum(x**2, axis=0) / x.shape[0]
    factor = np.zeros_like(power)
    factor[power > 0] = power[power > 0] ** -0.5
    return factor


def _regression_factors(residual: np.ndarray, unmixing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factors ``(to_ref, coefficients)`` of the least-squares fit of the residual by its noise components.

    ``residual`` is zero-mean per channel; the noise components are ``residual @ unmixing``.
    ``residual @ to_ref`` is the normalized reference (``nt_tsr``'s ``ref`` after
    ``nt_normcol``, ``nt_pca`` and ``nt_normcol``) and ``coefficients`` the
    regression weights (``nt_regcov``), so the fit is ``(residual @ to_ref) @ coefficients``.
    """
    n_samples = residual.shape[0]
    to_ref = unmixing * _unit_columns(residual @ unmixing)
    reference = residual @ to_ref
    values, vectors = _eig_descending(reference.T @ reference)
    vectors = vectors[:, values / values[0] > REGRESSION_PCA_FLOOR]
    to_ref = to_ref @ vectors
    to_ref = to_ref * _unit_columns(residual @ to_ref)
    reference = residual @ to_ref
    cref = reference.T @ reference / n_samples
    cxref = residual.T @ reference / n_samples
    values, vectors = _eig_descending(cref)
    keep = values / values.max() > REGRESSION_EIGENVALUE_FLOOR
    values, vectors = values[keep], vectors[:, keep]
    coefficients = vectors @ ((vectors.T @ cxref.T) / values[:, None])
    return to_ref, coefficients


def outlier_count(scores: np.ndarray, sigma: float) -> int:
    """Number of scores flagged by the iterative mean + sigma * SD outlier rule.

    Port of Zapline-plus ``iterative_outlier_removal`` (MIT, Marius Klug).
    """
    values = np.asarray(scores, dtype=np.float64)

    def threshold_of(v: np.ndarray) -> float:
        if v.size == 0:
            return np.nan
        spread = float(np.std(v, ddof=1)) if v.size > 1 else 0.0
        return float(np.mean(v)) + sigma * spread

    previous = float(values.max())
    threshold = threshold_of(values)
    n_removed = 0
    while threshold < previous:
        flagged = values > threshold
        values = values[~flagged]
        n_removed += int(flagged.sum())
        previous = threshold
        threshold = threshold_of(values)
    return n_removed


def smoothing_period(fline: float) -> float:
    """Boxcar length in samples for a noise frequency normalized by the sampling rate (MATLAB ``1/fline``)."""
    return 1 / fline


def fit_chunk(
    chunk: np.ndarray,
    fline: float,
    nremove: int,
    nkeep: int,
    adaptive: bool,
    sigma: float,
) -> ChunkFit:
    """Fit ZapLine on a time-major chunk without flat channels.

    ``fline`` is the noise frequency divided by the sampling rate; the residual
    is taken with ``smoothing_period(fline)``, the value stored in the report.
    ``nremove`` is the fixed number of components, or the minimum when ``adaptive``.
    """
    if fline > 0.5:
        raise ValueError("fline should be less than Nyquist")
    n_samples = chunk.shape[0]
    nfft = DEFAULT_NFFT
    if n_samples < nfft:
        # MATLAB uses nfft = n_samples and fails on an odd count; use the even one below.
        nfft = n_samples - n_samples % 2
        logger.warning("reducing nfft to %d", nfft)
    residual = chunk - smooth(chunk, smoothing_period(fline))
    values, vectors = _eig_descending(residual.T @ residual)
    rotation = vectors[:, : min(nkeep, vectors.shape[1])]
    components = residual @ rotation
    todss, scores = _dss(components.T @ components, _bias_covariance(components, fline, nfft))

    if adaptive:
        found = outlier_count(scores, sigma)
        if found < nremove:
            logger.info("Fixed nremove (%d) is larger than adaptive nremove, using fixed nremove!", nremove)
        else:
            nremove = found
        cap = matlab_round(len(scores) / MAX_REMOVED_DIVISOR)
        if nremove > len(scores) / MAX_REMOVED_DIVISOR:
            logger.info("Nremove is larger than 1/5th of the components, using that (%d)!", cap)
            nremove = cap

    n_channels = chunk.shape[1]
    if nremove <= 0:
        return ChunkFit(0, scores, np.zeros((n_channels, 0)), np.zeros((0, n_channels)))
    centered = residual - residual.mean(axis=0)
    to_reference, weights = _regression_factors(centered, rotation @ todss[:, :nremove])
    return ChunkFit(int(nremove), scores, to_reference, weights)


def _smoothed_and_residual(chunk: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    smoothed = smooth(chunk, period)
    residual = chunk - smoothed
    return smoothed, residual - residual.mean(axis=0)


def apply_chunk(chunk: np.ndarray, period: float, projector: np.ndarray) -> np.ndarray:
    """Apply a fitted chunk filter, given as one removal matrix, to time-major data.

    ``y = s + (r - mean(r)) - (r - mean(r)) @ projector`` with ``s = smooth(x, period)``
    and ``r = x - s``.
    """
    smoothed, residual = _smoothed_and_residual(chunk, period)
    return smoothed + residual - residual @ projector


def apply_chunk_factors(chunk: np.ndarray, period: float, to_reference: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply a fitted chunk filter, given as its two factors, to time-major data.

    ``y = s + (r - mean(r)) - ((r - mean(r)) @ to_reference) @ weights``; the fit uses this form.
    """
    smoothed, residual = _smoothed_and_residual(chunk, period)
    return smoothed + residual - (residual @ to_reference) @ weights
