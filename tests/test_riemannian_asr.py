"""Riemannian ASR geometry and processing."""

import numpy as np
import pytest

from eegprep.functions.miscfunc.misc import finite_matmul
from eegprep.functions.miscfunc.pinv import pinv
from eegprep.plugins.clean_rawdata.asr_calibrate_r import _block_outer_sums, asr_calibrate_r
from eegprep.plugins.clean_rawdata.asr_process_r import asr_process_r
from eegprep.plugins.clean_rawdata.clean_asr import clean_asr
from eegprep.plugins.clean_rawdata.private.riemann import (
    asr_subspace_reconstruction,
    rasr_nonlinear_eigenspace,
    spd_geodesic_midpoint,
)
from tests.fixtures import DROPPED_NULL_RECONSTRUCTION_GAP, create_test_eeg

MAX_STABLE_RECONSTRUCTION_NORM = 2.0
# Inverting a rejected row's roundoff singular value scales the reconstruction by about 1e13.
MAX_REJECTED_ROW_RECONSTRUCTION_NORM = 100.0
REJECTED_ROW_SEARCH_SEEDS = 64


def test_spd_geodesic_midpoint_of_diagonal_matrices_is_geometric_mean():
    left = np.diag([1.0, 4.0, 9.0])
    right = np.diag([4.0, 4.0, 1.0])

    midpoint = spd_geodesic_midpoint(left, right)

    np.testing.assert_allclose(midpoint, np.diag([2.0, 4.0, 3.0]), atol=1e-8)
    np.testing.assert_allclose(spd_geodesic_midpoint(left, left), left, atol=1e-8)
    np.testing.assert_allclose(midpoint, spd_geodesic_midpoint(right, left), atol=1e-8)


def test_nonlinear_eigenspace_is_eigenbasis_of_shifted_covariance():
    rng = np.random.default_rng(1)
    factor = rng.normal(size=(5, 5))
    covariance = factor @ factor.T + np.eye(5)

    vectors, values = rasr_nonlinear_eigenspace(covariance, 5)
    solved = np.linalg.solve(covariance, np.ones(5))
    operator = covariance + np.diag(solved)
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (operator + operator.T))

    np.testing.assert_allclose(np.sort(np.diag(values)), eigenvalues, atol=1e-8)
    for index in range(5):
        sign = np.sign(np.dot(vectors[:, index], eigenvectors[:, index])) or 1.0
        np.testing.assert_allclose(vectors[:, index], sign * eigenvectors[:, index], atol=1e-8)


def test_reconstruction_drops_a_singular_value_below_the_matlab_cutoff():
    channels = 62
    mixing = _spectrum_mixing(channels, 2e-13)
    observed = np.linalg.svd(mixing, compute_uv=False)
    cutoff = channels * np.spacing(observed[0])
    numpy_cutoff = 1e-15 * observed[0]
    assert observed[-1] < cutoff
    assert observed[-1] > numpy_cutoff

    reconstructed = asr_subspace_reconstruction(mixing, np.eye(channels), np.ones(channels, dtype=bool))

    # Inverting this component reproduces the identity and coefficients near 1e13.
    assert np.linalg.norm(reconstructed, 2) < MAX_STABLE_RECONSTRUCTION_NORM
    assert np.linalg.norm(reconstructed - np.eye(channels), 2) > DROPPED_NULL_RECONSTRUCTION_GAP


def test_reconstruction_keeps_a_singular_value_above_the_matlab_cutoff():
    channels = 62
    mixing = _spectrum_mixing(channels, 5e-13)
    observed = np.linalg.svd(mixing, compute_uv=False)
    cutoff = channels * np.spacing(observed[0])
    scipy_cutoff = channels * np.finfo(float).eps * observed[0]
    assert observed[-1] > cutoff
    assert observed[-1] < scipy_cutoff

    reconstructed = asr_subspace_reconstruction(mixing, np.eye(channels), np.ones(channels, dtype=bool))

    # Keeping the component reproduces the identity up to the conditioning of sigma_min.
    assert np.linalg.norm(reconstructed - np.eye(channels), 2) < 0.2


def _spectrum_mixing(channels, smallest):
    singular_values = np.linspace(45.11, 1.42, channels)
    singular_values[-1] = smallest
    left, _ = np.linalg.qr(np.random.default_rng(306).standard_normal((channels, channels)))
    right, _ = np.linalg.qr(np.random.default_rng(457).standard_normal((channels, channels)))
    return left @ np.diag(singular_values) @ right


def test_reconstruction_is_invariant_to_eigenvector_sign_flips():
    rng = np.random.default_rng(2)
    mixing = rng.normal(size=(4, 4))
    basis, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    keep = np.array([True, True, False, False])

    original = asr_subspace_reconstruction(mixing, basis, keep)
    flipped = asr_subspace_reconstruction(mixing, basis @ np.diag([1.0, -1.0, -1.0, 1.0]), keep)

    np.testing.assert_allclose(original, flipped, atol=1e-8)


def test_reconstruction_ignores_the_singular_value_of_a_rejected_row():
    """A rejected direction leaves an exactly zero row in ``keep .* (V' * M)``.

    That row's singular value is 0 in exact arithmetic. Some LAPACK builds
    return it near ``27 * eps(s_max)``, which is also pinv's cutoff, so it can
    land just above the cutoff and be inverted. LAPACK builds that always keep
    it below the cutoff cannot show the defect, and the test skips there.
    """
    for seed in range(REJECTED_ROW_SEARCH_SEEDS):
        mixing, basis, keep = _one_rejected_direction(seed)
        if _pinv_inverts_a_zeroed_row(mixing, basis, keep):
            break
    else:
        pytest.skip("this LAPACK keeps the zeroed row's singular value at or below pinv's cutoff")
    kept_rows = finite_matmul(basis.T, mixing)[keep]
    # pinv of a full-row-rank block B is B' (B B')^-1; no singular-value cutoff is involved.
    kept_inverse = np.zeros((keep.size, keep.size))
    kept_inverse[:, keep] = np.linalg.solve(finite_matmul(kept_rows, kept_rows.T), kept_rows).T
    expected = finite_matmul(finite_matmul(mixing, kept_inverse), basis.T)

    reconstructed = asr_subspace_reconstruction(mixing, basis, keep)

    assert np.linalg.norm(reconstructed, 2) < MAX_REJECTED_ROW_RECONSTRUCTION_NORM
    np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=1e-10 * np.linalg.norm(expected, 2))


@pytest.mark.parametrize('rejected', [0, 1, 4, 9, 27])
def test_reconstruction_matches_the_masked_pinv_when_pinv_drops_the_zeroed_rows(rejected):
    """Where ``M * pinv(keep .* (V' * M)) * V'`` is sound, the result does not change."""
    compared = 0
    for seed in range(10):
        mixing, basis, keep = _well_conditioned_case(seed, rejected)
        if _pinv_inverts_a_zeroed_row(mixing, basis, keep):
            continue
        masked = finite_matmul(basis.T, mixing) * keep[:, None]
        expected = finite_matmul(finite_matmul(mixing, pinv(masked)), basis.T)

        reconstructed = asr_subspace_reconstruction(mixing, basis, keep)

        np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=1e-12 * np.linalg.norm(expected, 2))
        compared += 1
    assert compared >= 5


def _one_rejected_direction(seed):
    """27 channels, the first direction rejected, and the 26 kept rows of ``V' * M`` well conditioned.

    The kept singular values lie in [31.8, 31.9], so pinv's cutoff is
    ``27 * eps(31.9) = 9.59e-14``. The rejected row holds arbitrary values; the
    mask zeroes it.
    """
    channels = 27
    kept = channels - 1
    rng = np.random.default_rng(seed)
    left, _ = np.linalg.qr(rng.standard_normal((kept, kept)))
    right, _ = np.linalg.qr(rng.standard_normal((channels, kept)))
    projected = 6.0 * rng.standard_normal((channels, channels))
    projected[1:] = finite_matmul(left * (31.9 - 0.1 * rng.uniform(size=kept)), right.T)
    basis, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    return finite_matmul(basis, projected), basis, np.arange(channels) > 0


def _well_conditioned_case(seed, rejected, channels=27):
    """Mixing with singular values 28.8 to 1.89; the ``rejected`` largest-variance directions are dropped."""
    rng = np.random.default_rng(seed)
    left, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    right, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    basis, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    mixing = finite_matmul(left * np.linspace(28.8, 1.89, channels), right.T)
    return mixing, basis, np.arange(channels) < channels - rejected


def _pinv_inverts_a_zeroed_row(mixing, basis, keep):
    """Whether pinv, given ``keep .* (V' * M)``, keeps more singular values than there are kept rows."""
    masked = finite_matmul(basis.T, mixing) * keep[:, None]
    # The SVD call and cutoff of eegprep's pinv.
    singular_values = np.linalg.svd(masked, full_matrices=False)[1]
    cutoff = max(masked.shape) * np.spacing(singular_values[0])
    return np.count_nonzero(singular_values > cutoff) > np.count_nonzero(keep)


def test_block_outer_sums_repeat_the_tail_sample():
    data = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
        ]
    )

    totals = _block_outer_sums(data, 2)

    expected = np.array(
        [
            [[5.0, 2.0], [2.0, 1.0]],
            [[25.0, 4.0], [4.0, 1.0]],
            [[50.0, 0.0], [0.0, 0.0]],
        ]
    )
    np.testing.assert_allclose(totals, expected)


def _bursty_eeg():
    eeg = create_test_eeg(n_channels=4, n_samples=2048, srate=128.0)
    time = np.arange(2048) / 128.0
    rng = np.random.default_rng(443)
    data = np.vstack([(1.0 + 0.05 * channel) * np.sin(2 * np.pi * 10 * time) for channel in range(4)])
    data += 0.05 * rng.standard_normal(data.shape)
    data[:, 800:1000] += 40.0
    eeg['data'] = data
    return eeg


def test_clean_asr_riemannian_repairs_burst_and_differs_from_euclidean_and_calib():
    eeg = _bursty_eeg()
    original = eeg['data'].copy()
    burst = slice(800, 1000)

    riemannian = clean_asr(eeg, cutoff=5, ref_maxbadchannels='off', useriemannian=True)
    euclidean = clean_asr(eeg, cutoff=5, ref_maxbadchannels='off', useriemannian=False)
    calib = clean_asr(eeg, cutoff=5, ref_maxbadchannels='off', useriemannian='calib')

    np.testing.assert_array_equal(eeg['data'], original)
    assert riemannian['data'].shape == original.shape
    assert np.isfinite(riemannian['data']).all()
    assert np.linalg.norm(riemannian['data'][:, burst]) < 0.5 * np.linalg.norm(original[:, burst])
    assert not np.allclose(riemannian['data'], euclidean['data'])
    assert not np.allclose(riemannian['data'], calib['data'])


def test_clean_asr_rejects_unknown_useriemannian_value():
    eeg = _bursty_eeg()
    with pytest.raises(ValueError, match='useriemannian'):
        clean_asr(eeg, ref_maxbadchannels='off', useriemannian='sideways')


def test_carried_covariance_changes_the_next_chunk():
    eeg = _bursty_eeg()
    state = asr_calibrate_r(eeg['data'], eeg['srate'], cutoff=5, maxmem=64)
    channels = eeg['data'].shape[0]
    near = dict(state)
    far = dict(state)
    near['cov'] = np.eye(channels) * 1e-2
    far['cov'] = np.eye(channels) * 1e3
    kwargs = {'window_len': 0.5, 'step_size': 16, 'max_dims': 1.0, 'max_mem': 64}

    cleaned_near, updated = asr_process_r(eeg['data'], eeg['srate'], near, **kwargs)
    cleaned_far, _ = asr_process_r(eeg['data'], eeg['srate'], far, **kwargs)

    assert updated['cov'].shape == (channels, channels)
    assert np.allclose(updated['cov'], updated['cov'].T)
    assert not np.allclose(cleaned_near, cleaned_far)


def test_process_r_updates_final_sample_when_length_mod_step_is_one():
    """The chunk uses one reconstruction, so the last sample matches the one before it.

    ``asr_process_r.m:167`` clamps an update onto sample ``n`` when
    ``n % step == 1``. Length 33 and step 8 is that case. The two samples are
    the same matrix-vector product; the gap bound is 8 ulps of the input.
    Leaving the last sample raw misses by O(1).
    """
    channels, samples, step = 2, 33, 8
    data = np.ones((channels, samples))
    data[1, :] = -3.0
    state = {
        "M": np.eye(channels),
        "T": np.zeros((channels, channels)),
        "B": np.array([1.0]),
        "A": np.array([1.0]),
        "carry": None,
        "cov": None,
        "last_R": None,
        "last_trivial": True,
    }
    cleaned, _state = asr_process_r(
        data,
        200.0,
        state,
        window_len=0.5,
        lookahead=0.0,
        step_size=step,
        max_dims=1.0,
        max_mem=64,
    )
    limit = 8 * np.finfo(np.float64).eps * float(np.max(np.abs(data)))
    np.testing.assert_allclose(cleaned[:, -1], cleaned[:, -2], rtol=0.0, atol=limit)
    assert float(np.max(np.abs(cleaned[:, -1] - data[:, -1]))) > 1.0
