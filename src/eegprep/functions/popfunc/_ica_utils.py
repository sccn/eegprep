import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import _refresh_icaact, option_scaleicarms
from eegprep.functions.adminfunc.eeg_options import apply_option_single, rounds_to_single
from eegprep.functions.miscfunc.misc import finite_matmul, finite_pinv
from eegprep.functions.miscfunc.pinv import pinv


_ICA_REJECTION_FIELDS = (
    "icarejjp",
    "icarejkurt",
    "icarejmanual",
    "icarejthresh",
    "icarejconst",
    "icarejfreq",
    "icarejjpE",
    "icarejkurtE",
    "icarejmanualE",
    "icarejthreshE",
    "icarejconstE",
    "icarejfreqE",
)
_ICA_STATS_FIELDS = (
    "icajp",
    "icajpE",
    "icakurt",
    "icakurtE",
    "compenta",
    "compentr",
    "compkurta",
    "compkurtr",
    "compkurtdist",
)


def clear_ica(EEG: dict) -> None:
    """Remove the decomposition and its component results in place."""
    for key in ("icaweights", "icasphere", "icawinv", "icaact", "specicaact"):
        EEG[key] = np.array([])
    EEG["icachansind"] = np.array([], dtype=int)
    if isinstance(EEG.get("chaninfo"), dict):
        EEG["chaninfo"]["icachansind"] = EEG["icachansind"]
    reject = EEG.get("reject")
    if isinstance(reject, dict):
        reject["gcompreject"] = np.array([])
        for key in _ICA_REJECTION_FIELDS:
            if key in reject:
                reject[key] = np.array([])
    stats = EEG.get("stats")
    if isinstance(stats, dict):
        for key in _ICA_STATS_FIELDS:
            if key in stats:
                stats[key] = np.array([])
    if isinstance(EEG.get("etc"), dict):
        EEG["etc"].pop("ic_classification", None)
    dipfit = EEG.get("dipfit")
    if isinstance(dipfit, dict) and "model" in dipfit:
        dipfit["model"] = []


def flatten_ica_data(data):
    """Flatten channel-major EEG data using EEGLAB/MATLAB epoch ordering."""
    array = np.asarray(data)
    return array.reshape(array.shape[0], -1, order="F")


def reshape_ica_activations(data, pnts, trials):
    """Reshape activations to components by points, and by trials when epoched.

    ``eeg_picard.m:9`` and ``eeg_checkset.m:1032`` reshape to
    ``(components, pnts, trials)``. That drops a trailing singleton when
    ``trials == 1``. ``eeg_checkset.m:1064`` restores the third axis only
    when ``trials > 1``.
    """
    array = np.asarray(data)
    pnts = int(pnts)
    trials = int(trials)
    if trials == 1:
        return array.reshape(array.shape[0], pnts, order="F")
    return array.reshape(array.shape[0], pnts, trials, order="F")


def finalize_ica_fields(EEG, *, sortcomps='off', posact='off'):
    """Apply optional component sorting and sign normalization to ICA fields.

    Operates in place on ``EEG['icaact']``, ``EEG['icaweights']``, and
    ``EEG['icawinv']`` and returns ``EEG``. Shared by the runica, AMICA, and
    Picard backends so the post-decomposition behavior stays identical.
    """
    EEG['icawinv'] = finite_pinv(finite_matmul(EEG['icaweights'], EEG['icasphere']), solver=pinv)

    # Optionally sort components by mean descending activation variance
    if sortcomps in ('on', True):
        icaact_2d = flatten_ica_data(EEG['icaact'])
        # Compute variance metric: sum(icawinv^2) .* sum(icaact^2)
        variance_metric = np.sum(EEG['icawinv'] ** 2, axis=0) * np.sum(icaact_2d**2, axis=1)
        windex = np.argsort(variance_metric)[::-1]
        # Reorder components
        EEG['icaact'] = EEG['icaact'][windex]
        EEG['icaweights'] = EEG['icaweights'][windex, :]
        EEG['icawinv'] = EEG['icawinv'][:, windex]

    # Optionally normalize components using the same rule as runica()
    if posact in ('on', True):
        icaact_2d = flatten_ica_data(EEG['icaact'])
        ix = np.argmax(np.abs(icaact_2d), axis=1)
        ncomps = EEG['icaact'].shape[0]

        for r in range(ncomps):
            if np.sign(icaact_2d[r, ix[r]]) < 0:
                # A sign flip commutes through the factorization, so negate the
                # matching row of icaweights and column of icawinv directly. This
                # preserves the invariants icawinv == pinv(icaweights @ icasphere)
                # and icaact == icaweights @ icasphere @ data, leaving icasphere
                # untouched.
                EEG['icaact'][r, ...] = -EEG['icaact'][r, ...]
                EEG['icawinv'][:, r] = -EEG['icawinv'][:, r]
                EEG['icaweights'][r, :] = -EEG['icaweights'][r, :]

    EEG['icawinv'] = finite_pinv(finite_matmul(EEG['icaweights'], EEG['icasphere']), solver=pinv)
    return EEG


def scale_ica_to_rms_microvolt(EEG):
    """Scale each component so its mixing column has RMS 1.

    EEGLAB applies this in ``eeg_checkset`` when ``option_scaleicarms`` is on,
    including when a dataset is saved. ICLabel reads the scaled activations
    and topography, so the decomposition is scaled before it is returned.
    The pre-scale weights and sphere are kept in ``EEG['etc']``.

    With ``option_single`` the stored activations are the ones ``eeg_checkset``
    computes when the dataset is loaded (``eeg_checkset.m:1030``, a product in
    the class of the data), so a save and reload leaves them unchanged.
    """
    apply_option_single(_scale_ica_to_rms_microvolt(EEG))
    if rounds_to_single() and np.asarray(EEG.get("icaact", [])).size:
        _refresh_icaact(EEG)
    return EEG


def _scale_ica_to_rms_microvolt(EEG):
    if not option_scaleicarms:
        return EEG
    weights = np.asarray(EEG.get("icaweights", []))
    sphere = np.asarray(EEG.get("icasphere", []))
    mixing = np.asarray(EEG.get("icawinv", []))
    if weights.ndim != 2 or sphere.ndim != 2 or mixing.ndim != 2:
        return EEG
    if weights.size == 0 or sphere.size == 0 or mixing.size == 0:
        return EEG
    if mixing.shape[1] != weights.shape[0]:
        return EEG

    scaling = np.sqrt(np.mean(mixing.astype(float) ** 2, axis=0))
    etc = EEG.get("etc")
    if not isinstance(etc, dict):
        etc = {}
        EEG["etc"] = etc
    etc["icaweights_beforerms"] = np.array(weights, copy=True)
    etc["icasphere_beforerms"] = np.array(sphere, copy=True)

    EEG["icaweights"] = weights.astype(float) * scaling[:, np.newaxis]
    EEG["icawinv"] = finite_pinv(finite_matmul(EEG["icaweights"], sphere), solver=pinv)
    activations = np.asarray(EEG.get("icaact", []))
    if activations.ndim >= 2 and activations.shape[0] == scaling.shape[0]:
        factors = scaling.reshape((scaling.shape[0],) + (1,) * (activations.ndim - 1))
        EEG["icaact"] = activations.astype(float) * factors
        return EEG
    if "data" not in EEG or "pnts" not in EEG or "trials" not in EEG:
        return EEG
    data = flatten_ica_data(np.asarray(EEG["data"], dtype=float))
    channel_index = np.asarray(EEG.get("icachansind", []))
    if channel_index.size:
        data = data[channel_index.astype(int)]
    recomputed = finite_matmul(finite_matmul(EEG["icaweights"], sphere), data)
    EEG["icaact"] = reshape_ica_activations(recomputed, EEG["pnts"], EEG["trials"])
    return EEG
