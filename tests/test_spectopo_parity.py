"""Figure and numerical parity between EEGPrep and MATLAB/EEGLAB ``spectopo``.

Runs EEGLAB's ``spectopo`` through the MATLAB engine and compares the returned
channel log-power spectra (dB) against EEGPrep's ``spectopo`` on the identical
dataset. Requires the MATLAB engine plus an EEGLAB checkout (via
``eeglabcompat.get_eeglab``) and is skipped when either is unavailable, e.g. in
CI. No MATLAB output is committed; the reference is regenerated live, mirroring
``test_eeg_rpsd_parity``.
"""

# Force single-threaded BLAS for deterministic numerics (mirrors
# test_eeg_rpsd_parity); must be set before numpy imports.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io
from matplotlib.backends.backend_agg import FigureCanvasAgg

from eegprep import pop_loadset, pop_saveset, pop_select
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.popfunc.pop_spectopo import pop_spectopo
from eegprep.functions.sigprocfunc.icadefs import icadefs
from eegprep.functions.sigprocfunc.spectopo import spectopo
from tests.fixtures import create_test_eeg_with_ica

local_url = os.path.join(os.path.dirname(__file__), "../sample_data/")

# Absolute dB tolerance. Observed max |Δ| < 1e-5 dB vs MATLAB pwelch on the sample
# data; 1e-2 guards against real regressions (miscalibration) without float flakiness.
SPECTRA_ATOL_DB = 1e-2


class TestSpectopoParity(unittest.TestCase):
    """Parity between Python and MATLAB spectopo channel spectra."""

    def setUp(self):
        try:
            self.eeglab = get_eeglab("MAT", auto_file_roundtrip=False)
        except Exception as e:
            self.skipTest(f"MATLAB/EEGLAB not available: {e}")
        # Epoched dataset exercises the per-epoch averaging path; the continuous
        # (single-epoch) path is trivially the same as ``pwelch`` and is not the
        # regression this test guards.
        self.EEG = pop_loadset(os.path.join(local_url, "eeglab_data_epochs_ica.set"))

    def test_channel_spectra_match_matlab(self):
        """EEGPrep spectopo channel spectra match EEGLAB spectopo (pwelch), in dB."""
        # Python spectra (dB), no plotting.
        py_spectra, py_freqs = spectopo(self.EEG["data"], self.EEG["pnts"], float(self.EEG["srate"]), plot="off")[:2]
        py_freqs = np.asarray(py_freqs, dtype=float).ravel()

        # MATLAB spectra on the identical dataset via a .set roundtrip.
        temp_file = tempfile.mktemp(suffix=".set")
        pop_saveset(self.EEG, temp_file)
        matlab_code = f"""
        set(0, 'DefaultFigureVisible', 'off');
        EEG = pop_loadset('{temp_file}');
        [spectra, freqs] = spectopo(EEG.data, EEG.pnts, EEG.srate);
        close all; set(0, 'DefaultFigureVisible', 'on');
        save('{temp_file}.mat', 'spectra', 'freqs');
        """
        self.eeglab.eval(matlab_code, nargout=0)

        mat_data = scipy.io.loadmat(temp_file + ".mat")
        ml_spectra = np.asarray(mat_data["spectra"], dtype=float)
        ml_freqs = np.asarray(mat_data["freqs"], dtype=float).ravel()

        # Clean up temp files.
        os.remove(temp_file)
        os.remove(temp_file + ".mat")
        if os.path.exists(temp_file.replace(".set", ".fdt")):
            os.remove(temp_file.replace(".set", ".fdt"))

        self.assertEqual(py_spectra.shape, ml_spectra.shape)
        np.testing.assert_allclose(py_freqs, ml_freqs, rtol=0, atol=1e-9, err_msg="frequency grids differ")
        np.testing.assert_allclose(
            py_spectra,
            ml_spectra,
            rtol=0,
            atol=SPECTRA_ATOL_DB,
            err_msg="EEGPrep spectopo channel spectra differ from EEGLAB (pwelch) beyond tolerance",
        )


def _check_spectrum_layout(fig):
    # Normalized positions measured with EEGLAB 7620314bc in MATLAB R2025b.
    FigureCanvasAgg(fig).draw()
    width, height = fig.get_size_inches()
    assert width / height == pytest.approx(1.66, abs=0.01)
    assert mcolors.to_rgb(fig.get_facecolor()) == icadefs().BACKCOLOR
    spectrum = fig.axes[0]
    assert mcolors.to_rgb(spectrum.get_facecolor()) == (1, 1, 1)
    assert spectrum.get_position().bounds == pytest.approx((0.13, 0.08, 0.775, 0.5194), abs=0.005)
    assert fig.axes[-1].get_position().bounds == pytest.approx((0.925, 0.6712, 0.03, 0.2238), abs=0.005)
    for axis in (spectrum.xaxis, spectrum.yaxis):
        tick = axis.get_major_ticks()[0]
        assert tick.get_tickdir() == "in"
        assert tick.tick1line.get_markersize() == pytest.approx(11.5, abs=0.5)
        assert tick.label1.get_fontsize() == axis.label.get_fontsize() == 12.5


@pytest.mark.parametrize("freqrange", [[2, 25], [1, 60]])
def test_pop_spectopo_channel_figure_matches_eeglab_layout(freqrange):
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data.set"))
    times = [eeg["xmin"] * 1000, eeg["xmax"] * 1000]
    fig = pop_spectopo(
        eeg, 1, times, "EEG", percent=100, freq=[6, 10, 22], freqrange=freqrange, electrodes="off", plot="off"
    )["figure"]
    try:
        _check_spectrum_layout(fig)
        low, high = fig.axes[0].get_xlim()
        visible = [tick for tick in fig.axes[0].get_xticks() if low <= tick <= high]
        assert visible == list(range(5, freqrange[1] + 1, 5))
        maps = [ax for ax in fig.axes[1:] if ax.images]
        for ax, x in zip(maps, (0.2364, 0.5175, 0.7986), strict=True):
            for limits in (ax.get_xlim(), ax.get_ylim()):
                assert limits == pytest.approx((-0.7242, 0.7242), abs=1e-4)
            center = fig.transFigure.inverted().transform(ax.transData.transform((0, 0)))
            assert center == pytest.approx((x, 0.7831), abs=0.005)
            left, right = ax.transData.transform([(-0.5, 0), (0.5, 0)])
            assert (right[0] - left[0]) / fig.bbox.height == pytest.approx(0.1545, abs=0.005)
            assert ax.title.get_fontweight() == "bold"
            assert ax.title.get_fontsize() == 12.5
            colors = [mcolors.to_rgb(line.get_color()) for line in ax.lines]
            assert (1, 1, 1) not in colors
            assert icadefs().BACKCOLOR in colors
    finally:
        plt.close(fig)


def test_pop_spectopo_component_figure_matches_eeglab_layout():
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data_epochs_ica.set"))
    times = [eeg["xmin"] * 1000, eeg["xmax"] * 1000]
    fig = pop_spectopo(
        eeg, 0, times, "EEG", freq=[10], freqrange=[2, 25], plotchan=0, nicamaps=5, electrodes="off", plot="off"
    )["figure"]
    try:
        _check_spectrum_layout(fig)
        maps = [ax for ax in fig.axes[1:] if ax.images]
        assert len(maps) == 6
        assert sum(ax.get_title() == "10.0 Hz" for ax in maps) == 1
        for ax in maps:
            composite = ax.get_title() == "10.0 Hz"
            _, y = fig.transFigure.inverted().transform(ax.transData.transform((0, 0)))
            assert y == pytest.approx(0.8231 if composite else 0.7831, abs=0.005)
            assert ax.title.get_fontsize() == (12.5 if composite else 16)
    finally:
        plt.close(fig)


def test_pop_spectopo_splits_spectopo_options_before_topoplot():
    """spectopo-level options (limits, reref, mapnorm, rmdc, plotmean, title) must not leak into topoplot."""
    eeg = create_test_eeg_with_ica(n_channels=6, n_samples=128, n_trials=2, n_components=4)
    eeg["srate"] = 128.0
    eeg["xmin"] = 0.0
    eeg["xmax"] = 127.0 / 128.0
    eeg["times"] = np.linspace(0.0, 1000.0 * 127.0 / 128.0, 128)

    res = pop_spectopo(
        eeg,
        1,
        [0, 1000],
        "EEG",
        "freq",
        [10],
        "freqrange",
        [2, 25],
        "limits",
        [2, 25, -40, 20, -5, 5],
        "reref",
        "averef",
        "rmdc",
        "on",
        "plotmean",
        "on",
        "mapnorm",
        np.ones(6),
        "title",
        "Channel spectrum",
        plot="off",
    )
    try:
        spec_ax = res["figure"].axes[0]
        assert spec_ax.get_xlim() == pytest.approx((2.0, 25.0))
        assert spec_ax.get_ylim() == pytest.approx((-40.0, 20.0))
        # plotmean='on' draws 1 mean trace plus 1 vertical marker line at 10 Hz.
        assert len(spec_ax.lines) == 2
        # Scalp map axis receives cmin/cmax from limits[4:6] (with EEGLAB's 5% clim margin).
        topo_ax = next(ax for ax in res["figure"].axes[1:] if ax.images)
        np.testing.assert_allclose(topo_ax.images[0].get_clim(), [-5.25, 5.25])
    finally:
        plt.close(res["figure"])

    # Unimplemented EEGLAB spectopo option names pop_spectopo rather than leaking into topoplot.
    with pytest.raises(ValueError, match=r"pop_spectopo: 'boundaries' is an EEGLAB spectopo option"):
        pop_spectopo(eeg, 1, [0, 1000], "EEG", "freq", [10], "boundaries", [50], plot="off")

    # Truly unknown option reaches topoplot and raises topoplot's unknown-parameter error.
    with pytest.raises(ValueError, match=r"topoplot: Unknown input parameter 'foobar'"):
        pop_spectopo(eeg, 1, [0, 1000], "EEG", "freq", [10], "foobar", 1, plot="off")


def test_pop_spectopo_plotchans_empty_defaults_and_freqfac():
    """plotchans subsets channel spectra, empty [] numeric defaults work, and freqfac scales both window types."""
    eeg = create_test_eeg_with_ica(n_channels=6, n_samples=128, n_trials=2, n_components=4)
    eeg["srate"] = 128.0
    eeg["xmin"] = 0.0
    eeg["xmax"] = 127.0 / 128.0
    eeg["times"] = np.linspace(0.0, 1000.0 * 127.0 / 128.0, 128)

    # plotchans in channel mode slices spectra & traces (spectopo.m:263-268) without leaking to topoplot.
    subset = pop_spectopo(eeg, 1, [0, 1000], "EEG", "freq", [10], "plotchans", [1, 3, 5], plot="off")
    try:
        assert subset["spectra"].shape[0] == 3
        # 3 channel traces + 1 vertical marker at 10 Hz.
        assert len(subset["figure"].axes[0].lines) == 4
    finally:
        plt.close(subset["figure"])

    # plotchans in component mode is ignored (spectopo.m:263) and never leaks to topoplot.
    comp = pop_spectopo(eeg, 0, [0, 1000], "EEG", "freq", [10], "plotchans", [1, 2, 3], "nicamaps", 2, plot="off")
    try:
        assert comp["spectra"].shape[0] == 6
        assert comp["speccomp"].shape[0] == 4
    finally:
        plt.close(comp["figure"])

    with pytest.raises(ValueError, match=r"spectopo: plotchans must be 1-based indices"):
        pop_spectopo(eeg, 1, [0, 1000], "EEG", "plotchans", [0, 99], plot="off")

    # EEGLAB empty [] defaults for numeric options fall back cleanly without IndexError.
    empty_defaults = pop_spectopo(
        eeg,
        1,
        [0, 1000],
        "EEG",
        "winsize",
        [],
        "nfft",
        [],
        "overlap",
        [],
        "blckhn",
        [],
        "freqfac",
        [],
        "mapnorm",
        [],
        plot="off",
    )
    try:
        assert empty_defaults["spectra"].shape == (6, 65)
    finally:
        plt.close(empty_defaults["figure"])

    # freqfac=2 doubles FFT grid resolution for both hamming and blackmanharris (spectopo.m:910-917).
    ham1 = pop_spectopo(eeg, 1, [0, 1000], "EEG", "wintype", "hamming", "freqfac", 1, plot="off")
    ham2 = pop_spectopo(eeg, 1, [0, 1000], "EEG", "wintype", "hamming", "freqfac", 2, plot="off")
    bh1 = pop_spectopo(eeg, 1, [0, 1000], "EEG", "wintype", "blackmanharris", "freqfac", 1, plot="off")
    bh2 = pop_spectopo(eeg, 1, [0, 1000], "EEG", "wintype", "blackmanharris", "freqfac", 2, plot="off")
    try:
        assert ham1["freqs"].size == 65
        assert ham2["freqs"].size == 129
        assert bh1["freqs"].size == 33
        assert bh2["freqs"].size == 65
    finally:
        for item in (ham1, ham2, bh1, bh2):
            plt.close(item["figure"])

    with pytest.raises(ValueError, match="freqfac must be a positive integer"):
        pop_spectopo(eeg, 1, [0, 1000], "EEG", "freqfac", 0, plot="off")


# The values of the three tests below come from EEGLAB 4ef2319ec in MATLAB R2025b, default options.


def test_pop_spectopo_erp_averages_the_epochs_in_the_precision_of_the_data():
    # pop_spectopo.m line 337: mean(SIGTMP,3) on the data as stored, single by default
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data_epochs_ica.set"))
    assert eeg["data"].dtype == np.float32

    spectra = pop_spectopo(eeg, 1, [], "ERP", plot="off")["spectra"]

    # channel 12 at 64 Hz, the lowest value of the ERP spectrum, moved by 6e-4 dB with a double precision mean
    np.testing.assert_allclose(spectra[11, 64], -59.256742255790755, rtol=0, atol=5e-5)
    np.testing.assert_allclose(spectra[0, 10], -5.024880787637862, rtol=0, atol=5e-5)


def test_pop_spectopo_components_return_channel_spectra_first_and_component_spectra_third():
    # spectopo.m lines 376-458 and 620-624: [eegspecdB, freqs, compeegspecdB, resvar]
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data_epochs_ica.set"))
    limits = [eeg["xmin"] * 1000, eeg["xmax"] * 1000]

    channels = pop_spectopo(eeg, 1, [], "EEG", plot="off")
    result = pop_spectopo(eeg, 0, limits, "EEG", freq=10, plotchan=0, icacomps=[2, 5, 9], nicamaps=2, plot="off")

    np.testing.assert_array_equal(result["spectra"], channels["spectra"])
    assert result["speccomp"].shape == (32, 65)
    np.testing.assert_array_equal(np.flatnonzero(np.abs(result["speccomp"]).sum(axis=1)), [1, 4, 8])
    # the activations are a single precision product, as in EEGLAB (eeg_checkset with option_single)
    np.testing.assert_allclose(
        result["speccomp"][[1, 4, 8], 10],
        [3.794815559233803, 6.939192573892997, 3.174179364843692],
        rtol=0,
        atol=5e-5,
    )
    np.testing.assert_allclose(result["contrib"], [4.893306527468396, 10.093461324021384, 4.24168879872079], rtol=1e-5)


def test_pop_spectopo_components_use_the_channels_of_the_decomposition():
    # pop_spectopo.m: chaninds = EEG.icachansind for components
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data_epochs_ica.set"))
    channels = pop_spectopo(eeg, 1, [], "EEG", plot="off")["spectra"]
    keep = np.r_[0, 2:5, 6:32]  # the 30 channels with a location
    eeg["icaweights"] = (eeg["icaweights"] @ eeg["icasphere"])[:30][:, keep]
    eeg["icasphere"] = np.eye(30)
    eeg["icawinv"] = np.linalg.pinv(eeg["icaweights"])
    eeg["icachansind"] = keep
    eeg["icaact"] = np.array([])
    limits = [eeg["xmin"] * 1000, eeg["xmax"] * 1000]

    result = pop_spectopo(eeg, 0, limits, "EEG", freq=10, plotchan=0, icacomps=[2, 5, 9], nicamaps=2, plot="off")

    np.testing.assert_array_equal(result["spectra"], channels[keep])
    assert result["speccomp"].shape == (30, 65)
    # EEGLAB computes the activations of this decomposition in single precision
    np.testing.assert_allclose(result["contrib"], [19.3207470397035, 12.559832938335433, 9.785514616433314], rtol=1e-5)


def test_pop_spectopo_components_of_the_erp():
    # pop_spectopo.m line 337 and spectopo.m line 424: the weights are applied to the average of the epochs
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data_epochs_ica.set"))
    limits = [eeg["xmin"] * 1000, eeg["xmax"] * 1000]

    channels = pop_spectopo(eeg, 1, [], "ERP", plot="off")
    result = pop_spectopo(eeg, 0, limits, "ERP", freq=10, plotchan=0, icacomps=[2, 5, 9], nicamaps=2, plot="off")

    np.testing.assert_array_equal(result["spectra"], channels["spectra"])
    np.testing.assert_allclose(
        result["speccomp"][[1, 4, 8], 10],
        [-19.13297073847964, -12.030298303128218, -15.447104776117575],
        rtol=0,
        atol=5e-5,
    )
    np.testing.assert_allclose(result["contrib"], [1.123288275017921, 5.764457867116748, 2.6246888235377632], rtol=1e-5)


@pytest.mark.parametrize(
    "removed, timerange, percent, expected",
    [
        # spectra(1, [1 11 65]) and spectra(32, [1 11 65]) of pop_spectopo(EEG, 1, timerange, 'EEG', 'percent', percent)
        (
            [[10, 20], [100, 130]],
            [],
            100,
            [28.72467203321043, 12.349243131491349, -19.037239049469076]
            + [24.796600600301648, 16.384108707394624, -21.966380974980787],
        ),
        (
            [[10, 20], [100, 130]],
            [5000, 150000],
            100,
            [28.286502216813187, 12.61358583845949, -20.760680850456474]
            + [24.958613770119285, 16.550724989322674, -23.171963899337754],
        ),
        (
            [[10, 20], [100, 130]],
            [],
            30,
            [26.606127465788436, 10.630359844044843, -18.22212357632491]
            + [25.65952970502755, 15.616537698823524, -20.387918317357574],
        ),
        # the portion between the two boundaries has 63 points, less than one window: it is left out
        (
            [[10, 20], [20.5, 30]],
            [],
            100,
            [28.168488414693954, 12.333184759947395, -19.514817084820578]
            + [24.65997755893384, 16.712173982944538, -22.528096421974418],
        ),
    ],
)
def test_pop_spectopo_computes_the_spectrum_of_each_continuous_portion(removed, timerange, percent, expected):
    # pop_spectopo.m lines 304-316 and the 'boundaries' loop of spectcomp in spectopo.m
    eeg = pop_select(pop_loadset(os.path.join(local_url, "eeglab_data.set")), rmtime=removed)

    spectra = pop_spectopo(eeg, 1, timerange, "EEG", percent=percent, plot="off")["spectra"]

    # EEGLAB computes this path in single precision: on double data it gives the values of EEGPrep within 2e-15
    np.testing.assert_allclose(spectra[[0, 31]][:, [0, 10, 64]].ravel(), expected, rtol=0, atol=5e-5)


def test_pop_spectopo_finds_the_boundaries_of_an_event_structure(tmp_path):
    eeg = pop_select(pop_loadset(os.path.join(local_url, "eeglab_data.set")), rmtime=[[10, 20], [100, 130]])
    expected = pop_spectopo(eeg, 1, [], "EEG", plot="off")["spectra"]
    events = [(event["type"], event["latency"]) for event in eeg["event"]]
    scipy.io.savemat(tmp_path / "event.mat", {"event": np.array(events, dtype=[("type", "O"), ("latency", "O")])})

    eeg["event"] = scipy.io.loadmat(tmp_path / "event.mat", squeeze_me=True)["event"].reshape(1, -1)
    structure = pop_spectopo(eeg, 1, [], "EEG", plot="off")["spectra"]
    boundaries = [{"type": kind, "latency": latency} for kind, latency in events if kind == "boundary"]
    eeg["event"] = boundaries
    two_events = pop_spectopo(eeg, 1, [15000, 150000], "EEG", plot="off")["spectra"]
    eeg["event"] = boundaries[1]
    one_event = pop_spectopo(eeg, 1, [15000, 150000], "EEG", plot="off")["spectra"]

    np.testing.assert_array_equal(structure, expected)
    np.testing.assert_array_equal(one_event, two_events)


def test_pop_spectopo_takes_the_samples_of_a_time_range_as_eeglab():
    # pop_spectopo.m lines 288-289: round((ms/1000 - xmin)*srate) + 1, so 10003 ms is the sample of 10000 ms
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data.set"))

    on_sample = pop_spectopo(eeg, 1, [10000, 60000], "EEG", plot="off")
    between_samples = pop_spectopo(eeg, 1, [10003, 60003], "EEG", plot="off")

    np.testing.assert_array_equal(between_samples["spectra"], on_sample["spectra"])
    assert between_samples["times"][[0, -1]].tolist() == [10000.0, 60000.0]


if __name__ == "__main__":
    unittest.main()
