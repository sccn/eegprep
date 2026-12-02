import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from eegprep.plugins.ICLabel.pop_prop_extended import (
    build_extended_property_data,
    component_rejection_status,
    resolve_dipfit_data,
    selected_property_indices,
)
from eegprep.functions.popfunc._rejection import set_component_rejection_flag
from tests.fixtures import create_test_eeg_with_ica


@pytest.mark.parametrize(
    ("mode", "number", "power_db"),
    [
        (1, 1, [26.91143871, 25.38500946, 20.10201646, -5.72861365]),
        (0, 2, [14.58112765, 11.72642022, 2.51141569, -13.00505713]),
        (0, 4, [10.88378885, 8.48273485, 0.03786521, -16.26996537]),
    ],
)
def test_epoched_dashboard_spectrum_matches_matlab(epochs, mode, number, power_db):
    # Values read from the plotted spectrum of pop_prop_extended on the identical ICA sample.
    dashboard = build_extended_property_data(epochs, mode, number, spec_opt="'freqrange', [2 45]")
    assert dashboard.spectrum_xlim == (2, 45)
    np.testing.assert_array_equal(dashboard.spectrum_freqs, np.arange(46))
    np.testing.assert_allclose(dashboard.spectrum_power[[0, 1, 2, 45]], power_db, atol=1e-5, rtol=0)


def _iclabel_eeg(*, include_classifier: bool = True) -> dict:
    rng = np.random.default_rng(8)
    eeg = create_test_eeg_with_ica(n_channels=4, n_samples=120, srate=100.0, n_components=4, n_trials=2)
    eeg["xmin"] = -0.1
    eeg["xmax"] = 1.09
    eeg["times"] = np.linspace(-100.0, 1090.0, 120)
    eeg["data"] = rng.normal(0.0, 1.0, (4, 120, 2))
    eeg["icaweights"] = np.eye(4)
    eeg["icasphere"] = np.eye(4)
    eeg["icawinv"] = np.eye(4)
    eeg["icaact"] = rng.normal(0.0, 0.5, (4, 120, 2))
    eeg["icachansind"] = np.arange(4)
    eeg["event"] = [
        {"type": "stim", "latency": 20.0, "duration": 0.0},
        {"type": "resp", "latency": 80.0, "duration": 0.0},
    ]
    eeg["reject"] = {"gcompreject": np.zeros(4, dtype=int)}
    if include_classifier:
        eeg["etc"] = {
            "ic_classification": {
                "Other": {
                    "classifications": np.full((4, 3), 1.0 / 3.0),
                    "classes": ["One", "Two", "Three"],
                },
                "ICLabel": {
                    "classifications": np.array(
                        [
                            [0.70, 0.10, 0.10, 0.03, 0.02, 0.03, 0.02],
                            [0.02, 0.94, 0.02, 0.01, 0.00, 0.00, 0.01],
                            [0.05, 0.02, 0.91, 0.01, 0.00, 0.00, 0.01],
                            [0.80, 0.05, 0.05, 0.02, 0.02, 0.03, 0.03],
                        ]
                    ),
                },
            }
        }
    return eeg


def test_channel_property_data_accepts_numpy_chanlocs() -> None:
    eeg = _iclabel_eeg()
    eeg["chanlocs"] = np.asarray(eeg["chanlocs"], dtype=object)

    dashboard = build_extended_property_data(eeg, 1, 1)

    assert len(dashboard.topography_chanlocs) == 4
    assert dashboard.topography_chanlocs[0]["labels"] == "Ch1"


def test_selected_component_indices_are_eeglab_facing_one_based() -> None:
    eeg = _iclabel_eeg()

    assert selected_property_indices(eeg, 0, "1:2") == [1, 2]
    assert selected_property_indices(eeg, 0, [], default_all=True) == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="Index out of range"):
        selected_property_indices(eeg, 0, [0])


def test_component_rejection_flags_use_one_based_component_indices() -> None:
    eeg = _iclabel_eeg()
    eeg["reject"]["gcompreject"] = np.array([0, 1, 0, 0])

    assert component_rejection_status(eeg, 2) is True
    assert component_rejection_status(eeg, 1) is False
    updated = set_component_rejection_flag(eeg, 3, True, 4)

    np.testing.assert_array_equal(updated, [0, 1, 1, 0])
    np.testing.assert_array_equal(eeg["reject"]["gcompreject"], [0, 1, 1, 0])


def test_dashboard_data_assembly_includes_classification_surfaces() -> None:
    eeg = _iclabel_eeg()

    dashboard = build_extended_property_data(eeg, 0, 2, spec_opt="'freqrange', [2 40]")

    assert dashboard.figure_title == "IC2 - pop_prop_extended()"
    assert dashboard.topography_title == "IC2"
    assert dashboard.activity_title == "Scrolling IC2 Activity"
    assert dashboard.classifier is not None
    assert dashboard.classifier.name == "ICLabel"
    assert dashboard.class_probabilities is not None
    assert dashboard.class_probabilities[1] == pytest.approx(0.94)
    assert dashboard.spectrum_freqs.size == dashboard.spectrum_power.size
    assert dashboard.image_data.size > 0
    assert dashboard.pvaf is None or np.isfinite(dashboard.pvaf)
    assert dashboard.dipfit is None
    assert dashboard.rejected is False


def test_dashboard_data_assembly_includes_localized_dipfit_model() -> None:
    eeg = _iclabel_eeg()
    eeg["dipfit"] = {
        "coordformat": "MNI",
        "model": [
            {"posxyz": [0, -20, 40], "momxyz": [1, 0, 0], "rv": 0.12, "component": 1},
            {
                "posxyz": [[25, 10, 35], [-25, 10, 35]],
                "momxyz": [[0, 1, 0], [0, 2, 0]],
                "rv": 0.2,
                "component": 2,
            },
        ],
    }

    dashboard = build_extended_property_data(eeg, 0, 2)

    assert dashboard.dipfit is not None
    assert dashboard.dipfit.coordformat == "MNI"
    assert dashboard.dipfit.rv_percent == pytest.approx(20.0)
    assert dashboard.dipfit.dmr == pytest.approx(2.0)
    first_dipfit = resolve_dipfit_data(eeg, 1)
    assert first_dipfit is not None
    np.testing.assert_allclose(dashboard.dipfit.positions, [[25, 10, 35], [-25, 10, 35]])
    np.testing.assert_allclose(first_dipfit.positions, [[0, -20, 40]])
