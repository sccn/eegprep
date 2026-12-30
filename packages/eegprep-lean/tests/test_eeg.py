"""Tests for ``to_eeg``: a Window as an EEGLAB-compatible dictionary.

Offline, on hand-built windows (a real :class:`~eegprep_lean.Window`, with real numbers),
because the conversion is arithmetic and bookkeeping and needs no server. The one test
that needs eegprep's own ``eeg_checkset`` skips where eegprep is not installed, which is
the isolated lean tiers; the repository's main environment has it, so it runs in CI.

The ``network`` test closes the loop: a live recording, through the dictionary, into
eegprep's own checker.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="needs numpy, which the zarr and plot extras bring")

import eegprep_lean  # noqa: E402
from eegprep_lean.eeg import to_eeg  # noqa: E402
from eegprep_lean.electrodes import ElectrodeAttributes, ElectrodePositionsNotAnObject  # noqa: E402
from eegprep_lean.index import IndexError_  # noqa: E402
from eegprep_lean.window import Window  # noqa: E402

RATE = 250.0
LABELS = ("E1", "E2", "E3")
IDS = {"dataset_id": "xx099999", "store": "sub-01/eeg/sub-01_task-test_eeg.set", "index_digest": "ab" * 32}

# The key set of eegprep's eeg_emptyset(), written out here so a key added there is a
# failing test here rather than a silent difference. The lean package must not import
# eegprep to learn it; test_the_keys_are_eegpreps_own checks this list against the source.
EMPTYSET_KEYS = {
    "setname",
    "filename",
    "filepath",
    "subject",
    "group",
    "condition",
    "session",
    "comments",
    "nbchan",
    "trials",
    "pnts",
    "srate",
    "xmin",
    "xmax",
    "times",
    "data",
    "chanlocs",
    "urchanlocs",
    "ref",
    "event",
    "urevent",
    "eventdescription",
    "epoch",
    "epochdescription",
    "history",
    "saved",
    "run",
    "icaact",
    "icawinv",
    "icasphere",
    "icaweights",
    "icachansind",
    "chaninfo",
    "reject",
    "stats",
    "specdata",
    "specicaact",
    "splinefile",
    "icasplinefile",
    "dipfit",
    "datfile",
    "roi",
    "etc",
}


def window(data, *, unit: str | None = "uV", labels=LABELS, physical: bool = True, rate: float = RATE) -> Window:
    array = np.asarray(data, dtype=np.float64)
    return Window(
        data=array,
        channels=tuple(range(array.shape[0])),
        start_sample=0,
        rate=rate,
        group_name="eeg_250hz",
        physical=physical,
        labels=labels,
        unit=unit,
        original_rate=500.0,
    )


DATA = [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0], [-1.0, -2.0, -3.0, -4.0]]


class TestTheDictionary:
    def test_has_exactly_the_keys_of_an_empty_set(self) -> None:
        assert set(to_eeg(window(DATA), **IDS)) == EMPTYSET_KEYS

    def test_the_keys_are_eegpreps_own(self) -> None:
        eeg_emptyset = pytest.importorskip("eegprep").eeg_emptyset

        assert set(eeg_emptyset()) == EMPTYSET_KEYS

    def test_the_core_fields(self) -> None:
        eeg = to_eeg(window(DATA), **IDS)

        assert eeg["nbchan"] == 3
        assert eeg["pnts"] == 4
        assert eeg["srate"] == RATE
        assert eeg["trials"] == 1
        assert eeg["xmin"] == 0.0
        assert eeg["xmax"] == pytest.approx(3 / RATE)
        assert eeg["data"].shape == (3, 4)
        assert eeg["data"].dtype == np.float64

    def test_times_are_milliseconds_like_eeglabs(self) -> None:
        eeg = to_eeg(window(DATA), **IDS)

        assert eeg["times"].tolist() == pytest.approx([0.0, 4.0, 8.0, 12.0])

    def test_chanlocs_are_labels_in_row_order(self) -> None:
        eeg = to_eeg(window(DATA), **IDS)

        assert eeg["chanlocs"] == [{"labels": "E1"}, {"labels": "E2"}, {"labels": "E3"}]

    def test_chanlocs_carry_the_channel_types(self) -> None:
        typed = dataclasses.replace(window(DATA), types=("EEG", "EEG", "ECG"))

        eeg = to_eeg(typed, **IDS)

        assert [chanloc["type"] for chanloc in eeg["chanlocs"]] == ["EEG", "EEG", "ECG"]

    def test_a_types_length_mismatch_names_to_eeg(self) -> None:
        typed = dataclasses.replace(window(DATA), types=("EEG",))

        with pytest.raises(ValueError, match=r"to_eeg found 1 entries in Window.types for 3 channels"):
            to_eeg(typed, **IDS)

    @pytest.mark.parametrize("channel_type", [None, 1])
    def test_a_non_text_type_names_to_eeg(self, channel_type: object) -> None:
        typed = dataclasses.replace(window(DATA), types=(channel_type, "EOG", "ECG"))

        with pytest.raises(ValueError, match=rf"to_eeg found channel type {channel_type!r}, which is not text"):
            to_eeg(typed, **IDS)

    def test_located_chanlocs_carry_the_channel_types_too(self) -> None:
        typed = dataclasses.replace(located(stated({"E1": ALS_MM["E1"]})), types=("EEG", "EEG", "ECG"))

        eeg = to_eeg(typed, **IDS)

        assert [chanloc["type"] for chanloc in eeg["chanlocs"]] == ["EEG", "EEG", "ECG"]
        assert eeg["chanlocs"][0]["X"] == pytest.approx(ALS_MM["E1"][0])

    def test_the_name_and_provenance(self) -> None:
        eeg = to_eeg(window(DATA), **IDS)

        assert eeg["setname"] == "xx099999/sub-01/eeg/sub-01_task-test_eeg.set"
        assert eeg["etc"] == {
            "nemar": {
                "dataset_id": "xx099999",
                "store": "sub-01/eeg/sub-01_task-test_eeg.set",
                "index_sha256": "ab" * 32,
                # The marker is the API's own, because the version field is not bumped when
                # this API is added and 0.5.0 predates it. v2 is the first reader that fills
                # chanlocs from a store's electrode attributes, so a record that names it
                # can be told from one made by a reader that never looked for them.
                "reader": f"eegprep-lean@{eegprep_lean.__version__} recording-v2",
            }
        }

    def test_the_data_is_a_copy_even_when_no_conversion_is_needed(self) -> None:
        """A microvolt window needs no arithmetic, which is exactly when returning the
        window's own array is tempting, and an in-place step on the dictionary would then
        rewrite the Window it came from."""
        source = window(DATA, unit="uV")

        eeg = to_eeg(source, **IDS)
        eeg["data"][0, 0] = 999.0

        assert source.data[0, 0] == 1.0
        assert not np.shares_memory(eeg["data"], source.data)

    def test_the_data_is_float64_whatever_the_window_holds(self) -> None:
        source = dataclasses.replace(window(DATA, unit="uV"), data=np.asarray(DATA, dtype=np.float32))
        assert source.data.dtype == np.float32

        assert to_eeg(source, **IDS)["data"].dtype == np.float64

    def test_a_non_integer_rate_is_kept_exactly(self) -> None:
        """int() on the rate would turn 256.5 Hz into 256 and shift every time after the
        first sample, with nothing raising."""
        eeg = to_eeg(window(DATA, rate=256.5), **IDS)

        assert eeg["srate"] == 256.5
        assert eeg["xmax"] == pytest.approx(3 / 256.5)
        assert eeg["times"][1] == pytest.approx(1000 / 256.5)

    def test_each_call_returns_fresh_containers(self) -> None:
        first = to_eeg(window(DATA), **IDS)
        first["event"].append("x")
        first["etc"]["extra"] = 1

        second = to_eeg(window(DATA), **IDS)

        assert second["event"] == []
        assert "extra" not in second["etc"]


class TestWithoutNumpy:
    def test_the_error_names_an_extra_that_brings_numpy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """numpy arrives with the zarr or the plot extra, and to_eeg is not behind zarr:
        it works under plot alone, so naming zarr would send a plot-only install to
        install the wrong thing."""
        monkeypatch.setitem(sys.modules, "numpy", None)
        monkeypatch.delitem(sys.modules, "eegprep_lean.eeg", raising=False)
        monkeypatch.delitem(sys.modules, "eegprep_lean.window", raising=False)

        with pytest.raises(ImportError, match="to_eeg needs the plot extra") as caught:
            eegprep_lean.to_eeg
        monkeypatch.undo()

        assert "zarr" not in str(caught.value).split(":")[0]


class TestUnits:
    @pytest.mark.parametrize(("unit", "factor"), [("uV", 1.0), ("mV", 1e3), ("V", 1e6)])
    def test_data_is_converted_to_microvolts(self, unit: str, factor: float) -> None:
        eeg = to_eeg(window(DATA, unit=unit), **IDS)

        np.testing.assert_allclose(eeg["data"], np.asarray(DATA) * factor, rtol=1e-12)

    @pytest.mark.parametrize("unit", ["uV", "\u00b5V", "\u03bcV"], ids=["ascii-u", "micro-sign", "greek-mu"])
    def test_every_spelling_of_microvolts_gives_the_same_values(self, unit: str) -> None:
        """The archive's own index says the micro sign (U+00B5), and the Greek small letter
        mu (U+03BC) is what some tools write for the same unit. Refusing either would make
        most real stores unreadable while the plain ascii one, which the first dataset
        tested happened to use, passed."""
        eeg = to_eeg(window(DATA, unit=unit), **IDS)

        np.testing.assert_array_equal(eeg["data"], np.asarray(DATA))

    @pytest.mark.parametrize("unit", ["T", "nT", "degC", "", "UV", "mu", "\u00b5v", "\u00b5", "m\u00b5V"])
    def test_any_other_unit_is_refused(self, unit: str) -> None:
        with pytest.raises(ValueError, match="unit"):
            to_eeg(window(DATA, unit=unit), **IDS)

    def test_a_window_without_a_single_unit_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unit"):
            to_eeg(window(DATA, unit=None), **IDS)

    def test_stored_counts_are_refused(self) -> None:
        """Counts are not in any unit, whatever the channel's own says."""
        with pytest.raises(ValueError, match="physical"):
            to_eeg(window(DATA, physical=False), **IDS)

    def test_a_window_without_labels_is_refused_rather_than_named_by_index(self) -> None:
        with pytest.raises(ValueError, match="label"):
            to_eeg(window(DATA, labels=None), **IDS)


MICRO = "\u00b5V"
GREEK = "\u03bcV"


def mixed(data, units, types=None) -> Window:
    """A window as ``read_window`` builds one: ``unit`` is None because the channels differ."""
    shared = units[0] if len(set(units)) == 1 and units[0] else None
    labels = tuple(f"E{row + 1}" for row in range(len(units)))
    return dataclasses.replace(window(data, unit=shared, labels=labels), units=tuple(units), types=types)


def noise(*spreads: float) -> np.ndarray:
    """One channel per spread: Gaussian samples of that standard deviation on a large offset."""
    samples = np.random.default_rng(0).standard_normal((len(spreads), 20000))
    return (samples + 100.0) * np.asarray(spreads)[:, None]


class TestOneRowPerLabel:
    @pytest.mark.parametrize("estimate_units", [False, True])
    @pytest.mark.parametrize("units", [("uV",) * 3, ("V", "uV", "mV"), ("n/a",) * 3])
    def test_one_sample_as_a_vector_is_refused(self, units, estimate_units: bool) -> None:
        """Multiplied by a column of factors, a vector would become three identical rows."""
        source = dataclasses.replace(mixed([[10.0], [20.0], [30.0]], units), data=np.array([10.0, 20.0, 30.0]))

        with pytest.raises(ValueError, match=r"shape \(3,\) for 3 labels"):
            to_eeg(source, **IDS, estimate_units=estimate_units)

    @pytest.mark.parametrize("units", [("uV", "uV"), ("V", "uV"), ("n/a", "n/a")])
    def test_one_row_under_two_labels_is_refused(self, units) -> None:
        with pytest.raises(ValueError, match=r"shape \(1, 4\) for 2 labels"):
            to_eeg(mixed(DATA[:1], units), **IDS, estimate_units=True)

    def test_one_sample_of_three_channels_is_kept(self) -> None:
        eeg = to_eeg(mixed([[10.0], [20.0], [30.0]], ("uV", "uV", "mV")), **IDS)

        assert eeg["data"].tolist() == [[10.0], [20.0], [30000.0]]
        assert (eeg["nbchan"], eeg["pnts"]) == (3, 1)


class TestChannelUnits:
    def test_each_row_is_converted_by_its_own_unit(self) -> None:
        eeg = to_eeg(mixed(DATA, ("V", "uV", "mV")), **IDS)

        np.testing.assert_array_equal(eeg["data"], np.asarray(DATA) * [[1e6], [1.0], [1e3]])
        assert eeg["etc"]["nemar"]["units"] == {
            "channels": [
                {"label": "E1", "stated": "V", "factor": 1e6, "source": "stated"},
                {"label": "E2", "stated": "uV", "factor": 1.0, "source": "stated"},
                {"label": "E3", "stated": "mV", "factor": 1e3, "source": "stated"},
            ]
        }

    def test_the_spellings_of_microvolts_mix(self) -> None:
        eeg = to_eeg(mixed(DATA, ("uV", MICRO, GREEK)), **IDS)

        np.testing.assert_array_equal(eeg["data"], np.asarray(DATA))
        assert [channel["stated"] for channel in eeg["etc"]["nemar"]["units"]["channels"]] == ["uV", MICRO, GREEK]

    @pytest.mark.parametrize(
        "unit",
        [
            "Boolean",
            "DegC",
            "%",
            "bpm",
            "au",
            "nS",
            "nA",
            "ID+M-E",
            "uV^2",
            "V/m",
            "uV/bit",
            "V^2 Hz",
            "vol",
            "[%]",
            "rms",
            "?",
        ],
    )
    def test_a_unit_that_is_not_a_voltage_passes_through_unscaled(self, unit: str) -> None:
        """Even on a channel typed EEG, which is how nm000185 types its temperature."""
        eeg = to_eeg(mixed(DATA, ("V", "V", unit), ("EEG", "EEG", "EEG")), **IDS)

        assert eeg["data"][2].tolist() == DATA[2]
        assert eeg["data"][0].tolist() == [1e6, 2e6, 3e6, 4e6]
        assert eeg["etc"]["nemar"]["units"]["channels"][2] == {
            "label": "E3",
            "stated": unit,
            "factor": None,
            "source": "none",
        }

    @pytest.mark.parametrize("estimate_units", [False, True])
    @pytest.mark.parametrize("types", [None, ("EEG", "eeg", "EEG"), ("EEG", "", "EEG")])
    @pytest.mark.parametrize(
        "unit",
        [
            "nV",
            "uv",
            "v",
            "KV",
            "mv",
            " uV ",
            "\u00b5v",
            "\u03bcv",
            "volt",
            "Volts",
            "microvolt",
            "MicroVolts",
            "uVolts",
            "milli volts",
            "m V",
            "\u00b5 V",
            "\u33b7",
            "\uff55\uff36",
            "[mV]",
            "(uV)",
            "mV.",
            "uVrms",
            "uV RMS",
            "Vrms",
            "mV (rms)",
            "mV [RMS]",
            "mV DC",
            "V (DC)",
            "uV peak-to-peak",
            "microvolts AC coupled",
            "uVpp",
            "\u00c2\u00b5V",
            "\u00ce\u00bcV",
            "\ufffdV",
            "?V",
        ],
    )
    def test_an_eeg_channel_in_a_voltage_the_table_lacks_is_refused_by_name(
        self, unit: str, types, estimate_units: bool
    ) -> None:
        """Kept unscaled it would sit beside microvolts at another size, and an estimate would
        overrule what the file states."""
        with pytest.raises(ValueError, match="cannot read") as caught:
            to_eeg(mixed(DATA, ("uV", unit, "uV"), types), **IDS, estimate_units=estimate_units)

        assert f"E2 ({unit!r})" in str(caught.value)
        assert "E1" not in str(caught.value) and "E3" not in str(caught.value)

    @pytest.mark.parametrize("unit", ["nV", "uv", "microvolts"])
    def test_another_type_in_a_voltage_the_table_lacks_passes_through_unscaled(self, unit: str) -> None:
        eeg = to_eeg(mixed(DATA, ("V", "V", unit), ("EEG", "EEG", "MISC")), **IDS)

        assert eeg["data"][2].tolist() == DATA[2]
        channel = eeg["etc"]["nemar"]["units"]["channels"][2]
        assert (channel["stated"], channel["factor"], channel["source"]) == (unit, None, "none")

    @pytest.mark.parametrize(
        "missing",
        [None, "", " ", "n/a", "N/A", "nan", "NaN", "NA", "n.a.", "N.A.", "none", "None", "null", "Unknown", "-"],
    )
    @pytest.mark.parametrize("types", [None, ("EEG", "eeg", "EEG"), ("EEG", "", "EEG")])
    def test_an_eeg_channel_without_a_unit_is_refused_by_name(self, missing: str | None, types) -> None:
        with pytest.raises(ValueError, match=r"no unit.*: E2\b.*estimate_units") as caught:
            to_eeg(mixed(DATA, ("uV", missing, "uV"), types), **IDS)

        assert "E1" not in str(caught.value) and "E3" not in str(caught.value)

    @pytest.mark.parametrize("estimate_units", [False, True])
    def test_another_type_without_a_unit_passes_through_unscaled(self, estimate_units: bool) -> None:
        source = mixed(DATA, ("V", "V", "n/a"), ("EEG", "EEG", "MISC"))

        eeg = to_eeg(source, **IDS, estimate_units=estimate_units)

        assert eeg["data"][2].tolist() == DATA[2]
        record = eeg["etc"]["nemar"]["units"]
        assert (record["channels"][2]["factor"], record["channels"][2]["source"]) == (None, "none")
        assert "estimate" not in record

    def test_a_uniform_window_is_unchanged_whether_or_not_it_lists_its_units(self) -> None:
        for unit, factor in (("uV", 1.0), (MICRO, 1.0), ("mV", 1e3), ("V", 1e6)):
            listed = to_eeg(mixed(DATA, (unit,) * 3), **IDS, estimate_units=True)

            assert listed["data"].tobytes() == (np.asarray(DATA) * factor).tobytes()
            assert set(listed["etc"]["nemar"]) == {"dataset_id", "store", "index_sha256", "reader"}

    def test_a_window_with_no_voltage_at_all_is_refused(self) -> None:
        """``data`` is documented as microvolts, and here no row of it would be."""
        for units in (("T", "T", "T"), ("T", "T", "Boolean"), ("n/a", "n/a", "n/a")):
            with pytest.raises(ValueError, match="voltage"):
                to_eeg(mixed(DATA, units, ("MEG", "MEG", "TRIG")), **IDS, estimate_units=True)

    @pytest.mark.parametrize("estimate_units", [False, True])
    @pytest.mark.parametrize("shared", ["n/a", "", None])
    def test_channel_units_correct_a_window_whose_shared_unit_states_nothing(self, shared, estimate_units) -> None:
        """``read_window`` sets ``unit`` to ``n/a`` when every row says so, and the refusal asks for ``units``."""
        source = window([[1e-5, 2e-5], [1e-2, 2e-2]], unit=shared, labels=("E1", "E2"))
        corrected = dataclasses.replace(source, units=("V", "mV"))

        eeg = to_eeg(corrected, **IDS, estimate_units=estimate_units)

        np.testing.assert_allclose(eeg["data"], [[10.0, 20.0], [10.0, 20.0]])
        record = eeg["etc"]["nemar"]["units"]
        assert [(row["stated"], row["factor"], row["source"]) for row in record["channels"]] == [
            ("V", 1e6, "stated"),
            ("mV", 1e3, "stated"),
        ]
        assert "estimate" not in record

    def test_a_shared_unit_that_states_a_voltage_still_speaks_for_every_row(self) -> None:
        source = dataclasses.replace(window(DATA, unit="uV"), units=("V", "V", "V"))

        np.testing.assert_array_equal(to_eeg(source, **IDS)["data"], np.asarray(DATA))

    @pytest.mark.parametrize("shared", [None, "n/a", "uV"])
    def test_a_units_length_mismatch_names_to_eeg(self, shared: str | None) -> None:
        source = dataclasses.replace(window(DATA, unit=shared), units=("uV", "V"))

        with pytest.raises(ValueError, match=r"to_eeg found 2 entries in Window.units for 3 channels"):
            to_eeg(source, **IDS)


class TestEstimatedUnits:
    @pytest.mark.parametrize(("unit", "factor"), [("V", 1e6), ("mV", 1e3), ("uV", 1.0)])
    @pytest.mark.parametrize("microvolts", [1.0, 20.0, 500.0])
    def test_the_unit_is_the_one_nearest_20_microvolts(self, unit: str, factor: float, microvolts: float) -> None:
        data = noise(*[microvolts / factor] * 3)

        eeg = to_eeg(mixed(data, ("n/a",) * 3, ("EEG", "", "EEG")), **IDS, estimate_units=True)

        np.testing.assert_array_equal(eeg["data"], data * factor)
        record = eeg["etc"]["nemar"]["units"]
        assert record["channels"][1] == {"label": "E2", "stated": "n/a", "factor": factor, "source": "estimated"}
        assert record["estimate"]["unit"] == unit
        # 1.4826 times the median absolute deviation is the standard deviation of Gaussian samples.
        assert record["estimate"]["spread_uv"] == pytest.approx(microvolts, rel=0.05)

    def test_one_estimate_is_shared_and_flat_or_stated_channels_have_no_say(self) -> None:
        """Three channels in volts, one of them as large as a detached electrode's, with two flat
        ones and a stated one. An estimate per channel would give the large one another unit."""
        data = np.vstack([noise(20e-6, 25e-6, 30000e-6), np.zeros((2, 20000)), noise(900.0)])
        source = mixed(data, ("n/a", "n/a", "n/a", "n/a", "n/a", "uV"))

        eeg = to_eeg(source, **IDS, estimate_units=True)

        record = eeg["etc"]["nemar"]["units"]
        assert [channel["factor"] for channel in record["channels"]] == [1e6] * 5 + [1.0]
        assert [channel["source"] for channel in record["channels"]] == ["estimated"] * 5 + ["stated"]
        assert record["estimate"]["spread_uv"] == pytest.approx(25.0, rel=0.05)
        assert record["estimate"]["channels_used"] == 3

    def test_a_window_that_carries_no_units_at_all_states_none_on_every_row(self) -> None:
        source = window(noise(20e-6, 20e-6, 20e-6), unit=None)
        assert source.units is None

        eeg = to_eeg(source, **IDS, estimate_units=True)

        np.testing.assert_array_equal(eeg["data"], source.data * 1e6)
        record = eeg["etc"]["nemar"]["units"]
        assert record["channels"][0] == {"label": "E1", "stated": None, "factor": 1e6, "source": "estimated"}
        assert (record["estimate"]["unit"], record["estimate"]["channels_used"]) == ("V", 3)

    def test_a_window_that_carries_no_units_at_all_is_refused_by_default(self) -> None:
        with pytest.raises(ValueError, match="no unit.*E1, E2, E3.*estimate_units"):
            to_eeg(window(noise(20.0, 20.0, 20.0), unit=None), **IDS)

    @pytest.mark.parametrize("estimate_units", [False, True])
    def test_stored_counts_are_never_given_a_unit(self, estimate_units: bool) -> None:
        with pytest.raises(ValueError, match="stored counts"):
            to_eeg(window(noise(20.0, 20.0, 20.0), unit=None, physical=False), **IDS, estimate_units=estimate_units)

    def test_samples_that_are_not_finite_are_left_out(self) -> None:
        data = noise(20.0, 20.0)
        data[0, :5000] = np.nan
        data[0, 5000:9000] = np.inf
        data[0, 9000::3] = -np.inf
        data[1] = np.nan

        eeg = to_eeg(mixed(data, ("n/a", "n/a")), **IDS, estimate_units=True)

        estimate = eeg["etc"]["nemar"]["units"]["estimate"]
        assert estimate["spread_uv"] == pytest.approx(20.0, rel=0.05)
        assert (estimate["unit"], estimate["channels_used"]) == ("uV", 1)
        np.testing.assert_array_equal(eeg["data"], data)

    @pytest.mark.parametrize("stored", [0.5e-6, 610.0, 32000.0])
    def test_an_implausible_spread_is_refused(self, stored: float) -> None:
        """Below 0.6 microvolts as volts, just over 600 as microvolts, and raw converter counts."""
        with pytest.raises(ValueError, match="outside 0.6 to 600"):
            to_eeg(mixed(noise(stored, stored), ("n/a", "n/a")), **IDS, estimate_units=True)

    @pytest.mark.parametrize("drift", [602.0, 701.0, 1000.0, 3000.0])
    def test_slow_drift_does_not_move_the_estimate_to_the_next_unit(self, drift: float) -> None:
        """A ramp over the whole recording whose own spread is ``drift`` microvolts, under 20
        microvolts of noise. The spread of the whole channel would be past 600 in volts and so
        read as 0.6 to 3 in millivolts."""
        ramp = np.linspace(0.0, drift * 4 / 1.4826, 20000)
        data = (noise(20.0, 20.0, 20.0) + ramp * [[1.0], [1.2], [-0.9]]) * 1e-6

        eeg = to_eeg(mixed(data, ("n/a",) * 3), **IDS, estimate_units=True)

        estimate = eeg["etc"]["nemar"]["units"]["estimate"]
        assert estimate["unit"] == "V"
        assert 20.0 < estimate["spread_uv"] < 50.0

    def test_the_spread_is_that_of_one_second_and_the_last_part_second_is_left_out(self) -> None:
        """One second at 20 microvolts, then most of a second a thousand times as large."""
        data = noise(20.0)
        short = np.hstack([data[:, :250], data[:, :249] * 1000.0])

        eeg = to_eeg(mixed(short, ("n/a",)), **IDS, estimate_units=True)

        assert eeg["etc"]["nemar"]["units"]["estimate"]["spread_uv"] == pytest.approx(20.0, rel=0.2)

    def test_one_full_second_is_enough(self) -> None:
        eeg = to_eeg(mixed(noise(20.0, 20.0)[:, :250], ("n/a", "n/a")), **IDS, estimate_units=True)

        assert eeg["etc"]["nemar"]["units"]["estimate"]["unit"] == "uV"

    def test_the_spread_is_that_of_the_typical_second_of_the_whole_recording(self) -> None:
        """240 seconds, the first 90 of them an artifact 20 times as large."""
        data = np.tile(noise(20.0), 3)
        data[:, : 90 * 250] *= 20.0

        eeg = to_eeg(mixed(data, ("n/a",)), **IDS, estimate_units=True)

        assert eeg["etc"]["nemar"]["units"]["estimate"]["spread_uv"] == pytest.approx(20.0, rel=0.1)

    @pytest.mark.parametrize("n_samples", [1, 2, 25, 249])
    def test_less_than_one_second_is_refused_and_not_called_flat(self, n_samples: int) -> None:
        """In a few samples slow EEG barely moves, so microvolts would read as millivolts."""
        slow = 20.0 * np.sin(2 * np.pi * np.arange(n_samples) / RATE)

        with pytest.raises(ValueError, match=rf"needs one full second.*250.*has {n_samples}\b") as caught:
            to_eeg(mixed([slow, slow], ("n/a", "n/a")), **IDS, estimate_units=True)

        assert "flat" not in str(caught.value)

    @pytest.mark.parametrize(("rate", "n_samples"), [(1000.0, 999), (499.7, 499), (100.0, 99)])
    def test_one_second_is_measured_at_the_rate_of_the_window(self, rate: float, n_samples: int) -> None:
        def at_rate(samples):
            return dataclasses.replace(mixed(samples, ("n/a",)), rate=rate)

        with pytest.raises(ValueError, match="needs one full second"):
            to_eeg(at_rate(noise(20.0)[:, :n_samples]), **IDS, estimate_units=True)
        eeg = to_eeg(at_rate(noise(20.0)[:, : n_samples + 1]), **IDS, estimate_units=True)

        assert eeg["etc"]["nemar"]["units"]["estimate"]["unit"] == "uV"

    @pytest.mark.parametrize(
        ("rate", "n_samples"),
        [(5000.000002, 10000), (20000.000005, 40000), (2000.00000015, 20000), (5000.000002, 5000)],
    )
    def test_a_rate_just_above_a_whole_number_stays_inside_the_window(self, rate: float, n_samples: int) -> None:
        """The first three count a last second that ends one sample past the window; the last one has a
        single second, which was always measured."""
        samples = np.random.default_rng(0).standard_normal((1, n_samples)) * 20e-6
        source = dataclasses.replace(mixed(samples, ("n/a",)), rate=rate)

        estimate = to_eeg(source, **IDS, estimate_units=True)["etc"]["nemar"]["units"]["estimate"]

        assert estimate["unit"] == "V"
        assert estimate["spread_uv"] == pytest.approx(20.0, rel=0.1)

    def test_a_partial_second_at_a_fractional_rate_is_not_measured(self) -> None:
        """At 128.25 Hz, 128 samples are 0.998 s and 256 are 1.996 s: no second, and one."""
        rate = 128.25
        time = np.arange(256) / rate
        volts = np.sin(2 * np.pi * 10 * time) * np.where(time < 1, 20e-6, 1600e-6)

        def estimate(n_samples):
            source = dataclasses.replace(mixed([volts[:n_samples]], ("n/a",)), rate=rate)
            return to_eeg(source, **IDS, estimate_units=True)["etc"]["nemar"]["units"]["estimate"]

        with pytest.raises(ValueError, match="needs one full second"):
            estimate(128)
        assert estimate(129)["unit"] == "V"
        assert estimate(256) == estimate(129)

    @pytest.mark.parametrize("rate", [100.5, 128.25, 249.7])
    def test_seconds_at_a_fractional_rate_do_not_drift_from_the_clock(self, rate: float) -> None:
        """Checked against each second picked out by its samples' times, over more than one batch of seconds."""
        samples = noise(20.0)[0]
        second_of = np.floor(np.arange(samples.size) / rate).astype(int)
        samples = samples * np.where(second_of % 3 == 2, 20.0, 1.0)
        spreads = []
        for second in range(math.floor(samples.size / rate)):
            values = samples[second_of == second][: math.floor(rate)]
            spreads.append(1.4826 * np.median(np.abs(values - np.median(values))))

        source = dataclasses.replace(mixed([samples], ("n/a",)), rate=rate)
        estimate = to_eeg(source, **IDS, estimate_units=True)["etc"]["nemar"]["units"]["estimate"]

        assert estimate["spread_uv"] == pytest.approx(np.median(spreads), rel=1e-9)

    @pytest.mark.parametrize("rate", [0.3, 1.0, 1.4, 1.6, 1.99])
    def test_a_rate_with_one_sample_a_second_is_refused_and_not_called_flat(self, rate: float) -> None:
        source = dataclasses.replace(mixed(noise(20.0), ("n/a",)), rate=rate)

        with pytest.raises(ValueError, match="at least two samples a second") as caught:
            to_eeg(source, **IDS, estimate_units=True)

        assert "flat" not in str(caught.value)

    def test_an_estimate_leaves_out_a_channel_that_states_nanoamperes(self) -> None:
        eeg = to_eeg(mixed(noise(20.0, 20.0, 20.0), ("n/a", "NA", "nA")), **IDS, estimate_units=True)

        record = eeg["etc"]["nemar"]["units"]
        assert record["estimate"]["channels_used"] == 2
        assert [row["source"] for row in record["channels"]] == ["estimated", "estimated", "none"]

    def test_a_second_counts_only_with_half_its_samples_finite(self) -> None:
        """80 seconds, 50 of them with 124 of 250 samples finite and ten times as large."""
        data = noise(20.0, 20.0)
        seconds = data[0].reshape(80, 250)
        seconds[:50] *= 10.0
        seconds[:50, 124:] = np.nan

        eeg = to_eeg(mixed(data[:1], ("n/a",)), **IDS, estimate_units=True)
        assert eeg["etc"]["nemar"]["units"]["estimate"]["spread_uv"] == pytest.approx(20.0, rel=0.05)

        seconds[:50, 124] = seconds[:50, 123]
        eeg = to_eeg(mixed(data[:1], ("n/a",)), **IDS, estimate_units=True)
        assert eeg["etc"]["nemar"]["units"]["estimate"]["spread_uv"] > 40.0

    def test_channels_without_finite_samples_are_not_called_flat(self) -> None:
        data = np.vstack([np.full((1, 500), np.nan), np.full((1, 500), 7.0)])

        with pytest.raises(ValueError, match=r"too few finite samples: E1\b.*flat: E2\b"):
            to_eeg(mixed(data, ("n/a", "n/a")), **IDS, estimate_units=True)
        with pytest.raises(ValueError, match=r"too few finite samples: E1\b") as caught:
            to_eeg(mixed(data[:1], ("n/a",)), **IDS, estimate_units=True)
        assert "flat" not in str(caught.value)

    def test_whole_numbers_and_single_precision_on_a_large_offset(self) -> None:
        whole = np.round(noise(20.0, 20.0)).astype(np.int16)
        single = ((noise(20.0, 20.0) - 2000.0) * 1e-6 + 0.3).astype(np.float32)

        for data, unit, factor in ((whole, "uV", 1.0), (single, "V", 1e6)):
            source = dataclasses.replace(mixed(data, ("n/a", "n/a")), data=data)

            eeg = to_eeg(source, **IDS, estimate_units=True)

            estimate = eeg["etc"]["nemar"]["units"]["estimate"]
            assert (estimate["unit"], estimate["channels_used"]) == (unit, 2)
            assert estimate["spread_uv"] == pytest.approx(20.0, rel=0.05)
            np.testing.assert_array_equal(eeg["data"], data.astype(np.float64) * factor)

    def test_flat_channels_alone_are_refused(self) -> None:
        with pytest.raises(ValueError, match="flat: E1, E2"):
            to_eeg(mixed(np.full((2, 500), 7.0), ("n/a", "n/a")), **IDS, estimate_units=True)

    @pytest.mark.parametrize("types", [None, ("EEG", "", "EEG", "")])
    @pytest.mark.parametrize(
        ("rate", "rows"),
        [
            pytest.param(250.0, np.zeros((2, 20000)), id="flat"),
            pytest.param(250.0, np.full((2, 20000), np.nan), id="no finite sample"),
            pytest.param(250.0, noise(32000.0, 32000.0), id="implausible"),
            pytest.param(250.0, np.ones((2, 249)), id="under one second"),
            pytest.param(1.6, noise(20.0, 20.0), id="under two samples a second"),
        ],
    )
    def test_a_refused_estimate_keeps_its_rows_when_another_eeg_channel_states_a_voltage(
        self, rate: float, rows, types
    ) -> None:
        eeg_rows = noise(20e-6, 20.0)[:, : rows.shape[1]]
        data = np.vstack([eeg_rows[:1], rows[:1], eeg_rows[1:], rows[1:]])
        source = dataclasses.replace(mixed(data, ("V", "n/a", "uV", ""), types), rate=rate)

        eeg = to_eeg(source, **IDS, estimate_units=True)

        np.testing.assert_array_equal(eeg["data"], data * [[1e6], [1.0], [1.0], [1.0]])
        record = eeg["etc"]["nemar"]["units"]
        assert record == {
            "channels": [
                {"label": "E1", "stated": "V", "factor": 1e6, "source": "stated"},
                {"label": "E2", "stated": "n/a", "factor": None, "source": "estimate_refused"},
                {"label": "E3", "stated": "uV", "factor": 1.0, "source": "stated"},
                {"label": "E4", "stated": "", "factor": None, "source": "estimate_refused"},
            ]
        }

    @pytest.mark.parametrize(
        ("unit", "channel_type"), [("uV", "EOG"), ("DegC", "EEG"), ("Boolean", "TRIG"), ("n/a", "EEG")]
    )
    def test_a_refused_estimate_is_raised_when_no_eeg_channel_states_a_voltage(
        self, unit: str, channel_type: str
    ) -> None:
        """A voltage on a channel of another type, or another quantity on an EEG channel, says nothing of the EEG."""
        source = mixed(noise(20.0, 32000.0), (unit, "n/a"), (channel_type, "EEG"))
        if unit == "n/a":
            source = dataclasses.replace(source, data=noise(32000.0, 32000.0))

        with pytest.raises(ValueError, match="outside 0.6 to 600.*E2"):
            to_eeg(source, **IDS, estimate_units=True)

    def test_a_stated_voltage_does_not_make_the_estimate_optional(self) -> None:
        """Without ``estimate_units`` the missing unit is still refused, and an unread voltage always is."""
        data = np.vstack([noise(20.0), np.zeros((1, 20000))])
        with pytest.raises(ValueError, match="no unit.*E2.*estimate_units"):
            to_eeg(mixed(data, ("uV", "n/a")), **IDS)
        with pytest.raises(ValueError, match="cannot read the voltage unit.*E2"):
            to_eeg(mixed(data, ("uV", "nV")), **IDS, estimate_units=True)

    def test_the_window_is_not_changed(self) -> None:
        source = mixed(noise(20e-6, 20e-6), ("n/a", "n/a"))
        before = source.data.copy()

        to_eeg(source, **IDS, estimate_units=True)

        np.testing.assert_array_equal(source.data, before)


class TestEegprepAcceptsIt:
    def test_eeg_checkset_keeps_the_core_fields(self) -> None:
        eeg_checkset = pytest.importorskip("eegprep").eeg_checkset
        eeg = to_eeg(window(DATA), **IDS)

        checked = eeg_checkset(eeg)

        assert (checked["nbchan"], checked["srate"], checked["pnts"]) == (3, RATE, 4)
        assert checked["data"].shape == (3, 4)

    def test_selecting_eeg_by_type_drops_the_ecg_channel(self) -> None:
        pop_select = pytest.importorskip("eegprep").pop_select
        eeg = to_eeg(dataclasses.replace(window(DATA), types=("EEG", "EEG", "ECG")), **IDS)

        selected = pop_select(eeg, chantype=["EEG"])

        assert [chanloc["labels"] for chanloc in selected["chanlocs"]] == ["E1", "E2"]
        assert selected["data"].tolist() == DATA[:2]

    def test_eeg_checkset_keeps_the_filled_locations(self) -> None:
        eeg_checkset = pytest.importorskip("eegprep").eeg_checkset
        attributes = stated({"E1": ALS_MM["E1"], "E3": ALS_MM["E3"]}, "EEGLAB", "mm")
        eeg = to_eeg(located(attributes), **IDS)

        checked = eeg_checkset(eeg)

        for before, after in zip(eeg["chanlocs"], checked["chanlocs"], strict=True):
            assert after["labels"] == before["labels"]
            if np.size(before["X"]):
                assert [after[field] for field in FIELDS] == [before[field] for field in FIELDS]
        assert np.size(checked["chanlocs"][1]["X"]) == 0


# Three electrodes in EEGLAB's ALS frame (+X toward the nose, +Y to the left, +Z up), in
# millimeters: on the midline toward the nose, on the vertex, and on the left. Every test of
# the conversion states them in another frame or unit and expects these back.
ALS_MM = {"E1": (98.7, 0.0, 52.1), "E2": (0.0, 0.0, 110.5), "E3": (0.0, 83.2, 0.0)}
FIELDS = ("X", "Y", "Z", "sph_theta", "sph_phi", "sph_radius", "theta", "radius")
# What eegprep's own coords_ALS_to_angular gives for E1, kept as numbers so a test can
# disagree with the code under test.
E1_SPH_PHI = 27.827879865538932
E1_RADIUS = 0.3454006674136726

# The BIDS coordinate-systems appendix: ALS is EEGLAB's own frame, RAS is turned into it.
ALS_SYSTEMS = ["EEGLAB", "EEGLAB-HJ", "CTF", "4DBti", "KitYokogawa"]
RAS_SYSTEMS = [
    "CapTrak",
    "NeuromagElektaMEGIN",
    "ElektaNeuromag",
    "ChietiItab",
    # The standard template identifiers, and the deprecated spellings the appendix keeps.
    "ICBM452AirSpace",
    "ICBM452Warp5Space",
    "IXI549Space",
    "fsaverage",
    "fsaverageSym",
    "fsLR",
    "MNIColin27",
    "MNI152Lin",
    *(f"MNI152NLin2009{version}{symmetry}" for version in "abc" for symmetry in ("Sym", "Asym")),
    "MNI152NLin6Sym",
    "MNI152NLin6ASym",
    "MNI152NLin6Asym",
    "MNI305",
    "NIHPD",
    "OASIS30AntsOASISAnts",
    "OASIS30Atropos",
    "Talairach",
    "UNCInfant",
    "fsaverage3",
    "fsaverage4",
    "fsaverage5",
    "fsaverage6",
    "fsaveragesym",
    *(f"UNCInfant{age}V{volume}" for age in "012" for volume in ("21", "22", "23")),
]
UNIT_SCALES = {"mm": 1.0, "cm": 0.1, "m": 0.001}


def declared(system: str, unit: str) -> dict[str, tuple[float, float, float]]:
    """``ALS_MM`` as a dataset in ``system`` and ``unit`` would state it: a RAS frame names the
    left of the head by a negative x and the nose by +y."""
    scale = UNIT_SCALES[unit]
    ras = system in RAS_SYSTEMS
    return {
        label: tuple(value * scale for value in ((-y, x, z) if ras else (x, y, z)))
        for label, (x, y, z) in ALS_MM.items()
    }


def stated(positions, system: str = "EEGLAB", units: str = "mm", **optional: str) -> ElectrodeAttributes:
    return ElectrodeAttributes(positions=positions, coordinate_system=system, coordinate_units=units, **optional)


def located(attributes: ElectrodeAttributes | None) -> Window:
    return dataclasses.replace(window(DATA), electrodes=attributes)


def locations_of(eeg: dict) -> dict:
    return eeg["etc"]["nemar"]["locations"]


class TestElectrodeAttributes:
    def test_entries_that_are_not_three_finite_numbers_are_dropped(self) -> None:
        stored = {
            "E1": [1.0, 2.0, 3.0],
            "E2": [float("nan"), 0.0, 0.0],
            "E3": [0.0, float("inf"), 0.0],
            "E4": [1.0, 2.0],
            "E5": ["1", 2, 3],
            "E6": [True, 0, 0],
            "E7": None,
            "E8": [1, 2, 3, 4],
            "E9": [4, 5, 6],
        }

        attributes = ElectrodeAttributes.from_attributes({"electrode_positions": stored})

        assert attributes.positions == {"E1": (1.0, 2.0, 3.0), "E9": (4.0, 5.0, 6.0)}

    def test_an_integer_too_large_for_a_float_is_a_channel_with_no_position(self) -> None:
        """``float`` raises ``OverflowError`` from 2**1024 - 2**970 up, which a reader of JSON
        integers as binary64 sees as an infinity: a channel without a position, and no refusal
        of the store. Below that it is the largest float."""
        stored = {
            "E1": [1, 2, 10**399],
            "E2": [-(10**399), 2, 3],
            "E3": [0, 0, 2**1024 - 2**970],
            "E4": [0, 0, 2**1024 - 2**970 - 1],
            "E5": [4, 5, 6],
        }

        attributes = ElectrodeAttributes.from_attributes({"electrode_positions": stored})

        assert attributes.positions == {"E4": (0.0, 0.0, sys.float_info.max), "E5": (4.0, 5.0, 6.0)}

    def test_every_zero_is_positive_zero(self) -> None:
        """NEMAR's locations digest hashes every zero as +0, so two stores that differ only in
        the sign of a zero are one store, and the reader hands the same numbers for both."""
        stored = {"E1": [-0.0, 0.0, -0.0], "E2": [0, -0.0, 5], "E3": [-1.5, 0.0, -0.0]}

        attributes = ElectrodeAttributes.from_attributes({"electrode_positions": stored})

        assert {label: [repr(axis) for axis in xyz] for label, xyz in attributes.positions.items()} == {
            "E1": ["0.0", "0.0", "0.0"],
            "E2": ["0.0", "0.0", "5.0"],
            "E3": ["-1.5", "0.0", "0.0"],
        }

    @pytest.mark.parametrize("stored", [[], ["E1", "E2"], [[1, 2, 3]], "E1 1 2 3", 3, 1.5, True, False])
    def test_a_position_map_that_is_not_an_object_is_refused_by_name(self, stored) -> None:
        """A store that states positions in a shape no entry can be read from is not a store
        without positions: NEMAR's locations digest refuses it too. The refusal has a type of
        its own, so a caller records why the read failed without parsing a message."""
        with pytest.raises(ElectrodePositionsNotAnObject, match=f"is a {type(stored).__name__}") as caught:
            ElectrodeAttributes.from_attributes({"electrode_positions": stored})

        assert isinstance(caught.value, IndexError_)

    def test_a_null_position_map_states_no_positions(self) -> None:
        assert ElectrodeAttributes.from_attributes({"electrode_positions": None}) is None

    def test_no_position_map_is_no_attributes_whatever_else_is_there(self) -> None:
        assert ElectrodeAttributes.from_attributes({"electrode_coordinate_system": "CapTrak"}) is None
        assert ElectrodeAttributes.from_attributes({}) is None

    def test_a_missing_system_or_unit_is_the_empty_string_the_converter_writes(self) -> None:
        attributes = ElectrodeAttributes.from_attributes({"electrode_positions": {"E1": [1, 2, 3]}})

        assert (attributes.coordinate_system, attributes.coordinate_units) == ("", "")
        assert (attributes.source, attributes.file) == (None, None)

    def test_the_source_word_and_file_are_kept_only_when_they_are_text(self) -> None:
        stored = {"electrode_positions": {"E1": [1, 2, 3]}}

        text = ElectrodeAttributes.from_attributes(
            {**stored, "electrode_positions_source": "dataset", "electrode_positions_file": "electrodes.tsv"}
        )
        junk = ElectrodeAttributes.from_attributes(
            {**stored, "electrode_positions_source": 3, "electrode_positions_file": ""}
        )

        assert (text.source, text.file) == ("dataset", "electrodes.tsv")
        assert (junk.source, junk.file) == (None, None)


class TestLocations:
    def test_a_window_without_attributes_is_labels_only_as_before(self) -> None:
        eeg = to_eeg(window(DATA), **IDS)

        assert eeg["chanlocs"] == [{"labels": "E1"}, {"labels": "E2"}, {"labels": "E3"}]
        assert eeg["chaninfo"] == {}
        assert "locations" not in eeg["etc"]["nemar"]

    @pytest.mark.parametrize("unit", UNIT_SCALES)
    @pytest.mark.parametrize("system", ALS_SYSTEMS + RAS_SYSTEMS)
    def test_every_accepted_system_and_unit_gives_the_same_locations(self, system: str, unit: str) -> None:
        eeg = to_eeg(located(stated(declared(system, unit), system, unit)), **IDS)

        by_label = {loc["labels"]: loc for loc in eeg["chanlocs"]}
        for label, expected in ALS_MM.items():
            assert [by_label[label][axis] for axis in "XYZ"] == pytest.approx(expected, abs=1e-9)
        # The nose, the vertex and the left ear, whose angles are known without arithmetic.
        e1, e2, e3 = (by_label[label] for label in ("E1", "E2", "E3"))
        assert (e1["sph_theta"], e1["theta"]) == pytest.approx((0.0, 0.0), abs=1e-9)
        assert (e1["sph_phi"], e1["radius"]) == pytest.approx((E1_SPH_PHI, E1_RADIUS), abs=1e-9)
        assert e1["sph_radius"] == pytest.approx(math.hypot(98.7, 52.1), abs=1e-9)
        assert (e2["sph_phi"], e2["radius"]) == pytest.approx((90.0, 0.0), abs=1e-9)
        assert (e3["sph_theta"], e3["theta"], e3["radius"]) == pytest.approx((90.0, -90.0, 0.5), abs=1e-9)
        assert locations_of(eeg)["located"] == 3

    @pytest.mark.parametrize(
        ("spelling", "factor"),
        [("MM", 1.0), ("Cm", 10.0), ("M", 1000.0), ("millimeters", 1.0), ("centimeters", 10.0), ("meters", 1000.0)],
    )
    def test_unit_names_are_read_as_the_bids_import_reads_them(self, spelling: str, factor: float) -> None:
        eeg = to_eeg(located(stated({"E1": (1.0, 2.0, 3.0)}, "EEGLAB", spelling)), **IDS)

        assert [eeg["chanlocs"][0][axis] for axis in "XYZ"] == pytest.approx([factor, 2 * factor, 3 * factor])

    @pytest.mark.parametrize(
        ("system", "negative", "positive"),
        [
            # On the negative X axis the sign of a zero Y is the sign of theta: -180 or 180.
            ("EEGLAB", [-1.0, -0.0, 5.0], [-1.0, 0.0, 5.0]),
            ("EEGLAB", [1.0, -0.0, 5.0], [1.0, 0.0, 5.0]),
            ("EEGLAB", [-0.0, 1.0, 5.0], [0.0, 1.0, 5.0]),
            ("EEGLAB", [3.0, 4.0, -0.0], [3.0, 4.0, 0.0]),
            # A midline electrode of a RAS frame: the turn into ALS negates a zero.
            ("CapTrak", [-0.0, -80.0, 40.0], [0.0, -80.0, 40.0]),
            ("CapTrak", [-0.0, 80.0, 40.0], [0.0, 80.0, 40.0]),
        ],
    )
    def test_two_stores_that_differ_only_in_a_signed_zero_give_the_same_chanlocs(
        self, system: str, negative: list[float], positive: list[float]
    ) -> None:
        def chanloc(xyz: list[float]) -> list[bytes]:
            attributes = ElectrodeAttributes.from_attributes(
                {
                    "electrode_positions": {"E1": xyz},
                    "electrode_coordinate_system": system,
                    "electrode_coordinate_units": "mm",
                }
            )
            return [struct.pack(">d", to_eeg(located(attributes), **IDS)["chanlocs"][0][field]) for field in FIELDS]

        assert chanloc(negative) == chanloc(positive)

    def test_a_channel_without_an_entry_gets_no_position_while_the_others_do(self) -> None:
        attributes = stated({"E1": ALS_MM["E1"], "E3": ALS_MM["E3"]})

        eeg = to_eeg(located(attributes), **IDS)

        e1, e2, e3 = eeg["chanlocs"]
        assert (e1["X"], e3["Y"]) == (98.7, 83.2)
        # What the BIDS import leaves for it: its label and an empty array for each field.
        assert set(e2) == {"labels", *FIELDS}
        assert all(np.size(e2[field]) == 0 for field in FIELDS)
        assert locations_of(eeg)["located"] == 2
        assert "reason" not in locations_of(eeg)

    def test_an_entry_belongs_to_exactly_its_label(self) -> None:
        attributes = stated({"e1": ALS_MM["E1"], "E1 ": ALS_MM["E1"], "E2": ALS_MM["E2"]})

        eeg = to_eeg(located(attributes), **IDS)

        assert [np.size(loc.get("X", [])) for loc in eeg["chanlocs"]] == [0, 1, 0]
        assert locations_of(eeg)["located"] == 1

    def test_electrodes_the_recording_lacks_are_ignored(self) -> None:
        attributes = stated({**ALS_MM, "Cz": (0.0, 0.0, 99.0)})

        eeg = to_eeg(located(attributes), **IDS)

        assert [loc["labels"] for loc in eeg["chanlocs"]] == ["E1", "E2", "E3"]
        assert locations_of(eeg)["located"] == 3

    def test_no_entry_matching_any_channel_is_no_positions_and_says_why(self) -> None:
        eeg = to_eeg(located(stated({"Cz": (0.0, 0.0, 99.0)})), **IDS)

        assert eeg["chanlocs"] == [{"labels": "E1"}, {"labels": "E2"}, {"labels": "E3"}]
        assert eeg["chaninfo"] == {}
        assert locations_of(eeg) == {
            "coordinate_system": "EEGLAB",
            "coordinate_units": "mm",
            "located": 0,
            "reason": "no_matching_labels",
        }

    @pytest.mark.parametrize("units", ["", "n/a", "ft", "inches", "µm"])
    def test_an_unknown_unit_gives_no_positions_and_says_why(self, units: str) -> None:
        eeg = to_eeg(located(stated(declared("CapTrak", "m"), "CapTrak", units)), **IDS)

        assert eeg["chanlocs"] == [{"labels": "E1"}, {"labels": "E2"}, {"labels": "E3"}]
        assert eeg["chaninfo"] == {}
        assert locations_of(eeg) == {
            "coordinate_system": "CapTrak",
            "coordinate_units": units,
            "located": 0,
            "reason": "units_unknown",
        }

    @pytest.mark.parametrize(
        "system",
        [
            "",
            "Other",
            "individual",
            "study",
            "scanner",
            "Pixels",
            "ACPC",
            "ScanRAS",
            "captrak",
            "eeglab",
            "EEGLAB ",
            "MNI",
        ],
    )
    def test_an_unknown_system_gives_no_positions_and_says_why(self, system: str) -> None:
        eeg = to_eeg(located(stated(declared("CapTrak", "m"), system, "m")), **IDS)

        assert eeg["chanlocs"] == [{"labels": "E1"}, {"labels": "E2"}, {"labels": "E3"}]
        assert eeg["chaninfo"] == {}
        assert locations_of(eeg) == {
            "coordinate_system": system,
            "coordinate_units": "m",
            "located": 0,
            "reason": "coordinate_system_unknown",
        }

    def test_a_store_with_neither_declared_says_the_unit_first(self) -> None:
        """A dataset with no coordsystem file has both empty. One reason is recorded, and
        the order is the order the conversion needs them: millimeters, then the frame."""
        eeg = to_eeg(located(stated(ALS_MM, "", "")), **IDS)

        assert locations_of(eeg)["reason"] == "units_unknown"

    def test_the_record_carries_what_the_store_said(self) -> None:
        attributes = stated(declared("CapTrak", "m"), "CapTrak", "m", source="dataset", file="electrodes.tsv")

        eeg = to_eeg(located(attributes), **IDS)

        assert locations_of(eeg) == {
            "source": "dataset",
            "file": "electrodes.tsv",
            "coordinate_system": "CapTrak",
            "coordinate_units": "m",
            "located": 3,
        }

    def test_nosedir_is_plus_x_once_locations_are_filled(self) -> None:
        assert to_eeg(located(stated(ALS_MM)), **IDS)["chaninfo"] == {"nosedir": "+X"}

    def test_the_stores_positions_are_not_changed(self) -> None:
        positions = declared("CapTrak", "m")
        attributes = stated(positions, "CapTrak", "m")
        before = dict(attributes.positions)

        to_eeg(located(attributes), **IDS)

        assert attributes.positions == before


def _scalp_electrodes(names: list[str], unit: str) -> dict[str, tuple[float, float, float]]:
    """Points on the upper half of a 90 mm sphere, written as a short decimal in ``unit``,
    as an electrodes file would hold them."""
    rng = np.random.default_rng(7)
    azimuth = rng.uniform(-np.pi, np.pi, len(names))
    elevation = rng.uniform(0.1, np.pi / 2, len(names))
    points = 90.0 * np.stack(
        [np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], axis=1
    )
    digits = {"mm": 2, "cm": 3, "m": 5}[unit]
    return {
        name: tuple(round(float(value) * UNIT_SCALES[unit], digits) for value in point)
        for name, point in zip(names, points, strict=True)
    }


def _write_bids_edf(root: Path, names: list[str], rows: dict, system: str, unit: str) -> Path:
    """A one-recording BIDS dataset whose electrodes file holds ``rows``."""
    pyedflib = pytest.importorskip("pyedflib", reason="needs pyedflib, which eegprep installs")
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0", "DatasetType": "raw"})
    )
    edf = eeg_dir / "sub-01_task-x_eeg.edf"
    writer = pyedflib.EdfWriter(str(edf), len(names), file_type=pyedflib.FILETYPE_EDFPLUS)
    writer.setSignalHeaders(
        [
            {
                "label": name,
                "dimension": "uV",
                "sample_frequency": 100,
                "physical_min": -100,
                "physical_max": 100,
                "digital_min": -32768,
                "digital_max": 32767,
                "transducer": "",
                "prefilter": "",
            }
            for name in names
        ]
    )
    writer.writeSamples(list(np.random.default_rng(0).standard_normal((len(names), 500)) * 20))
    writer.close()
    (eeg_dir / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{name}\tEEG\tuV\n" for name in names)
    )
    (eeg_dir / "sub-01_task-x_electrodes.tsv").write_text(
        "name\tx\ty\tz\n" + "".join(f"{name}\t{x}\t{y}\t{z}\n" for name, (x, y, z) in rows.items())
    )
    (eeg_dir / "sub-01_task-x_coordsystem.json").write_text(
        json.dumps({"EEGCoordinateSystem": system, "EEGCoordinateUnits": unit})
    )
    return edf


# Systems and units whose positions the BIDS import and the Zarr route both read, each by
# the orientation the BIDS coordinate-systems appendix gives it.
SAME_AS_THE_BIDS_IMPORT = [
    ("CTF", "mm"),
    ("4DBti", "m"),
    ("KitYokogawa", "cm"),
    ("CapTrak", "m"),
    ("CapTrak", "cm"),
    ("CapTrak", "mm"),
    ("EEGLAB", "mm"),
    ("EEGLAB", "cm"),
    ("EEGLAB-HJ", "m"),
    ("NeuromagElektaMEGIN", "m"),
    ("ElektaNeuromag", "mm"),
    ("ChietiItab", "cm"),
    ("MNI305", "mm"),
    ("MNI152NLin2009cAsym", "mm"),
    ("MNI152NLin6Asym", "cm"),
    ("Talairach", "mm"),
    ("fsaverage", "m"),
]


class TestTheZarrRouteGivesTheBidsRoutesAnswer:
    """One set of coordinates, written once as an ``electrodes.tsv`` that ``pop_load_frombids``
    reads and once as the root attributes a store carries, which ``to_eeg`` reads."""

    @pytest.mark.parametrize(("system", "unit"), SAME_AS_THE_BIDS_IMPORT)
    def test_same_chanlocs_as_pop_load_frombids(self, tmp_path: Path, system: str, unit: str) -> None:
        pytest.importorskip("bids", reason="needs pybids, the eegprep[pybids] extra")
        pop_load_frombids = pytest.importorskip("eegprep").pop_load_frombids
        names = [f"E{number}" for number in range(1, 13)]
        # E12 has no row, and "Extra" has a row and no channel.
        rows = _scalp_electrodes([*names[:-1], "Extra"], unit)
        edf = _write_bids_edf(tmp_path, names, rows, system, unit)

        from_bids = pop_load_frombids(str(edf), bidsevent=False, infer_locations=False, dtype=np.float64, verbose=False)

        stored = json.loads(
            json.dumps(
                {
                    "electrode_positions": {name: list(xyz) for name, xyz in rows.items()},
                    "electrode_coordinate_system": system,
                    "electrode_coordinate_units": unit,
                }
            )
        )
        source = dataclasses.replace(
            window(np.zeros((len(names), 4)), labels=tuple(names)),
            electrodes=ElectrodeAttributes.from_attributes(stored),
        )
        from_zarr = to_eeg(source, **IDS)

        assert [loc["labels"] for loc in from_zarr["chanlocs"]] == [loc["labels"] for loc in from_bids["chanlocs"]]
        for zarr_loc, bids_loc in zip(from_zarr["chanlocs"], from_bids["chanlocs"], strict=True):
            for field in FIELDS:
                if bids_loc["labels"] == "E12":
                    assert np.size(zarr_loc[field]) == 0
                    assert np.size(bids_loc[field]) == 0
                    continue
                assert zarr_loc[field] == bids_loc[field], (bids_loc["labels"], field)
        assert from_zarr["chaninfo"]["nosedir"] == from_bids["chaninfo"]["nosedir"]
        assert locations_of(from_zarr)["located"] == 11

    @pytest.mark.parametrize("system", ["EEGLAB", "CapTrak"])
    def test_a_negative_zero_in_the_store_is_the_imports_answer_for_a_positive_zero(
        self, tmp_path: Path, system: str
    ) -> None:
        """The store route reads every zero as positive, the zero NEMAR's locations digest
        hashes, so a store that spells one ``-0.0`` gets what the import gives for the file
        that spells it ``0.0``. Zeros on each axis, and on the negative X axis, where the sign
        of a zero Y is the sign of theta."""
        pytest.importorskip("bids", reason="needs pybids, the eegprep[pybids] extra")
        pop_load_frombids = pytest.importorskip("eegprep").pop_load_frombids
        names = ["E1", "E2", "E3", "E4"]
        rows = {
            "E1": (-80.0, 0.0, 40.0),
            "E2": (80.0, 0.0, 40.0),
            "E3": (0.0, 80.0, 40.0),
            "E4": (50.0, 50.0, 0.0),
        }
        edf = _write_bids_edf(tmp_path, names, rows, system, "mm")

        from_bids = pop_load_frombids(str(edf), bidsevent=False, infer_locations=False, dtype=np.float64, verbose=False)

        stored = json.loads(
            json.dumps(
                {
                    "electrode_positions": {
                        name: [-0.0 if axis == 0 else axis for axis in xyz] for name, xyz in rows.items()
                    },
                    "electrode_coordinate_system": system,
                    "electrode_coordinate_units": "mm",
                }
            )
        )
        source = dataclasses.replace(
            window(np.zeros((len(names), 4)), labels=tuple(names)),
            electrodes=ElectrodeAttributes.from_attributes(stored),
        )
        from_zarr = to_eeg(source, **IDS)

        for zarr_loc, bids_loc in zip(from_zarr["chanlocs"], from_bids["chanlocs"], strict=True):
            for field in FIELDS:
                assert struct.pack(">d", zarr_loc[field]) == struct.pack(">d", bids_loc[field]), (
                    bids_loc["labels"],
                    field,
                )


class TestICLabelRunsOnALocatedRecording:
    """The reason the locations are wanted: ICLabel draws a scalp map per component, and
    ``topoplot`` has nothing to draw from a channel with no ``theta`` and ``radius``."""

    SAMPLE = Path(__file__).resolve().parents[3] / "sample_data" / "eeglab_data_with_ica_tmp.set"

    @staticmethod
    def _recording(eeg: dict, *, with_locations: bool) -> dict:
        """EEGLAB's own sample recording, as a store would give it: data and labels, and the
        electrode positions in the attributes when asked for. The decomposition is carried
        over unchanged, because a store has none."""
        labels = tuple(loc["labels"] for loc in eeg["chanlocs"])
        # The two EOG channels have no position in the sample, as an electrodes file lacks a row.
        positions = {loc["labels"]: (loc["X"], loc["Y"], loc["Z"]) for loc in eeg["chanlocs"] if np.size(loc["X"])}
        source = Window(
            data=eeg["data"],
            channels=tuple(range(len(labels))),
            start_sample=0,
            rate=eeg["srate"],
            group_name="eeg_128hz",
            physical=True,
            labels=labels,
            unit="uV",
            electrodes=stated(positions, "EEGLAB", "mm") if with_locations else None,
        )
        recording = to_eeg(source, **IDS)
        for key in ("icawinv", "icasphere", "icaweights", "icachansind", "icaact"):
            recording[key] = eeg[key]
        return recording

    @pytest.fixture(scope="class")
    def sample(self) -> dict:
        pop_loadset = pytest.importorskip("eegprep").pop_loadset
        return pop_loadset(str(self.SAMPLE))

    def test_without_locations_topoplot_raises(self, sample: dict) -> None:
        ICL_feature_extractor = pytest.importorskip("eegprep").ICL_feature_extractor

        with pytest.raises(ValueError, match="theta"):
            ICL_feature_extractor(self._recording(sample, with_locations=False))

    def test_with_locations_the_scalp_maps_are_those_of_eeglabs_own_channel_locations(self, sample: dict) -> None:
        ICL_feature_extractor = pytest.importorskip("eegprep").ICL_feature_extractor

        features = ICL_feature_extractor(self._recording(sample, with_locations=True))
        reference = ICL_feature_extractor(sample)

        topo = features[0]
        assert topo.shape == (32, 32, 1, 32)
        assert np.isfinite(topo).all()
        assert np.abs(topo).max() > 0
        np.testing.assert_array_equal(topo, reference[0])


LIVE_DATASET = "nm000132"
# A second public dataset, because the first one's index spells microvolts in ascii and the
# archive's other stores do not.
MICRO_SIGN_DATASET = "nm000274"


@pytest.mark.network
class TestAgainstTheLiveArchive:
    def test_the_unit_string_a_live_index_really_carries_is_accepted(self) -> None:
        """The string is read from the live group, not typed here: what the archive serves
        is the thing under test, and a typed copy would pass for the wrong reason."""
        from eegprep_lean import read_group_metadata, read_index

        async def run():
            index = await read_index(MICRO_SIGN_DATASET)
            store = min(index.stores, key=lambda s: sum(g.n_channels * g.n_samples for g in s.groups))
            return await read_group_metadata(index, store)

        metadata = asyncio.run(run())
        rows = tuple(range(metadata.n_channels))
        unit = metadata.unit(rows)
        assert unit is not None, "the live group's channels do not share one unit"

        source = window(DATA)
        eeg = to_eeg(dataclasses.replace(source, unit=unit), **IDS)

        np.testing.assert_array_equal(eeg["data"], np.asarray(DATA))

    def test_a_live_recording_passes_eegprep_checkset_with_the_indexs_values(self) -> None:
        pytest.importorskip("zarr", reason="needs the zarr extra")
        eeg_checkset = pytest.importorskip("eegprep").eeg_checkset
        from eegprep_lean import read_index
        from eegprep_lean.recording import index_sha256, load_recording

        index = asyncio.run(read_index(LIVE_DATASET))
        store = min(index.stores, key=lambda s: sum(g.n_channels * g.n_samples for g in s.groups))
        group = store.group()

        eeg = to_eeg(
            load_recording(LIVE_DATASET, store.path, index=index),
            dataset_id=LIVE_DATASET,
            store=store.path,
            index_digest=index_sha256(LIVE_DATASET),
        )
        checked = eeg_checkset(eeg)

        assert checked["nbchan"] == group.n_channels
        assert checked["srate"] == group.rate
        assert checked["pnts"] == group.n_samples
        assert checked["data"].shape == (group.n_channels, group.n_samples)
        assert len(checked["chanlocs"]) == group.n_channels
        assert checked["etc"]["nemar"]["dataset_id"] == LIVE_DATASET
