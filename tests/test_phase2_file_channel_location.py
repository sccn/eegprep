from __future__ import annotations

import ast
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io

from eegprep.functions.adminfunc.console import EEGPrepConsoleWorkspace, _console_python_command
from eegprep.functions.guifunc.file_dialogs import native_file_dialog_override
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep import (
    convertlocs,
    pop_chancenter,
    pop_chancoresp,
    pop_loadbci,
    pop_readlocs,
    pop_writelocs,
    readlocs,
    readneurolocs,
    readegilocs,
    writelocs,
)
from eegprep.functions.sigprocfunc.readlocs import readeetraklocs
from tests.eeglab_tests.backend import call_matlab
from tests.eeglab_tests import assert_matlab_equal, assert_matlab_near, eeglab_test
from tests.eeglab_tests.matlab_output_transport import present_compared_output
from tests.eeglab_tests.assertions import assert_matlab_struct_near, matlab_field_concat


_CHANCENTER_WRAPPER = "unittesting_sigprocfunc/chancenter/sigprocfunc_chancenter_wrapperTest.m"
_FLOATREAD_WRAPPER = "unittesting_sigprocfunc/floatread/sigprocfunc_floatread_wrapperTest.m"
_FLOATWRITE_WRAPPER = "unittesting_sigprocfunc/floatwrite/sigprocfunc_floatwrite_wrapperTest.m"
_POP_CHANCENTER_WRAPPER = "unittesting_popfunc/pop_chancenter/popfunc_pop_chancenter_wrapperTest.m"


def _double_row(values):
    return np.array([values], dtype=float)


def _location_struct(rows):
    return np.array([[tuple(row.values()) for row in rows]], dtype=[(field, object) for field in rows[0]])


def test_struct_near_assertion_matches_source(eeglab_backend, eeglab_matlab_engine, eeglab_suite_root):
    cells = np.empty((1, 1), dtype=object)
    cells[0, 0] = np.array([[1.0]])
    nan_cells = np.empty((1, 1), dtype=object)
    nan_cells[0, 0] = np.array([[np.nan]])
    row = _location_struct([{"x": 1.0, "labels": "a"}, {"x": 2.0, "labels": "b"}])
    cases = [
        (row, row.copy(), 5),
        (row, row.T, 5),  # near.m compares concatenated fields, not struct shape.
        (row, _location_struct([{"x": 1.0, "labels": "a"}]), 5),
        ({"x": np.array([[1.0]])}, {"x": np.array([[1.00005]])}, 5),
        ({"x": np.array([[1.0]])}, {"x": np.array([[1.001]])}, 5),
        ({"x": np.array([[1.0]])}, {"y": np.array([[1.0]])}, 5),
        ({"x": np.array([[1.0]])}, {"x": np.array([[1.0]])}, 1),
        ({"x": {"y": np.array([[1.0]])}}, {"x": {"y": np.array([[1.0]])}}, 2),
        ({"x": {"y": np.array([[1.0]])}}, {"x": {"y": np.array([[1.0]])}}, 3),
        ({}, {}, 5),
        (np.empty((0, 1)), np.empty((0, 2)), 5),
        (np.array([[np.nan, np.inf, -np.inf]]), np.array([[np.nan, np.inf, -np.inf]]), 5),
        (cells, cells.copy(), 5),
        (nan_cells, nan_cells.copy(), 5),
    ]
    previous = eeglab_matlab_engine.path()
    eeglab_matlab_engine.addpath(str(eeglab_suite_root / "unittesting_common/helpfunc"), nargout=0)
    try:
        for first, second, depth in cases:
            near = eeglab_backend("near", first, second, float(depth)).item()
            if near:
                assert_matlab_struct_near(first, second, depth)
            else:
                with pytest.raises(AssertionError):
                    assert_matlab_struct_near(first, second, depth)
    finally:
        eeglab_matlab_engine.path(previous, nargout=0)


@eeglab_test("unittesting_popfunc/pop_readlocs/popfunc_pop_readlocs_wrapperTest.m", "test_test_pop_readlocs")
def test_reference_pop_readlocs_four_original_files(eeglab_backend, eeglab_suite_root):
    for filename in (
        "sample_data/eeglab_chan32.locs",
        "sample_locs/GSN64v2_0.sfp",
        "sample_locs/Standard-10-10-Cap33.ced",
        "sample_locs/Standard-10-20-Cap25.locs",
    ):
        eeglab_backend("pop_readlocs", str(eeglab_suite_root / "eeglab" / filename))


@eeglab_test("unittesting_popfunc/pop_writelocs/popfunc_pop_writelocs_wrapperTest.m", "test_test_pop_writelocs")
def test_reference_pop_writelocs_recorded_locations(eeglab_backend, eeglab_suite_root, eeglab_working_directory):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    eeglab_backend("pop_writelocs", eeg["chanlocs"], "testwirtelocs.locs", nargout=0)
    (eeglab_working_directory / "testwirtelocs.locs").unlink(missing_ok=True)


def _reference_chancenter(eeglab_backend, coordinates, center, expected):
    result = eeglab_backend("chancenter", *[_double_row(row) for row in coordinates], center, nargout=4)
    for actual, correct in zip(result, expected, strict=True):
        assert_matlab_near(actual, _double_row(correct))


@eeglab_test(_CHANCENTER_WRAPPER, "test_pass_2d")
def test_reference_chancenter_2d(eeglab_backend):
    _reference_chancenter(
        eeglab_backend,
        [[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]],
        _double_row([1, 1, 0]),
        [[0, 0, -1, -1], [0, -1, -1, 0], [0, 0, 0, 0], [1, 1, 0]],
    )


@eeglab_test(_CHANCENTER_WRAPPER, "test_pass_all_negative")
def test_reference_chancenter_all_negative(eeglab_backend):
    _reference_chancenter(
        eeglab_backend,
        [[-1, 2, -1, 2], [1, 1, -2, -2], [0, -1, 0, 1]],
        _double_row([3, -2, 0.5]),
        [[-4, -1, -4, -1], [3, 3, 0, 0], [-0.5, -1.5, -0.5, 0.5], [3, -2, 0.5]],
    )


@eeglab_test(_CHANCENTER_WRAPPER, "test_pass_optimize")
def test_reference_chancenter_optimize(eeglab_backend):
    _reference_chancenter(
        eeglab_backend,
        [[1, 1, 0, 0, 0.5, 0.5], [1, 0, 0, 1, 0.5, 0.5], [0, 0, 0, 0, 1, -1]],
        np.empty((0, 0)),
        [[0.5, 0.5, -0.5, -0.5, 0, 0], [0.5, -0.5, -0.5, 0.5, 0, 0], [0, 0, 0, 0, 1, -1], [0.5, 0.5, 0]],
    )


@eeglab_test(_CHANCENTER_WRAPPER, "test_pass_scalar")
def test_reference_chancenter_scalar(eeglab_backend):
    _reference_chancenter(eeglab_backend, [[1], [1], [0]], _double_row([1, 1, 0]), [[0], [0], [0], [1, 1, 0]])


@eeglab_test(_CHANCENTER_WRAPPER, "test_pass_zero_radius")
def test_reference_chancenter_zero_radius(eeglab_backend):
    _reference_chancenter(eeglab_backend, [[1, 1, 1, 1]] * 3, _double_row([1, 1, 1]), [[0, 0, 0, 0]] * 3 + [[1, 1, 1]])


@eeglab_test("unittesting_sigprocfunc/convertlocs/sigprocfunc_convertlocs_wrapperTest.m", "test_pass_cart2all")
def test_reference_convertlocs_cart2all(eeglab_backend):
    root = np.sqrt(2) / 2
    xyz = [(-root, root, 0), (1, 0, 0), (0, -1, 0), (root, -root, 0)]
    original = _location_struct(
        [
            {"labels": label, "X": float(x), "Y": float(y), "Z": float(z), "type": "EEG"}
            for label, (x, y, z) in zip("abcd", xyz, strict=True)
        ]
    )
    correct = _location_struct(
        [
            {
                "labels": label,
                "theta": float(theta),
                "radius": 0.5,
                "X": float(x),
                "Y": float(y),
                "Z": float(z),
                "sph_theta": float(sph_theta),
                "sph_phi": 0.0,
                "sph_radius": 1.0,
                "sph_theta_besa": float(besa_theta),
                "sph_phi_besa": float(besa_phi),
                "type": "EEG",
            }
            for label, (x, y, z), theta, sph_theta, besa_theta, besa_phi in zip(
                "abcd", xyz, [-135, 0, 90, 45], [135, 0, -90, -45], [-90, 90, 90, 90], [45, 90, 0, 45], strict=True
            )
        ]
    )
    assert_matlab_struct_near(correct, eeglab_backend("convertlocs", original, "cart2all"))


def _reference_floatread(eeglab_backend, eeglab_suite_root, name, size, correct, *offset):
    result = eeglab_backend(
        "floatread",
        str(eeglab_suite_root / "unittesting_sigprocfunc/floatread" / f"{name}.fdt"),
        size,
        "ieee-be",
        *offset,
    )
    assert_matlab_near(result, np.array(correct, dtype=float))


@eeglab_test(_FLOATREAD_WRAPPER, "test_pass_general")
def test_reference_floatread_general(eeglab_backend, eeglab_suite_root):
    _reference_floatread(
        eeglab_backend,
        eeglab_suite_root,
        "pass_general",
        _double_row([3, 2]),
        [[1.23, 0.12], [4.56, 3.45], [7.89, 6.78]],
    )


@eeglab_test(_FLOATREAD_WRAPPER, "test_pass_no_size")
def test_reference_floatread_no_size(eeglab_backend, eeglab_suite_root):
    _reference_floatread(
        eeglab_backend,
        eeglab_suite_root,
        "pass_no_size",
        _double_row([2, np.inf]),
        [[1.23, 7.89, 3.45], [4.56, 0.12, 6.78]],
    )


@eeglab_test(_FLOATREAD_WRAPPER, "test_pass_offset")
def test_reference_floatread_offset(eeglab_backend, eeglab_suite_root):
    offset = np.empty((1, 2), dtype=object)
    offset[0, 0], offset[0, 1] = _double_row([2, 3]), _double_row([1, 2])
    _reference_floatread(
        eeglab_backend, eeglab_suite_root, "pass_offset", _double_row([2, 2]), [[7.89, 3.45], [0.12, 6.78]], offset
    )


@eeglab_test(_FLOATREAD_WRAPPER, "test_pass_square")
def test_reference_floatread_square(eeglab_backend, eeglab_suite_root):
    _reference_floatread(
        eeglab_backend,
        eeglab_suite_root,
        "pass_square",
        "square",
        [[1.23, 0.12, 9.01], [4.56, 3.45, 2.34], [7.89, 6.78, 5.67]],
    )


@eeglab_test(_FLOATREAD_WRAPPER, "test_pass_nan_inf")
def test_reference_floatread_nan_inf(eeglab_backend, eeglab_suite_root):
    _reference_floatread(
        eeglab_backend,
        eeglab_suite_root,
        "pass_nan_inf",
        _double_row([4, 2]),
        [[np.nan, -np.inf], [np.nan, np.inf], [np.nan, 0], [np.nan, 0]],
    )


def _reference_written_bytes(eeglab_backend, directory, filename, *format):
    path = directory / filename
    path.unlink(missing_ok=True)
    eeglab_backend("floatwrite", np.array([[1.23, 0.12], [4.56, 3.45], [7.89, 6.78]]), filename, *format, nargout=0)
    with path.open("rb") as stream:
        inbytes = stream.read(24)
    existed = path.is_file()
    path.unlink(missing_ok=True)
    correct = "3F 9D 70 A3 40 91 EB 85 40 FC 7A E1 3D F5 C2 8F 40 5C CC CC 40 D8 F5 C2".split()
    result = [f"{value:02X}" for value in inbytes]
    assert_matlab_near(np.array([[len(inbytes)]]), np.array([[24.0]]))
    assert_matlab_near(np.array([[1.0]]), np.array([[float(existed)]]))
    return correct, result


@eeglab_test(_FLOATWRITE_WRAPPER, "test_pass_general")
def test_reference_floatwrite_general(eeglab_backend, eeglab_working_directory):
    correct, result = _reference_written_bytes(eeglab_backend, eeglab_working_directory, "pass_general.fdt", "ieee-be")
    for index in range(3, 24, 4):
        correct[index] = result[index] = "00"
    assert correct == result


@eeglab_test(_FLOATWRITE_WRAPPER, "test_pass_native")
def test_reference_floatwrite_native(eeglab_backend, eeglab_working_directory):
    correct, result = _reference_written_bytes(eeglab_backend, eeglab_working_directory, "pass_native.fdt")
    assert sum(first != second for first, second in zip(sorted(correct), sorted(result), strict=True)) <= 4


@eeglab_test("unittesting_sigprocfunc/readeetraklocs/sigprocfunc_readeetraklocs_wrapperTest.m", "test_pass_general")
def test_reference_readeetraklocs_original_file(eeglab_backend, eeglab_suite_root):
    locs = eeglab_backend("readeetraklocs", str(eeglab_suite_root / "unittesting_sigprocfunc/readeetraklocs/test.elc"))
    assert max(locs.shape) == 4
    for index, (label, xyz) in enumerate(
        zip(["Nr1", "Nr2", "Nr3", "Ch4"], [[1, -2, 3], [0.1, 2.5, -4], [3, -4, -8.5], [-11, 0, 19]], strict=True)
    ):
        location = locs.ravel(order="F")[index]
        assert location["labels"] == label
        for field, value in zip("XYZ", xyz, strict=True):
            assert_matlab_near(np.array([[value]], dtype=float), location[field])


@eeglab_test("unittesting_sigprocfunc/readelp/sigprocfunc_readelp_wrapperTest.m", "test_pass_general")
def test_reference_readelp_five_outputs(eeglab_backend, eeglab_suite_root):
    eloc, names, x, y, z = eeglab_backend(
        "readelp", str(eeglab_suite_root / "unittesting_sigprocfunc/readelp/test.elp"), nargout=5
    )
    assert_matlab_equal(eloc["labels"].reshape((1, -1), order="F"), names)
    for field, actual, correct in zip(
        "XYZ",
        [x, y, z],
        [
            [0.1011, -0.0135, 0.0135, -0.0092, 0.1091, 0.1176, 0.1179],
            [0, 0.0731, -0.0731, -0.0779, 0.0102, -0.0184, -0.0470],
            [0, 0, 0, -0.0036, 0.0583, 0.0595, 0.0565],
        ],
        strict=True,
    ):
        assert_matlab_equal(matlab_field_concat(eloc, field), actual)
        assert_matlab_equal(actual, _double_row(correct))
    assert_matlab_equal(names, np.array([["Nz", "LPA", "RPA", "REF", "FP1", "FPZ", "FP2"]], dtype=object))
    assert_matlab_equal(
        eloc["type"].reshape((1, -1), order="F"),
        np.array([["FID", "FID", "FID", "EEG", "EEG", "EEG", "EEG"]], dtype=object),
    )


@eeglab_test("unittesting_sigprocfunc/readlocs/sigprocfunc_readlocs_wrapperTest.m", "test_pass_bugzilla_339")
def test_reference_readlocs_bugzilla_339(eeglab_backend, eeglab_suite_root):
    eeglab_backend(
        "readlocs",
        str(eeglab_suite_root / "unittesting_sigprocfunc/readlocs/bugzilla_339.txt"),
        "filetype",
        "custom",
        "format",
        np.array([["channum", "sph_radius", "sph_theta_besa", "sph_phi_besa"]], dtype=object),
    )


@eeglab_test("unittesting_sigprocfunc/readlocs/sigprocfunc_readlocs_wrapperTest.m", "test_pass_bugzilla_72")
def test_reference_readlocs_bugzilla_72(eeglab_backend, eeglab_suite_root):
    eeglab_backend("readlocs", str(eeglab_suite_root / "unittesting_sigprocfunc/readlocs/bugzilla_72.ced"))


@eeglab_test("unittesting_sigprocfunc/readegilocs/sigprocfunc_readegilocs_wrapperTest.m", "test_test_readegilocs")
def test_reference_readegilocs_all_original_channel_counts(eeglab_backend):
    eeg = eeglab_backend("eeg_emptyset")
    for count in (32, 33, 64, 65, 128, 129, 256, 257):
        eeg["nbchan"] = float(count)
        eeg = eeglab_backend("readegilocs", eeg)
        compared = present_compared_output("readegilocs", eeg)
        assert_matlab_near(np.array([[count]], dtype=float), np.array([[max(compared["chanlocs"].shape)]], dtype=float))


def _reference_center_locs(xyz):
    return _location_struct(
        [{"X": float(x), "Y": float(y), "Z": float(z), "theta": 0.0, "radius": 0.0, "labels": ""} for x, y, z in xyz]
    )


@eeglab_test(_POP_CHANCENTER_WRAPPER, "test_pass_empty_center")
def test_reference_pop_chancenter_empty_center(eeglab_backend):
    locs = _reference_center_locs([[0, 1.95, 0], [2, 0, 0], [0, 0, 2]])
    _, center, _ = eeglab_backend("pop_chancenter", locs, np.empty((0, 0)), nargout=3)
    assert abs(center.ravel(order="F")[0]) < 0.11
    assert abs(center.ravel(order="F")[1]) < 0.11
    assert abs(center.ravel(order="F")[2]) < 0.11


def _reference_pop_chancenter_translation(eeglab_backend, xyz, start, *omitted):
    locs = _reference_center_locs(xyz)
    center = _double_row([1, -1, 0])
    result, newcenter, _ = eeglab_backend("pop_chancenter", locs, center, *omitted, nargout=3)
    for index in range(start, 3):
        for field, shift in zip("XYZ", center[0], strict=True):
            locs[field][0, index] -= shift
    correct = eeglab_backend("convertlocs", locs, "cart2all")
    assert_matlab_struct_near(result, correct)
    assert_matlab_near(newcenter, center)


@eeglab_test(_POP_CHANCENTER_WRAPPER, "test_pass_no_omitchans")
def test_reference_pop_chancenter_no_omitchans(eeglab_backend):
    _reference_pop_chancenter_translation(eeglab_backend, [[0, 0, 0], [1, 0, 0], [0, 1, 1]], 0)


@eeglab_test(_POP_CHANCENTER_WRAPPER, "test_pass_with_omitchans")
def test_reference_pop_chancenter_with_omitchans(eeglab_backend):
    _reference_pop_chancenter_translation(eeglab_backend, [[0, 0, 0], [1, 0, 0], [1, 1, 1]], 1, 1.0)


@eeglab_test(_POP_CHANCENTER_WRAPPER, "test_test_pop_chancenter")
def test_reference_pop_chancenter_nine_recorded_location_calls(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data.set"))
    eeg["chanlocs"] = eeglab_backend(
        "pop_chanedit",
        eeg["chanlocs"],
        "load",
        np.array([[str(eeglab_suite_root / "eeglab/sample_data/eeglab_chan32.locs"), "filetype", ""]], dtype=object),
        "shrink",
        -0.1,
    )
    for center in (
        np.empty((0, 0)),
        _double_row([0, 0, 0]),
        _double_row([1, 1, 1]),
        _double_row([-1, 0, 1]),
        _double_row([100000, -1000000, 100]),
    ):
        eeglab_backend("pop_chancenter", eeg["chanlocs"], center, nargout=2)
    count = int(np.asarray(eeg["nbchan"]).item())
    for omitted in (
        _double_row([1]),
        _double_row(range(1, count + 1)),
        _double_row([0]),
        _double_row(range(1, count + 2)),
    ):
        eeglab_backend("pop_chancenter", eeg["chanlocs"], _double_row([1, 1, 1]), omitted, nargout=2)


def _eeg() -> dict:
    return {
        "setname": "demo",
        "filename": "",
        "filepath": "",
        "data": np.zeros((4, 20), dtype=float),
        "nbchan": 4,
        "pnts": 20,
        "trials": 1,
        "srate": 100.0,
        "xmin": 0.0,
        "xmax": 0.19,
        "times": np.arange(20, dtype=float),
        "chanlocs": [
            {"labels": "Nz", "X": 0.0, "Y": 1.0, "Z": 0.0},
            {"labels": "LPA", "X": -1.0, "Y": 0.0, "Z": 0.0},
            {"labels": "RPA", "X": 1.0, "Y": 0.0, "Z": 0.0},
            {"labels": "Cz", "X": 0.0, "Y": 0.0, "Z": 1.0},
        ],
        "urchanlocs": [],
        "chaninfo": {},
        "event": [],
        "urevent": [],
        "epoch": [],
        "icaweights": np.array([]),
        "icasphere": np.array([]),
        "icawinv": np.array([]),
        "icaact": np.array([]),
        "icachansind": np.array([], dtype=int),
        "history": "",
    }


def _assert_parseable(command: str) -> None:
    ast.parse(_console_python_command(command))


def test_readlocs_reads_packaged_mat_backed_montage() -> None:
    montage = files("eegprep").joinpath("resources", "montages", "standard-10-5-342ch.locs")

    locs = readlocs(montage)

    assert len(locs) == 342
    assert [loc["labels"] for loc in locs[:3]] == ["LPA", "RPA", "Nz"]
    assert locs[0]["type"] == "FID"
    assert {"X", "Y", "Z", "theta", "radius", "sph_theta", "sph_phi"} <= set(locs[3])


@pytest.mark.parametrize("empty_loc", [False, True])
def test_readlocs_brainstorm_channels_and_fiducials(tmp_path: Path, empty_loc: bool) -> None:
    coils = np.array([[0.01, 1, 2, 3], [0.02, 4, 5, 6], [0.11, 7, 8, 9]])
    rows = [
        ("Cz", [0, 0, 0.1], "EEG"),
        ("Fp1.", [0.09, 0.03, 0.02], "EEG"),
        ("MEG01", coils, "MEG"),
        ("T7", [0, 0.08, 0], "EEG"),
    ]
    if empty_loc:
        rows.append(("ECG", [], "ECG"))
    channels = np.array(rows, dtype=[("Name", "O"), ("Loc", "O"), ("Type", "O")])
    scs = {"NAS": [0.1, 0, 0], "LPA": [], "RPA": [0, -0.07, 0]}
    path = tmp_path / "brainstorm.mat"
    scipy.io.savemat(path, {"Channel": channels, "SCS": scs})

    locs = readlocs(path)
    copy = tmp_path / "brainstorm"
    copy.write_bytes(path.read_bytes())
    assert readlocs(copy, "filetype", "mat") == locs
    if empty_loc:
        ecg = locs.pop(4)
        assert (ecg["labels"], ecg["type"]) == ("ECG", "ECG")
        assert [ecg[key] for key in "XYZ"] == ["", "", ""]
    assert [loc["labels"] for loc in locs] == ["Cz", "Fp1", "MEG01", "T7", "NAS", "RPA"]
    assert [loc["type"] for loc in locs] == ["EEG", "EEG", "MEG", "EEG", "FID", "FID"]
    cz, fp1, meg, t7, _, rpa = locs
    assert [cz["radius"], cz["sph_phi"]] == pytest.approx([0, 90], abs=1e-12)
    fields = ("X", "Y", "Z", "theta", "radius")
    assert [fp1[key] for key in (*fields, "sph_radius")] == pytest.approx(
        [0.09, 0.03, 0.02, -18.43494882292201, 0.43386284381751045, 0.09695359714832658], abs=1e-12
    )
    assert [meg[key] for key in fields] == pytest.approx(
        [0.01, 0.02, 0.11, -63.43494882292201, 0.0638358883540639], abs=1e-12
    )
    assert [t7["theta"], t7["radius"], rpa["theta"], rpa["radius"]] == pytest.approx([-90, 0.5, 90, 0.5], abs=1e-12)


@pytest.mark.parametrize(
    ("variable", "scale", "offset", "count"),
    [
        ("lay", 1, 0, 5),
        ("layout", 1, 0, 5),
        ("lay", 800, 400, 5),
        ("lay", 500, 250, 5),
        ("both", 1, 0, 5),
        ("lay", 500, 250, 4),
    ],
)
def test_readlocs_fieldtrip_mat(tmp_path: Path, variable, scale, offset, count, caplog) -> None:
    labels = np.array(["Fp1", "Fp2", "Cz", "Oz", "T8"], dtype=object)[:count]
    pos = np.array([[-0.3, 0.4], [0.3, 0.4], [0, 0], [0, -0.45], [0.45, 0]])[:count]
    layout = {"label": labels, "pos": pos * scale + offset}
    data = {"lay": layout, "layout": {"label": labels, "pos": 2 * pos}} if variable == "both" else {variable: layout}
    path = tmp_path / "layout.mat"
    scipy.io.savemat(path, data)

    locs = readlocs(path)
    assert caplog.text.count("source localization") == 1
    assert readlocs(path, "filetype", "mat") == locs
    assert [loc["labels"] for loc in locs] == labels.tolist()
    fp1 = locs[0]
    if count == 4:
        # The largest x is exactly 400. A y above 400 does not trigger scaling.
        assert [fp1["theta"], fp1["radius"]] == pytest.approx([12.528807709151522, 460.9772228646444], abs=1e-12)
        return
    assert [loc["theta"] for loc in locs] == pytest.approx(
        [-36.86989764584401, 36.86989764584401, 0, 180, 90], abs=1e-12
    )
    assert [loc["radius"] for loc in locs] == pytest.approx([0.5, 0.5, 0, 0.45, 0.45], abs=1e-12)
    assert [fp1[key] for key in ("X", "Y", "Z", "sph_radius")] == pytest.approx([68, 51, 0, 85], abs=1e-12)


def test_readlocs_fieldtrip_lay(tmp_path: Path, caplog) -> None:
    path = tmp_path / "layout.lay"
    path.write_text("1 -0.30 0.40 0.1 0.1 Fp1\n2 0.30 0.40 0.1 0.1 Fp2\n3 0.0 0.0 0.1 0.1 MEG 001+002\n")
    locs = readlocs(path)
    assert caplog.text.count("source localization") == 1
    assert [loc["labels"] for loc in locs] == ["Fp1", "Fp2", "MEG 001+002"]
    assert [loc["theta"] for loc in locs] == pytest.approx([-36.86989764584401, 36.86989764584401, 0], abs=1e-12)
    assert [loc["radius"] for loc in locs] == pytest.approx([0.5, 0.5, 0], abs=1e-12)
    copy = tmp_path / "layout.txt"
    copy.write_bytes(path.read_bytes())
    assert readlocs(copy, "filetype", "lay") == locs

    path.write_text("1 -0.30 0.40\n2 0.30 0.40\n3 0.0 0.0\n")
    assert [loc["labels"] for loc in readlocs(path)] == ["1", "2", "3"]


@pytest.fixture
def locs_file(tmp_path):
    path = tmp_path / "cap.locs"
    # First six rows of EEGLAB sample_data/eeglab_chan32.locs, including the extra tabs.
    path.write_text(
        "1\t       0\t 0.50669\t     FPz\n"
        "2\t      23\t 0.71\t    \tEOG1\n"
        "3\t -39.947\t 0.34459\t      F3\n"
        "4\t       0\t 0.25338\t      Fz\n"
        "5\t  39.897\t  0.3445\t      F4\n"
        "6\t     -43\t 0.65\t    \tEOG2\n"
    )
    return path


def _import_locations(qt_dialogs, path, edit=None, *, return_com=True, cancel=False):
    qt = qt_dialogs.qt
    widgets = qt.QtWidgets
    app = widgets.QApplication.instance() or widgets.QApplication([])
    timer = qt.QtCore.QTimer()
    titles = []

    def answer():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        titles.append(dialog.windowTitle())
        if isinstance(dialog, widgets.QFileDialog):
            if path is None:
                dialog.reject()
            else:
                dialog.findChild(widgets.QLineEdit, "fileNameEdit").setText(str(path))
                dialog.accept()
            return
        timer.stop()
        try:
            controls = {w.objectName(): w for w in dialog.findChildren(widgets.QWidget) if w.objectName()}
            if edit:
                edit(controls)
            controls["cancel" if cancel else "Import"].click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    timer.timeout.connect(answer)
    timer.start(10)
    try:
        with native_file_dialog_override(False):
            result = pop_readlocs(return_com=return_com)
    finally:
        timer.stop()
    assert titles == ["Importing electrode location file -- pop_readlocs()"] * (1 if path is None else 2)
    return result


@pytest.mark.gui
def test_pop_readlocs_import(qt_dialogs, locs_file):
    def inspect(form):
        formats = form["format"]
        assert [formats.item(i).text() for i in range(formats.count())] == [
            "besa",
            "xyz",
            "sfp",
            "loc",
            "sph",
            "chanedit",
            "tsv",
            "txt",
            "custom",
        ]
        assert formats.currentItem().text() == "loc"
        assert form["headlines"].text() == "0"
        for i, name in enumerate(("channum", "theta", "radius", "labels"), 1):
            column = form[f"col{i}"]
            assert not column.isEnabled()
            assert column.currentItem().text() == name
        assert [form[f"text{i}"].text().splitlines()[0] for i in range(1, 5)] == ["1", "0", "0.50669", "FPz"]

    locs, command = _import_locations(qt_dialogs, locs_file, inspect)
    assert locs == pop_readlocs(locs_file)
    assert [loc["labels"] for loc in locs] == ["FPz", "EOG1", "F3", "Fz", "F4", "EOG2"]
    assert command == f"EEG['chanlocs'] = pop_readlocs('{locs_file.as_posix()}', 'filetype', 'loc', 'skiplines', 0);"


@pytest.mark.gui
@pytest.mark.parametrize("return_com", [False, True])
def test_pop_readlocs_cancel(qt_dialogs, locs_file, return_com):
    for path in (None, locs_file):
        result = _import_locations(qt_dialogs, path, return_com=return_com, cancel=True)
        assert result == (([], "") if return_com else [])


@pytest.mark.gui
def test_pop_readlocs_change_format_and_header(qt_dialogs, locs_file):
    def edit(form):
        form["format"].setCurrentRow(8)
        assert form["col2"].isEnabled()
        assert form["col2"].currentItem().text() == "theta"
        form["format"].setCurrentRow(6)
        assert not form["col2"].isEnabled()
        assert form["col2"].currentItem().text() == "X"
        header = form["headlines"]
        assert header.text() == "1"
        form["format"].setCurrentRow(3)
        for text in ("1", "abc"):
            header.setText(text)
            header.editingFinished.emit()
            assert form["text4"].text().splitlines()[0] == "EOG1"

    _import_locations(qt_dialogs, locs_file, edit, cancel=True)


@pytest.mark.gui
def test_pop_readlocs_custom_replay(qt_dialogs, tmp_path):
    montage = files("eegprep").joinpath("resources", "montages", "egi-gsn-hydrocell-32.sfp")
    path = tmp_path / "cap.abc"
    path.write_bytes(montage.read_bytes())

    def edit(form):
        assert form["format"].currentItem().text() == "custom"
        assert form["headlines"].text() == "0"
        for i, name in enumerate(("labels", "-Y", "X", "Z"), 1):
            column = form[f"col{i}"]
            assert column.isEnabled()
            column.setCurrentRow(next(j for j in range(column.count()) if column.item(j).text() == name))

    locs, command = _import_locations(qt_dialogs, path, edit)
    assert len(locs) == 36
    assert locs == pop_readlocs(montage)
    eeg = {}
    exec(command, {"EEG": eeg, "pop_readlocs": pop_readlocs})
    assert eeg["chanlocs"] == locs


@pytest.mark.gui
def test_pop_readlocs_preview_keeps_import_open(qt_dialogs, locs_file):
    def preview(form):
        figures = set(plt.get_fignums())
        form["preview"].click()
        (number,) = set(plt.get_fignums()) - figures
        figure = plt.figure(number)
        try:
            assert "F3" in [label.get_text() for label in figure.axes[0].texts]
            assert form["Import"].isVisible()
        finally:
            plt.close(figure)

    assert _import_locations(qt_dialogs, locs_file, preview, return_com=False) == pop_readlocs(locs_file)


@pytest.mark.gui
def test_pop_readlocs_binary_file(qt_dialogs, tmp_path):
    montage = files("eegprep").joinpath("resources", "montages", "standard-10-5-342ch.locs")
    path = tmp_path / "cap.mat"
    path.write_bytes(montage.read_bytes())
    with pytest.raises(ValueError, match=r"cap.mat.*pop_readlocs\(filename\)"):
        _import_locations(qt_dialogs, path)


@pytest.mark.gui
def test_pop_readlocs_extra_column(qt_dialogs, locs_file):
    locs = pop_readlocs(locs_file)
    locs_file.write_text("".join(f"{line}\textra\n" for line in locs_file.read_text().splitlines()))

    def inspect(form):
        assert form["col5"].currentItem().text() == "not def"
        assert not form["col5"].isEnabled()

    assert _import_locations(qt_dialogs, locs_file, inspect, return_com=False) == locs


def test_pop_readlocs_missing_filename_with_options():
    with pytest.raises(ValueError, match="file name"):
        pop_readlocs("", filetype="loc")


@pytest.mark.gui
def test_pop_readlocs_no_display():
    pytest.importorskip("PySide6.QtWidgets")
    code = """
import os, sys
from eegprep import pop_readlocs
sys.platform = 'linux'
os.environ.pop('DISPLAY', None)
os.environ.pop('WAYLAND_DISPLAY', None)
pop_readlocs()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert "RuntimeError: pop_readlocs: no file name was given and no display" in result.stderr


def test_readlocs_and_writelocs_round_trip_locs_and_ced(tmp_path: Path) -> None:
    locs = [
        {"labels": "Fz", "theta": 0.0, "radius": 0.25},
        {"labels": "Cz", "theta": 0.0, "radius": 0.0},
    ]
    loc_file = tmp_path / "demo.locs"
    ced_file = tmp_path / "demo.ced"

    writelocs(locs, loc_file)
    loaded, read_command = pop_readlocs(loc_file, return_com=True)
    write_command = pop_writelocs(loaded, ced_file, return_com=True)
    reloaded = readlocs(ced_file)

    assert [loc["labels"] for loc in loaded] == ["Fz", "Cz"]
    assert loaded[0]["X"] == pytest.approx(85 * np.sqrt(0.5))
    assert [loc["labels"] for loc in reloaded] == ["Fz", "Cz"]
    assert "return_com" not in write_command
    _assert_parseable(read_command)
    _assert_parseable(write_command)


def test_readlocs_custom_format_reorders_and_applies_one_based_readchans(tmp_path: Path) -> None:
    loc_file = tmp_path / "custom.sfp"
    loc_file.write_text("2 Fp2 0.5 1 0\n1 Fp1 -0.5 1 0\n3 Cz 0 0 1\n", encoding="utf-8")

    locs = readlocs(loc_file, "filetype", "custom", "format", ["channum", "labels", "X", "Y", "Z"])
    selected = readlocs(
        loc_file,
        "filetype",
        "custom",
        "format",
        ["channum", "labels", "X", "Y", "Z"],
        "readchans",
        [2],
    )
    selected_array = readlocs(
        loc_file,
        "filetype",
        "custom",
        "format",
        ["channum", "labels", "X", "Y", "Z"],
        "readchans",
        np.asarray([2]),
    )

    assert [loc["labels"] for loc in locs] == ["Fp1", "Fp2", "Cz"]
    assert [loc["labels"] for loc in selected] == ["Fp2"]
    assert [loc["labels"] for loc in selected_array] == ["Fp2"]


def test_readeetraklocs_accepts_upstream_exchanged_section_order(tmp_path: Path) -> None:
    """Strengthen the upstream script, whose intended call is currently empty."""
    path = tmp_path / "exchanged.elc"
    path.write_text(
        "NumberPositions 4\nUnitPosition mm\nLabels\nNr1 Nr2 Nr3 Ch4\n"
        "Positions\n1 -2 3\n0.1 2.5 -4\n3 -4 -8.5\n-11 0 19\n",
        encoding="utf-8",
    )

    locs = readeetraklocs(path)

    assert [loc["labels"] for loc in locs] == ["Nr1", "Nr2", "Nr3", "Ch4"]
    np.testing.assert_allclose(
        [[loc[axis] for axis in "XYZ"] for loc in locs], [[1, -2, 3], [0.1, 2.5, -4], [3, -4, -8.5], [-11, 0, 19]]
    )


def test_readlocs_custom_besa_columns_accept_upstream_regression_values(tmp_path: Path) -> None:
    path = tmp_path / "bugzilla_339.txt"
    path.write_text(
        "1 7.3 120.4 163.5\n2 7.6 107.1 165.1\n3 8.1 98.3 170\n4 8.7 103 -170.4\n",
        encoding="utf-8",
    )

    locs = readlocs(
        path,
        "filetype",
        "custom",
        "format",
        ["channum", "sph_radius", "sph_theta_besa", "sph_phi_besa"],
    )

    assert len(locs) == 4
    np.testing.assert_allclose([loc["sph_radius"] for loc in locs], [7.3, 7.6, 8.1, 8.7])
    assert all(np.isfinite([loc["X"], loc["Y"], loc["Z"]]).all() for loc in locs)


def test_readlocs_ced_preserves_upstream_quoted_channel_type(tmp_path: Path) -> None:
    path = tmp_path / "bugzilla_72.ced"
    path.write_text(
        "Number labels theta radius X Y Z sph_theta sph_phi sph_radius type\n"
        "1 A2 0 0.04 0.0219 0 0.174 0 82.8 0.175 'meg'\n"
        "2 A3 0 0.0794 0.044 0 0.172 0 75.7 0.178 'meg'\n",
        encoding="utf-8",
    )

    locs = readlocs(path)

    assert [loc["labels"] for loc in locs] == ["A2", "A3"]
    assert [loc["type"] for loc in locs] == ["meg", "meg"]


def test_convertlocs_besa_spherical_matches_eeglab_angle_convention() -> None:
    lateral = convertlocs([{"labels": "Right", "sph_theta": 90.0, "sph_phi": 0.0}], "sph2sphbesa")[0]
    anterior = convertlocs([{"labels": "Front", "sph_theta": 0.0, "sph_phi": 0.0}], "sph2sphbesa")[0]
    oblique = convertlocs([{"labels": "Oblique", "sph_theta": -45.0, "sph_phi": 30.0}], "sph2sphbesa")[0]

    assert lateral["sph_theta_besa"] == pytest.approx(-90.0)
    assert lateral["sph_phi_besa"] == pytest.approx(0.0)
    assert anterior["sph_theta_besa"] == pytest.approx(90.0)
    assert anterior["sph_phi_besa"] == pytest.approx(90.0)
    assert oblique["sph_theta_besa"] == pytest.approx(60.0)
    assert oblique["sph_phi_besa"] == pytest.approx(45.0)

    round_trip = convertlocs([oblique], "sphbesa2sph")[0]
    assert round_trip["sph_theta"] == pytest.approx(-45.0)
    assert round_trip["sph_phi"] == pytest.approx(30.0)


def test_pop_chancenter_uses_one_based_omit_indices_and_console_return_shape() -> None:
    eeg = _eeg()

    out, command = pop_chancenter(eeg, [0.0, 0.0, 0.0], [4], return_com=True)

    assert out["chanlocs"][3]["X"] == 0.0
    assert out["chanlocs"][3]["Z"] == 1.0
    assert command == "EEG = pop_chancenter(EEG, [0 0 0], [4]);"
    _assert_parseable(command)


@pytest.mark.gui
def test_pop_chancenter_gui_cancel_path_returns_original_without_history() -> None:
    eeg = _eeg()

    out, command = pop_chancenter(eeg, gui=True, return_com=True)

    assert out is eeg
    assert command == ""


def test_console_pop_chancenter_updates_session_history_and_current_dataset() -> None:
    session = EEGPrepSession()
    session.store_current(_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session)

    result = workspace.namespace["pop_chancenter"](session.EEG, [0.0, 0.0, 0.0], [4])

    assert result.updated is True
    assert session.CURRENTSET == [1]
    assert session.EEG["chanlocs"][3]["labels"] == "Cz"
    assert session.LASTCOM == "EEG = pop_chancenter(EEG, [0 0 0], [4]);"
    assert session.ALLCOM[-1] == session.LASTCOM


def test_pop_chancoresp_autoselects_all_channels_and_fiducials() -> None:
    left = [{"labels": "Nz"}, {"labels": "Cz"}, {"labels": "LPA"}, {"labels": "RPA"}]
    right = [{"labels": "cz"}, {"labels": "rpa"}, {"labels": "lpa"}, {"labels": "nasion"}]
    template = [{"labels": "FidT10"}, {"labels": "FidT9"}, {"labels": "FidNz"}]

    all_left, all_right, command = pop_chancoresp(left, right, "autoselect", "all", return_com=True)
    fid_left, fid_right = pop_chancoresp(left, right, "autoselect", "fiducials")
    template_left, template_right = pop_chancoresp(left, template, "autoselect", "fiducials")

    assert all_left == [2, 3, 4]
    assert all_right == [1, 3, 2]
    assert fid_left == [1, 3, 4]
    assert fid_right == [4, 3, 2]
    assert template_left == [1, 3, 4]
    assert template_right == [3, 1, 2]
    _assert_parseable(command)


def test_pop_loadbci_imports_ascii_file(tmp_path: Path) -> None:
    bci_file = tmp_path / "demo.bci"
    bci_file.write_text("Ch1 Ch2 State\n1 2 0\n3 4 1\n", encoding="utf-8")

    eeg, command = pop_loadbci(bci_file, 256, return_com=True)

    assert eeg["data"].shape == (3, 2)
    assert [chan["labels"] for chan in eeg["chanlocs"]] == ["Ch1", "Ch2", "State"]
    assert command.endswith(", 256);")
    _assert_parseable(command)


def test_readegilocs_uses_packaged_egi_montages_for_upstream_channel_counts() -> None:
    for channel_count in (32, 33, 64, 65, 128, 129, 256, 257):
        eeg = {"nbchan": channel_count, "chanlocs": [], "chaninfo": {}}

        out = readegilocs(eeg)

        assert len(out["chanlocs"]) == channel_count
        expected_nondata = {256: 1, 257: 0}.get(
            channel_count,
            4 if channel_count in {32, 64, 128} else 3,
        )
        assert len(out["chaninfo"]["nodatchans"]) == expected_nondata
        assert out["chanlocs"][0]["labels"] == "E1"


def test_readlocs_tutorial_polar_units_and_repeated_tab_label(tmp_path):
    path = tmp_path / "eeglab_chan32.locs"
    path.write_text("1\t 0\t 0.50669\t FPz\n2\t 23\t 0.71\t \tEOG1\n")
    locs = readlocs(path)
    assert [loc["labels"] for loc in locs] == ["FPz", "EOG1"]
    np.testing.assert_allclose(
        [locs[0]["X"], locs[0]["Y"], locs[0]["Z"]],
        [85 * np.cos(0.00669 * np.pi), 0, -85 * np.sin(0.00669 * np.pi)],
        atol=1e-12,
    )


def test_readlocs_detects_besa_elp_with_count_header(tmp_path):
    path = tmp_path / "standard-10-5-cap385.elp"
    path.write_text("2\nEEG Fp1 -92.698 -72.074 85\nEEG Fp2 92.698 72.074 85\n")
    locs = readlocs(path)
    assert [loc["labels"] for loc in locs] == ["Fp1", "Fp2"]
    assert locs[0]["theta"] == pytest.approx(-17.926)
    assert locs[0]["X"] == pytest.approx(85 * np.cos(np.deg2rad(2.698)) * np.cos(np.deg2rad(17.926)))


_LOOKUP_ROOT = Path(str(files("eegprep").joinpath("resources/channel_location_files")))
_LOOKUP_FIELDS = ("X", "Y", "Z", "theta", "radius", "sph_theta", "sph_phi", "sph_radius")


def test_lookup_locations_match_eeglab(eeglab_matlab_engine):
    paths = sorted(_LOOKUP_ROOT.glob("*/*"))
    # The pinned EEGLAB predates the page 0 reader. Its develop values are checked below.
    paths = [path for path in paths if path.name != "cap128.asc"]
    assert len(paths) == 57
    for path in paths:
        expected = call_matlab(eeglab_matlab_engine, "readlocs", str(path), "defaultelp", "besa")
        actual = readlocs(path, defaultelp="besa")
        assert [row["labels"] for row in actual] == list(expected["labels"].flat), path
        types = (
            [value if np.size(value) else "" for value in expected["type"].flat]
            if "type" in expected.dtype.names
            else [""] * len(actual)
        )
        assert [row.get("type", "") for row in actual] == types, path
        for field in _LOOKUP_FIELDS:
            np.testing.assert_allclose(
                [row[field] for row in actual],
                matlab_field_concat(expected, field).ravel(),
                atol=1e-10,
                rtol=0,
                err_msg=f"{path.name}: {field}",
            )


@pytest.mark.parametrize(
    "mode, values",
    [
        ("topo2all", {"theta": 230, "radius": 0.3}),
        ("sph2all", {"sph_theta": -230, "sph_phi": 36}),
        ("sphbesa2all", {"sph_theta_besa": 54, "sph_phi_besa": -140}),
    ],
)
def test_convertlocs_retains_unwrapped_angles(mode, values):
    loc = convertlocs([values], mode)[0]
    assert loc["theta"] == 230
    assert loc["sph_theta"] == -230


def test_neuroscan_missing_display_position(tmp_path):
    path = tmp_path / "missing.asc"
    path.write_text("#1 Cz\n1 1 0.5 0.5 0.6 0.6\n")
    with pytest.raises(ValueError, match="Channel without position on display page 0"):
        readlocs(path)


def test_neuroscan_cartesian_types(tmp_path):
    path = tmp_path / "channels.dat"
    path.write_text("Cz 69 0 0 85\nM1 88 -80 0 0\nPoint 76 0 85 0\n")
    rows = readlocs(path)
    assert [row["type"] for row in rows] == ["EEG", "REF", "FID"]
    assert rows[1]["Y"] == 80


# MATLAB R2025b, EEGLAB e387145d, readlocs(file, 'defaultelp', 'besa').
@pytest.mark.parametrize(
    "filename, index, label, kind, coordinates",
    [
        (
            'eeglab/chan31_layout.loc',
            27,
            'CB1"',
            '',
            (-78.66075674767637, 25.55842918790555, 19.602347954510588, -162, 0.42592593, 162, 13.333332599999999, 85),
        ),
        (
            'eeglab/dummy_quikcap32_layout.locs',
            0,
            'O2',
            '',
            (
                -75.03897584281243,
                -23.723429711854482,
                32.11465377625162,
                162.455749,
                0.376674,
                -162.455749,
                22.19868,
                85,
            ),
        ),
        (
            'eeglab/easycap_montage11_layout.loc',
            0,
            'FP1',
            '',
            (77.9746325440352, 25.33549392008041, 22.429209247056697, -18, 0.415, 18, 15.300000000000004, 85),
        ),
        (
            'besa_egi/EGI129.elp',
            0,
            'E1',
            'EEG',
            (
                64.32281938505055,
                -53.212463963106835,
                -16.00026828941384,
                39.6,
                0.5602777777777778,
                -39.6,
                -10.849999999999998,
                85,
            ),
        ),
        (
            'besa_egi/GSN129.sfp',
            57,
            'E55',
            '',
            (
                -3.20127,
                -3.9204250587064473e-16,
                8.28249,
                180,
                0.11740024663940457,
                -180,
                68.86795560490718,
                8.879626693335705,
            ),
        ),
        (
            'besa_egi/bti148.elp',
            0,
            'A001',
            '',
            (20.563361125971753, 0, 82.4751367334597, 0, 0.07777777777777778, 0, 76, 85),
        ),
        ('besa_egi/msep.elp', 1, "PO7'", '', (-73.6121593216773, 42.49999999999999, 0, -150, 0.5, 150, 0, 85)),
        (
            'neuroscan/NuAmps40.DAT',
            0,
            'Nasion',
            'FID',
            (8.515992, 0.12485000000000032, 0, -0.8399333436614143, 0.5, 0.8399333436614143, 0, 8.516907142065364),
        ),
        (
            'neuroscan/cap128.asc',
            0,
            'fp1',
            '',
            (
                83.19111572231749,
                17.0916757668493,
                3.4803569295227774,
                -11.609907636324124,
                0.48696303761168563,
                11.609907636324124,
                2.346653229896586,
                85,
            ),
        ),
        (
            'neuroscan/cap128.dat',
            0,
            'FP1',
            '',
            (
                77.36442937613519,
                27.78673225603048,
                21.62504515224565,
                -19.75660191952015,
                0.4181179793149071,
                19.75660191952015,
                14.738763723316726,
                85,
            ),
        ),
        (
            'neuroscan/quik128.DAT',
            0,
            '6',
            '',
            (
                -61.60791009933876,
                57.35564413298228,
                11.823514675530646,
                222.9528754572724,
                0.455578997370603,
                -222.9528754572724,
                7.995780473291464,
                85,
            ),
        ),
        (
            'neuroscan/xyz129.dat',
            0,
            '1',
            '',
            (
                57.406989999999986,
                -57.577549999999995,
                3.1481900000000045,
                45.0849884774639,
                0.48768117648064524,
                -45.0849884774639,
                2.217388233483857,
                81.36736363640338,
            ),
        ),
    ],
)
def test_lookup_recorded_locations(filename, index, label, kind, coordinates):
    loc = readlocs(_LOOKUP_ROOT / filename)[index]
    assert loc["labels"] == label
    assert loc.get("type", "") == kind
    np.testing.assert_allclose([loc[field] for field in _LOOKUP_FIELDS], coordinates, atol=1e-10, rtol=0)


def test_neuroscan_fiducial_cleanup_in_readlocs():
    path = _LOOKUP_ROOT / "neuroscan/NuAmps40.DAT"
    raw = readneurolocs(path)
    cleaned = readlocs(path)
    assert "REF." in [row["labels"] for row in raw]
    assert "REF" in [row["labels"] for row in cleaned]
    assert [row["labels"] for row in cleaned if row.get("type") == "FID"] == ["Nasion", "Left", "Right"]
