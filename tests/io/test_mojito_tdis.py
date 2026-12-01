"""Tests for Mojito L1 TDI reading, writing and subtraction."""

import h5py
import numpy as np
import pytest

pytest.importorskip("mojito")

from mojito.reader import MojitoL1File  # noqa: E402

from gwaith.io import (  # noqa: E402
    is_mojito_l1,
    load_mojito_tdis,
    read_mojito_attrs,
    write_mojito_tdis,
    write_timeseries,
)
from gwaith.types import TimeSeries  # noqa: E402
from tools.subtraction.subtract_signals import main as subtract_main  # noqa: E402

ATTRS = {
    "pipeline_name": "test",
    "laser_frequency": 2.816e14,
    "lolipops_version": "0.0",
}
EPOCH = 1.0e6
DELTA_T = 5.0


def _series(values):
    return TimeSeries(np.asarray(values, dtype=float), epoch=EPOCH, delta_t=DELTA_T)


def _write(path, offset):
    ts_map = {c: _series(np.arange(16) + offset + i) for i, c in enumerate("XYZ")}
    write_mojito_tdis(ts_map, path, attrs=ATTRS)
    return ts_map


def test_round_trip_readable_by_mojito_reader(tmp_path):
    path = tmp_path / "data.hdf"
    ts_map = _write(path, 0.0)

    assert is_mojito_l1(path)
    assert read_mojito_attrs(path) == pytest.approx(ATTRS) or read_mojito_attrs(
        path
    ) == ATTRS
    with MojitoL1File(path) as mojito_file:
        np.testing.assert_array_equal(mojito_file.tdis.x2[:], ts_map["X"].data)
        assert float(mojito_file.tdis.time_sampling.t0) == EPOCH

    loaded = load_mojito_tdis(path, ["X", "Z"])
    assert set(loaded) == {"X", "Z"}
    np.testing.assert_array_equal(loaded["Z"].data, ts_map["Z"].data)
    assert loaded["X"].delta_t == DELTA_T


def test_load_sums_multiple_files(tmp_path):
    first, second = tmp_path / "a.hdf", tmp_path / "b.hdf"
    a = _write(first, 0.0)
    b = _write(second, 100.0)
    loaded = load_mojito_tdis([first, second], ["Y"])
    np.testing.assert_array_equal(loaded["Y"].data, a["Y"].data + b["Y"].data)


def test_load_rejects_unknown_channel(tmp_path):
    path = tmp_path / "data.hdf"
    _write(path, 0.0)
    with pytest.raises(ValueError, match="Unknown Mojito TDI channels"):
        load_mojito_tdis(path, ["Q"])


def test_plain_hdf5_is_not_mojito(tmp_path):
    path = tmp_path / "plain.hdf"
    write_timeseries(_series(np.zeros(4)), str(path), "X")
    assert not is_mojito_l1(path)


def test_subtraction_cli_mojito_all_channels(tmp_path):
    data_path, signal_path = tmp_path / "data.hdf", tmp_path / "signal.hdf"
    out_path = tmp_path / "residual.hdf"
    data = _write(data_path, 10.0)
    signal = _write(signal_path, 3.0)
    with h5py.File(data_path, "r+") as handle:
        handle.create_group("ltts").create_dataset("ltt_12", data=np.ones(4))

    status = subtract_main(
        [
            "--data", str(data_path),
            "--signal-files", str(signal_path),
            "--channels", "X",
            "--channels", "Y", "Z",
            "--output", str(out_path),
        ]
    )
    assert status == 0
    assert read_mojito_attrs(out_path)["pipeline_name"] == "test"
    with h5py.File(out_path, "r") as handle:
        np.testing.assert_array_equal(handle["ltts/ltt_12"][:], np.ones(4))
        assert "eta_12" not in handle["tdis"]
        assert "A2" not in handle["tdis"]
        assert "tdi_flags" in handle["tdis"]
    residual = load_mojito_tdis(out_path, ["X", "Y", "Z"])
    for channel in "XYZ":
        np.testing.assert_allclose(
            residual[channel].data, data[channel].data - signal[channel].data
        )
