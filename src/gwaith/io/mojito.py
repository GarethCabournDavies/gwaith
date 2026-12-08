"""Mojito L1 output helpers for GWAITH.

This module reads and writes TDI-only and orbit-only Mojito L1 files with the
mojito reader and writer APIs. Files written here keep the root attributes
(``pipeline_name``, ``laser_frequency``, ``lolipops_version``) of their source
so that ``mojito.reader.MojitoL1File`` can open them.
"""

import logging
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def silence_logger(name, level=logging.ERROR):
    logger = logging.getLogger(name)
    old_level = logger.level
    logger.setLevel(level)
    try:
        yield
    finally:
        logger.setLevel(old_level)


_CHANNEL_ATTR_MAP = {
    "A": "a2",
    "E": "e2",
    "T": "t2",
    "X": "x2",
    "Y": "y2",
    "Z": "z2",
}

_ORBITS_DATASET_NAMES = [
    "sc_position_1",
    "sc_position_2",
    "sc_position_3",
    "sc_velocity_1",
    "sc_velocity_2",
    "sc_velocity_3",
]


def _series_to_array(series):
    return series.data if hasattr(series, "data") else series


class _MojitoTDIData:
    def __init__(self, channels):
        for label, attr_name in _CHANNEL_ATTR_MAP.items():
            value = channels.get(label) or channels.get(attr_name)
            if value is not None:
                setattr(self, attr_name, _series_to_array(value))


MOJITO_ROOT_ATTRS = ("pipeline_name", "laser_frequency", "lolipops_version")

logger = logging.getLogger("gwaith.io.mojito")


def is_mojito_l1(filepath):
    """Return True if *filepath* is an HDF5 file holding a Mojito ``tdis`` group."""
    import h5py

    try:
        with h5py.File(filepath, "r") as handle:
            return "tdis" in handle
    except OSError:
        return False


def read_mojito_attrs(filepath):
    """Return the Mojito root attributes stored in *filepath*."""
    import h5py

    with h5py.File(filepath, "r") as handle:
        return {
            name: handle.attrs[name].item()
            if hasattr(handle.attrs[name], "item")
            else handle.attrs[name]
            for name in MOJITO_ROOT_ATTRS
            if name in handle.attrs
        }


def load_mojito_tdis(filepath, channels):
    """Load TDI channels from one Mojito L1 file, or the sum of several.

    Parameters
    ----------
    filepath:
        Path, or list of paths whose TDI data are summed by the mojito reader.
    channels:
        Channel names among A, E, T, X, Y, Z.

    Returns
    -------
    dict
        Mapping from channel name to TimeSeries on the file's time sampling.
    """
    import numpy as np
    from mojito.reader import MojitoL1File

    from gwaith.types import TimeSeries

    unknown = [channel for channel in channels if channel not in _CHANNEL_ATTR_MAP]
    if unknown:
        raise ValueError(
            f"Unknown Mojito TDI channels {unknown}; "
            f"expected a subset of {sorted(_CHANNEL_ATTR_MAP)}"
        )
    with MojitoL1File(filepath) as mojito_file:
        tdis = mojito_file.tdis
        sampling = tdis.time_sampling
        logger.debug(
            "Reading Mojito TDI %s with t0=%s dt=%s size=%s",
            channels, sampling.t0, sampling.dt, sampling.size,
        )
        return {
            channel: TimeSeries(
                np.asarray(getattr(tdis, _CHANNEL_ATTR_MAP[channel])[:]),
                epoch=float(sampling.t0),
                delta_t=float(sampling.dt),
            )
            for channel in channels
        }


# Mojito TDI dataset name for each channel label.
_CHANNEL_DATASET_MAP = {label: attr.upper() for label, attr in _CHANNEL_ATTR_MAP.items()}


def write_mojito_residual(source, filepath, residual_map):
    """Write a residual as a copy of a Mojito L1 file with replaced TDI channels.

    The output keeps every group and attribute of *source* (light travel
    times, orbits, metadata), so it can be read wherever the source can.
    TDI datasets for the channels in *residual_map* are overwritten. Other
    TDI observables (e.g. the eta links or unsubtracted channels) would still
    contain the subtracted signals, so they are removed; quality flags and
    the sampling group are kept.

    Parameters
    ----------
    source:
        Mojito L1 file the residual was computed from.
    filepath:
        Output HDF5 file path.
    residual_map:
        Mapping from channel label (A,E,T,X,Y,Z) to TimeSeries.
    """
    import shutil

    import h5py
    import numpy as np

    shutil.copyfile(source, filepath)
    replaced = {_CHANNEL_DATASET_MAP[label] for label in residual_map}
    with h5py.File(filepath, "r+") as handle:
        tdis = handle["tdis"]
        for label, series in residual_map.items():
            name = _CHANNEL_DATASET_MAP[label]
            values = np.asarray(_series_to_array(series))
            if tdis[name].shape != values.shape:
                raise ValueError(
                    f"Residual {label} has shape {values.shape}, expected "
                    f"{tdis[name].shape} from {source}"
                )
            logger.debug("Replacing tdis/%s in %s", name, filepath)
            tdis[name][...] = values
        for name in list(tdis.keys()):
            if name == "sampling" or name.endswith("_flags") or name in replaced:
                continue
            logger.debug("Removing unsubtracted tdis/%s from %s", name, filepath)
            del tdis[name]


def write_mojito_tdis(ts_map, filepath, attrs=None):
    """Write a TDI-only Mojito L1 file.

    Parameters
    ----------
    ts_map:
        Mapping from channel names (A,E,T,X,Y,Z) to TimeSeries objects.
        Channels not in the mapping are created as empty datasets.
    filepath:
        Output HDF5 file path.
    attrs:
        Mojito root attributes (``pipeline_name``, ``laser_frequency``,
        ``lolipops_version``), usually from :func:`read_mojito_attrs` on the
        source file. They are required for ``MojitoL1File`` to read the TDI
        group back.
    """
    # Load the optional backend only when writing Mojito data.
    from mojito import writer
    from mojito.sampling import UniformTimeSampling

    if not isinstance(ts_map, dict):
        raise TypeError("TDI output requires a mapping of channel TimeSeries objects")
    if not ts_map:
        raise ValueError("No TDI timeseries provided for output")

    first_epoch = None
    first_delta_t = None
    first_length = None
    for series in ts_map.values():
        if not hasattr(series, "data"):
            raise TypeError("All values in TDI mapping must be TimeSeries objects")
        epoch = float(series.epoch)
        delta_t = float(series.delta_t)
        length = len(series.data)
        if first_epoch is None:
            first_epoch = epoch
            first_delta_t = delta_t
            first_length = length
        elif epoch != first_epoch:
            raise ValueError("Inconsistent epoch values across TDI timeseries")
        elif delta_t != first_delta_t:
            raise ValueError("Inconsistent delta_t across TDI timeseries")
        elif length != first_length:
            raise ValueError("Inconsistent length across TDI timeseries")

    data_object = _MojitoTDIData(ts_map)
    time_sampling = UniformTimeSampling(
        t0=first_epoch, dt=first_delta_t, size=first_length
    )
    filepath = Path(filepath)
    with writer.MojitoL1File(filepath, mode="w") as mojito_file:
        with silence_logger("mojito.writer"):
            writer.create_tdis(mojito_file, time_sampling, data=data_object)
        root = mojito_file.files[0]
        for name, value in (attrs or {}).items():
            logger.debug("Setting Mojito root attribute %s=%s", name, value)
            root.attrs[name] = value
        root.attrs["epoch"] = first_epoch
        root.attrs["delta_t"] = first_delta_t


def write_mojito_orbits(orbits_obj, filepath):
    """Write an orbits-only Mojito L1 file.

    Parameters
    ----------
    orbits_obj:
        Mojito Orbits object or a lightweight object with orbit datasets.
    filepath:
        Output HDF5 file path.
    """
    from mojito import writer

    if orbits_obj is None:
        raise ValueError("No orbits object provided for output")
    if not hasattr(orbits_obj, "time_sampling"):
        raise TypeError("Orbits object must provide time_sampling")

    time_sampling = orbits_obj.time_sampling
    filepath = Path(filepath)
    with writer.MojitoL1File(filepath, mode="w") as mojito_file:
        with silence_logger("mojito.writer"):
            writer.create_orbits(mojito_file, time_sampling, data=orbits_obj)
        root = mojito_file.files[0]
        root.attrs["epoch"] = float(time_sampling.t0)
        root.attrs["delta_t"] = float(time_sampling.dt)
