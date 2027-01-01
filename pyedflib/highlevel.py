# Copyright (c) 2019 - 2023 Simon Kern
# Copyright (c) 2015 - 2023 Holger Nahrstaedt
# Copyright (c) 2011, 2015, Chris Lee-Messer
# Copyright (c) 2016-2017 The pyedflib Developers
#                         <https://github.com/holgern/pyedflib>
# See LICENSE for license details.
"""
Created on Tue Jan  7 12:13:47 2020

This file contains high-level functions to work with pyedflib.

Includes
    - Reading and writing EDFs
    - Anonymizing EDFs
    - Comparing EDFs
    - Renaming Channels from EDF files
    - Dropping Channels from EDF files
    - Cropping EDFs

@author: skjerns
"""

import os
import warnings
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any

import numpy as np

import pyedflib

# from . import EdfWriter
# from . import EdfReader


def tqdm(iterable: Iterable, *args: Any, **kwargs: Any) -> Iterable:
    """
    These is an optional dependency that shows a progress bar for some
    of the functions, e.g. loading.

    install this dependency with `pip install tqdm`

    if not installed this is just a pass through iterator.
    """
    try:
        from tqdm import tqdm as iterator
    except ImportError:
        return iterable
    else:
        return iterator(iterable, *args, **kwargs)


def _parse_date(string: str) -> datetime:
    """
    A simple dateparser that detects common  date formats

    Parameters
    ----------
    string : str
        a date string in format as denoted below.

    Returns
    -------
    datetime.datetime
        datetime object of a time.

    """
    # some common formats.
    formats = ["%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y", "%Y.%m.%d", "%d %b %Y", "%Y/%m/%d", "%d/%m/%Y"]
    for f in formats:
        try:
            return datetime.strptime(string, f)
        except ValueError:
            pass
    try:
        import dateparser
    except ImportError as e:
        print(
            "dateparser is not installed. to convert strings to dates install via `pip install dateparser`."
        )
        raise ValueError("birthdate must be datetime object or of format `%d-%m-%Y`, eg. `24-01-2020`") from e
    else:
        return dateparser.parse(string)


def dig2phys(
    signal: np.ndarray | int, dmin: int, dmax: int, pmin: float, pmax: float
) -> np.ndarray | float:
    """
    converts digital edf values to physical values

    Parameters
    ----------
    signal : np.ndarray or int
        A numpy array with int values (digital values) or an int.
    dmin : int
        digital minimum value of the edf file (eg -2048).
    dmax : int
        digital maximum value of the edf file (eg 2048).
    pmin : float
        physical maximum value of the edf file (eg -200.0).
    pmax : float
        physical maximum value of the edf file (eg 200.0).

    Returns
    -------
    physical : np.ndarray or float
        converted physical values

    """
    m = (pmax - pmin) / (dmax - dmin)
    b = pmax / m - dmax
    physical = m * (signal + b)
    return physical


def phys2dig(
    signal: np.ndarray | int, dmin: int, dmax: int, pmin: float, pmax: float
) -> np.ndarray | int:
    """
    converts physical values to digital values

    Parameters
    ----------
    signal : np.ndarray or int
        A numpy array with int values (digital values) or an int.
    dmin : int
        digital minimum value of the edf file (eg -2048).
    dmax : int
        digital maximum value of the edf file (eg 2048).
    pmin : float
        physical maximum value of the edf file (eg -200.0).
    pmax : float
        physical maximum value of the edf file (eg 200.0).

    Returns
    -------
    digital : np.ndarray or int
        converted digital values

    """
    m = (pmax - pmin) / (dmax - dmin)
    b = pmax / m - dmax
    digital = signal / m - b
    return digital


def make_header(
    technician: str = "",
    recording_additional: str = "",
    patientname: str = "",
    patient_additional: str = "",
    patientcode: str = "",
    equipment: str = "",
    admincode: str = "",
    sex: str = "",
    startdate: datetime | None = None,
    birthdate: str | datetime = "",
    gender: str | None = None,
) -> dict:
    """
    A convenience function to create an EDF header (a dictionary) that
    can be used by pyedflib to update the main header of the EDF

    Parameters
    ----------
    technician : str, optional
        name of the technician. The default is ''.
    recording_additional : str, optional
        comments etc. The default is ''.
    patientname : str, optional
        the name of the patient. The default is ''.
    patient_additional : TYPE, optional
        more info about the patient. The default is ''.
    patientcode : str, optional
        alphanumeric code. The default is ''.
    equipment : str, optional
        which system was used. The default is ''.
    admincode : str, optional
        code of the admin. The default is ''.
    sex : str, optional
        sex of patient. The default is ''.
    startdate : datetime.datetime, optional
        startdate of recording. The default is None.
    birthdate : str/datetime.datetime, optional
        date of birth of the patient. The default is ''.

    Returns
    -------
    header : dict
        a dictionary with the values given filled in.

    """

    if birthdate != "" and isinstance(birthdate, str):
        birthdate = _parse_date(birthdate)
    if startdate is None:
        now = datetime.now()
        startdate = datetime(now.year, now.month, now.day, now.hour, now.minute, now.second)
        del now
    if isinstance(birthdate, datetime):
        birthdate = birthdate.strftime("%d %b %Y").lower()

    # backwards compatibility
    if gender is not None:
        if sex == "":
            sex = gender
            warnings.warn(
                "Parameter 'gender' is deprecated, use 'sex' instead.", DeprecationWarning, stacklevel=2
            )
        elif sex != gender:
            raise ValueError(
                f"Defined both parameters 'sex' and 'gender', with different values: {sex} != {gender}"
            )
    gender = sex

    local = locals()

    header = {}
    for var in local:
        if isinstance(local[var], datetime):
            header[var] = local[var]
        else:
            header[var] = str(local[var])
    return header


def make_signal_header(
    label: str,
    dimension: str = "uV",
    sample_frequency: int | float | None = 256,
    physical_min: float = -200,
    physical_max: float = 200,
    digital_min: float | int = -32768,
    digital_max: float | int = 32767,
    transducer: str = "",
    prefiler: str = "",
) -> dict:
    """
    A convenience function that creates a signal header for a given signal.
    This can be used to create a list of signal headers that is used by
    pyedflib to create an edf. With this, different sampling frequencies
    can be indicated.

    Parameters
    ----------
    label : str
        the name of the channel.
    dimension : str, optional
        dimension, eg mV. The default is 'uV'.
    sample_frequency : int, optional
        sampling frequency. The default is 256.
    physical_min : float, optional
        minimum value in dimension. The default is -200.
    physical_max : float, optional
        maximum value in dimension. The default is 200.
    digital_min : int, optional
        digital minimum of the ADC. The default is -32768.
    digital_max : int, optional
        digital maximum of the ADC. The default is 32767.
    transducer : str, optional
        electrode type that was used. The default is ''.
    prefiler : str, optional
        filtering and sampling method. The default is ''.

    Returns
    -------
    signal_header : dict
        a signal header that can be used to save a channel to an EDF.

    """

    signal_header = {
        "label": label,
        "dimension": dimension,
        "sample_frequency": sample_frequency,
        "physical_min": physical_min,
        "physical_max": physical_max,
        "digital_min": digital_min,
        "digital_max": digital_max,
        "transducer": transducer,
        "prefilter": prefiler,
    }
    return signal_header


def make_signal_headers(
    list_of_labels: list[str],
    dimension: str = "uV",
    sample_frequency: int | float | None = 256,
    physical_min: float = -200.0,
    physical_max: float = 200.0,
    digital_min: float | int = -32768,
    digital_max: float | int = 32767,
    transducer: str = "",
    prefiler: str = "",
) -> list[dict]:
    """
    A function that creates signal headers for a given list of channel labels.
    This can only be used if each channel has the same sampling frequency

    Parameters
    ----------
    list_of_labels : list of str
        A list with labels for each channel.
    dimension : str, optional
        dimension, eg mV. The default is 'uV'.
    sample_frequency : int, optional
        sampling frequency. The default is 256.
    physical_min : float, optional
        minimum value in dimension. The default is -200.
    physical_max : float, optional
        maximum value in dimension. The default is 200.
    digital_min : int, optional
        digital minimum of the ADC. The default is -32768.
    digital_max : int, optional
        digital maximum of the ADC. The default is 32767.
    transducer : str, optional
        electrode type that was used. The default is ''.
    prefiler : str, optional
        filtering and sampling method. The default is ''.

    Returns
    -------
    signal_headers : list of dict
        returns n signal headers as a list to save several signal headers.

    """
    signal_headers = []
    for label in list_of_labels:
        header = make_signal_header(
            label,
            dimension=dimension,
            sample_frequency=sample_frequency,
            physical_min=physical_min,
            physical_max=physical_max,
            digital_min=digital_min,
            digital_max=digital_max,
            transducer=transducer,
            prefiler=prefiler,
        )
        signal_headers.append(header)
    return signal_headers


def read_edf(
    edf_file: str,
    ch_nrs: list[int] | None = None,
    ch_names: list[str] | None = None,
    digital: bool = False,
    verbose: bool = False,
) -> tuple[np.ndarray | list[np.ndarray], list[dict], dict]:
    """
    Convenience function for reading EDF+/BDF data with pyedflib.

    Will load the edf and return the signals, the headers of the signals
    and the header of the EDF. If all signals have the same sample frequency
    will return a numpy array, else a list with the individual signals


    Parameters
    ----------
    edf_file : str
        link to an edf file.
    ch_nrs : list of int, optional
        The indices of the channels to read. The default is None.
    ch_names : list of str, optional
        The names of channels to read. The default is None.
    digital : bool, optional
        will return the signals as digital values (ADC). The default is False.
    verbose : bool, optional
        Print progress bar while loading or not. The default is False.

    Returns
    -------
    signals : np.ndarray or list
        the signals of the chosen channels contained in the EDF.
    signal_headers : list
        one signal header for each channel in the EDF.
    header : dict
        the main header of the EDF file containing meta information.

    """
    assert (ch_nrs is None) or (ch_names is None), "names xor numbers should be supplied"
    if ch_nrs is not None and not isinstance(ch_nrs, list):
        ch_nrs = [ch_nrs]
    if ch_names is not None and not isinstance(ch_names, list):
        ch_names = [ch_names]

    with pyedflib.EdfReader(edf_file) as f:
        n_chrs = f.signals_in_file

        # find out which number corresponds to which channel
        if ch_names is not None:
            available_chs = [ch.upper() for ch in f.getSignalLabels()]
            ch_nrs = []
            for ch in ch_names:
                if ch.upper() not in available_chs:
                    warnings.warn(f"{ch} is not in source file (contains {available_chs})")
                    print("will be ignored.")
                else:
                    ch_nrs.append(available_chs.index(ch.upper()))

        # if there ch_nrs is not given, load all channels

        if ch_nrs is None:  # no numbers means we load all
            ch_nrs = range(n_chrs)  # type: ignore[assignment]

        # convert negative numbers into positives
        ch_nrs = [n_chrs + ch if ch < 0 else ch for ch in ch_nrs]  # type: ignore[union-attr]

        # load headers, signal information and
        header = f.getHeader()
        signal_headers = [f.getSignalHeader(c) for c in ch_nrs]

        # add annotations to header
        annotations = f.readAnnotations()
        annotations = [[s, d, a] for s, d, a in zip(*annotations)]
        header["annotations"] = annotations

        signals = []
        for c in tqdm(ch_nrs, desc="Reading Channels", disable=not verbose):
            signal = f.readSignal(c, digital=digital)
            signals.append(signal)

        # we can only return a np.array if all signals have the same samplefreq
        sfreqs = [shead["sample_frequency"] for shead in signal_headers]
        all_sfreq_same = sfreqs[1:] == sfreqs[:-1]
        if all_sfreq_same:
            dtype = np.int32 if digital else float
            signals = np.array(signals, dtype=dtype)

    assert len(signals) == len(signal_headers), (
        "Something went wrong, lengths of headers is not length of signals"
    )
    del f
    return signals, signal_headers, header


def write_edf(
    edf_file: str,
    signals: np.ndarray | list[np.ndarray],
    signal_headers: list[dict],
    header: dict | None = None,
    digital: bool = False,
    file_type: int = -1,
) -> bool:
    """
    Write signals to an edf_file. Header can be generated on the fly with
    generic values. EDF+/BDF+ is selected based on the filename extension,
    but can be overwritten by setting file_type to pyedflib.FILETYPE_XXX

    Parameters
    ----------
    edf_file : np.ndarray or list
        where to save the EDF file
    signals : list
        The signals as a list of arrays or a ndarray.

    signal_headers : list of dict
        a list with one signal header(dict) for each signal.
        See pyedflib.EdfWriter.setSignalHeader..
    header : dict
        a main header (dict) for the EDF file, see
        pyedflib.EdfWriter.setHeader for details.
        If no header present, will create an empty header
    digital : bool, optional
        whether the signals are in digital format (ADC). The default is False.
    file_type: int, optional
        choose file_type for saving.
        EDF = 0, EDF+ = 1, BDF = 2, BDF+ = 3, automatic from extension = -1

    Returns
    -------
    bool
         True if successful, False if failed.
    """
    assert header is None or isinstance(header, dict), "header must be dictioniary or None"
    assert isinstance(signal_headers, list), "signal headers must be list"
    assert len(signal_headers) == len(signals), "signals and signal_headers must be same length"
    assert file_type in [-1, 0, 1, 2, 3], "file_type must be in range -1, 3"

    # copy objects to prevent accidental changes to mutable objects
    header = deepcopy(header)
    signal_headers = deepcopy(signal_headers)

    if file_type == -1:
        ext = os.path.splitext(edf_file)[-1]
        if ext.lower() == ".edf":
            file_type = pyedflib.FILETYPE_EDFPLUS
        elif ext.lower() == ".bdf":
            file_type = pyedflib.FILETYPE_BDFPLUS
        else:
            raise ValueError(f"Unknown extension {ext}")

    n_channels = len(signals)

    # if there is no header, we create one with dummy values
    if header is None:
        header = {}
    default_header = make_header()
    default_header.update(header)
    header = default_header

    # check dmin, dmax and pmin, pmax dont exceed signal min/max
    for sig, shead in zip(signals, signal_headers):
        if "sample_rate" in shead:
            raise FutureWarning("Use of `sample_rate` is deprecated, use `sample_frequency` instead")

        dmin, dmax = shead["digital_min"], shead["digital_max"]
        pmin, pmax = shead["physical_min"], shead["physical_max"]
        label = shead["label"]
        if digital:  # exception as it will lead to clipping
            assert dmin <= sig.min(), (
                f"digital_min is {dmin}, but signal_min is {sig.min()} for channel {label}"
            )
            assert dmax >= sig.max(), (
                f"digital_max is {dmax}, but signal_max is {sig.max()} for channel {label}"
            )
            assert pmin != pmax, f"physical_min {pmin} should be different from physical_max {pmax}"
        else:
            # physical_min is larger than physical_max if the channel has a negative gain
            (low, low_name), (high, high_name) = sorted(
                [(float(pmin), "phys_min"), (float(pmax), "phys_max")]
            )
            # The signal can exceed the limits by a rounding error, for example if it
            # has been read from an EDF file. Only warn if this is at most one digital step.
            if dmin >= dmax:
                raise ValueError(
                    f"digital_min {dmin} must be smaller than digital_max {dmax} for channel {label}"
                )
            edf_accuracy = (high - low) / (float(dmax) - float(dmin))
            msg_low = f"{low_name} is {low}, but signal_min is {sig.min()} for channel {label}"
            msg_high = f"{high_name} is {high}, but signal_max is {sig.max()} for channel {label}"
            assert low - edf_accuracy <= sig.min(), msg_low
            assert high + edf_accuracy >= sig.max(), msg_high
            if sig.min() < low:
                warnings.warn(msg_low, category=UserWarning)
            if sig.max() > high:
                warnings.warn(msg_high, category=UserWarning)

    # get annotations, in format [[timepoint, duration, description], [...]]
    annotations = header.get("annotations", [])

    with pyedflib.EdfWriter(edf_file, n_channels=n_channels, file_type=file_type) as f:
        f.setSignalHeaders(signal_headers)
        f.setHeader(header)
        if len(annotations) > 0:
            # each datarecord can hold at most one annotation per annotation
            # signal, excess annotations would be silently discarded (#187),
            # so set the number of annotation signals to fit all of them.
            smp_per_record = f.get_smp_per_record(0)
            n_records = int(np.ceil(len(signals[0]) / smp_per_record))
            n_annot_signals = int(np.ceil(len(annotations) / max(n_records, 1)))
            if n_annot_signals > 1:
                f.set_number_of_annotation_signals(n_annot_signals)
        f.writeSamples(signals, digital=digital)
        for annotation in annotations:
            f.writeAnnotation(*annotation)
    del f

    return os.path.isfile(edf_file)


def write_edf_quick(
    edf_file: str,
    signals: np.ndarray,
    sfreq: float | int,
    digital: bool = False,
) -> bool:
    """
    wrapper for write_pyedf without creating headers.
    Use this if you don't care about headers or channel names and just
    want to dump some signals with the same sampling freq. to an edf

    Parameters
    ----------
    edf_file : str
        where to store the data/edf.
    signals : np.ndarray
        The signals you want to store as numpy array.
    sfreq : int
        the sampling frequency of the signals.
    digital : bool, optional
        if the data is present digitally (int) or as mV/uV.The default is False.

    Returns
    -------
    bool
        True if successful, else False or raise Error.

    """
    signals = np.atleast_2d(signals)
    header = make_header(technician="pyedflib-quickwrite")
    labels = [f"CH_{i}" for i in range(len(signals))]
    pmin, pmax = signals.min(), signals.max()
    signal_headers = make_signal_headers(labels, sample_frequency=sfreq, physical_min=pmin, physical_max=pmax)
    return write_edf(edf_file, signals, signal_headers, header, digital=digital)


def read_edf_header(edf_file: str, read_annotations: bool = True) -> dict:
    """
    Reads the header and signal headers of an EDF file and it's annotations

    Parameters
    ----------
    edf_file : str
        EDF/BDF file to read.

    Returns
    -------
    summary : dict
        header of the edf file as dictionary.

    """
    assert os.path.isfile(edf_file), f"file {edf_file} does not exist"
    with pyedflib.EdfReader(edf_file) as f:
        summary = f.getHeader()
        summary["Duration"] = f.getFileDuration()
        summary["SignalHeaders"] = f.getSignalHeaders()
        summary["channels"] = f.getSignalLabels()
        if read_annotations:
            annotations = f.readAnnotations()
            summary["annotations"] = [[s, d, a] for s, d, a in zip(*annotations)]
    del f
    return summary


def compare_edf(
    edf_file1: str,
    edf_file2: str,
    verbose: bool = False,
) -> bool:
    """
    Loads two edf files and checks whether the values contained in
    them are the same. Does not check the header or annotations data.

    Mainly to verify that other options (eg anonymization) produce the
    same EDF file.

    Parameters
    ----------
    edf_file1 : str
        edf file 1 to compare.
    edf_file2 : str
        edf file 2 to compare.
    verbose : bool, optional
        print progress or not. The default is False.

    Returns
    -------
    bool
        True if signals are equal, else raises error.
    """
    signals1, shead1, _ = read_edf(edf_file1, digital=True, verbose=verbose)
    signals2, shead2, _ = read_edf(edf_file2, digital=True, verbose=verbose)

    assert len(signals1) == len(signals2), f"Different channel counts: {len(signals1)} and {len(signals2)}"
    for i, sigs in enumerate(zip(signals1, signals2)):
        s1, s2 = sigs
        assert len(s1) == len(s2), f"Different sample counts for channel {i}: {len(s1)} and {len(s2)}"
        if np.array_equal(s1, s2):
            continue  # early stopping
        s1 = np.abs(s1)
        s2 = np.abs(s2)
        if np.array_equal(s1, s2):
            continue  # early stopping
        close = np.mean(np.isclose(s1, s2))
        assert close > 0.99, (
            "Error, digital values of {} and {} for ch {}: {} are not the same: {:.3f}".format(
                edf_file1, edf_file2, shead1[i]["label"], shead2[i]["label"], close
            )
        )

    dmin1, dmax1 = shead1[i]["digital_min"], shead1[i]["digital_max"]
    pmin1, pmax1 = shead1[i]["physical_min"], shead1[i]["physical_max"]
    dmin2, dmax2 = shead2[i]["digital_min"], shead2[i]["digital_max"]
    pmin2, pmax2 = shead2[i]["physical_min"], shead2[i]["physical_max"]

    for i, sigs in enumerate(zip(signals1, signals2)):
        s1, s2 = sigs

        # convert to physical values, no need to load all data again
        s1 = dig2phys(s1, dmin1, dmax1, pmin1, pmax1)
        s2 = dig2phys(s2, dmin2, dmax2, pmin2, pmax2)

        # compare absolutes in case of inverted signals
        if np.array_equal(s1, s2):
            continue  # early stopping
        s1 = np.abs(s1)
        s2 = np.abs(s2)
        if np.array_equal(s1, s2):
            continue  # early stopping
        min_dist = np.abs(dig2phys(1, dmin1, dmax1, pmin1, pmax1))
        close = np.mean(np.isclose(s1, s2, atol=min_dist))
        assert close > 0.99, (
            "Error, physical values of {} and {} for ch {}: {} are not the same: {:.3f}".format(
                edf_file1, edf_file2, shead1[i]["label"], shead2[i]["label"], close
            )
        )
    return True


def drop_channels(
    edf_source: str,
    edf_target: str | None = None,
    to_keep: list[str] | list[int] | None = None,
    to_drop: list[str] | list[int] | None = None,
    verbose: bool = False,
) -> str:
    """
    Remove channels from an edf file. Save the file.
    For safety reasons, no source files can be overwritten.

    Parameters
    ----------
    edf_source : str
        The source edf file from which to drop channels.
    edf_target : str, optional
        Where to save the file. If None, the input filename appended with
        '_dropped' is used, keeping its extension.
        The default is None.
    to_keep : list, optional
         A list of channel names or indices that will be kept.
         Strings will always be interpreted as channel names.
         'to_keep' will overwrite any droppings proposed by to_drop.
         The default is None.
    to_drop : list, optional
        A list of channel names/indices that should be dropped.
        Strings will be interpreted as channel names. The default is None.
    verbose : bool, optional
        print progress or not. The default is False.

    Returns
    -------
    edf_target : str
         the target filename with the dropped channels.

    """

    # convert to list if necessary
    if isinstance(to_keep, (int, str)):
        to_keep = [to_keep]
    if isinstance(to_drop, (int, str)):
        to_drop = [to_drop]
    # copy, names are replaced by indices below and the caller's list must not change
    if to_keep is not None:
        to_keep = list(to_keep)
    if to_drop is not None:
        to_drop = list(to_drop)

    # check all parameters are good
    assert to_keep is None or to_drop is None, "Supply only to_keep xor to_drop"
    if to_keep is not None:
        assert all(isinstance(ch, (str, int)) for ch in to_keep), "channels must be int or string"
    if to_drop is not None:
        assert all(isinstance(ch, (str, int)) for ch in to_drop), "channels must be int or string"
    assert os.path.exists(edf_source), f"source file {edf_source} does not exist"
    assert edf_source != edf_target, "For safet, target must not be source file."

    if edf_target is None:
        # keep the extension, write_edf() selects EDF+ or BDF+ by it
        file, ext = os.path.splitext(edf_source)
        edf_target = f"{file}_dropped{ext}"
    if os.path.exists(edf_target):
        warnings.warn("Target file will be overwritten")

    ch_names = read_edf_header(edf_source)["channels"]
    # convert to all lowercase for compatibility
    ch_names = [ch.lower() for ch in ch_names]
    ch_nrs = list(range(len(ch_names)))

    if to_keep is not None:
        for i, ch in enumerate(to_keep):
            if isinstance(ch, str):
                ch_idx = ch_names.index(ch.lower())
                to_keep[i] = ch_idx  # type: ignore[call-overload]
        load_channels = list(to_keep)
    elif to_drop is not None:
        for i, ch in enumerate(to_drop):
            if isinstance(ch, str):
                ch_idx = ch_names.index(ch.lower())
                to_drop[i] = ch_idx  # type: ignore[call-overload]
        to_drop = [len(ch_nrs) + ch if ch < 0 else ch for ch in to_drop]  # type: ignore[assignment,operator]

        for ch in to_drop:
            ch_nrs.remove(ch)  # type: ignore[arg-type]
        load_channels = list(ch_nrs)
    else:
        raise ValueError

    signals, signal_headers, header = read_edf(
        edf_source, ch_nrs=load_channels, digital=True, verbose=verbose  # type: ignore[arg-type]
    )

    write_edf(edf_target, signals, signal_headers, header, digital=True)
    return edf_target


def anonymize_edf(
    edf_file: str,
    new_file: str | None = None,
    to_remove: list[str] = ("patientname", "birthdate"),  # type: ignore[assignment]
    new_values: list[str] = ("xxx", ""),  # type: ignore[assignment]
    verify: bool = False,
    verbose: bool = False,
) -> bool:
    """Anonymize an EDF file by replacing values of header fields.

    This function can be used to overwrite all header information that is
    patient specific, for example birthdate and patientname. All header fields
    can be overwritten this way (i.e., all header.keys() given
    _, _, header = read_edf(edf_file, digital=True)).

    Parameters
    ----------
    edf_file : str
         Filename of an EDF/BDF.
    new_file : str | None
         The filename of the anonymized file. If None, the input filename
         appended with '_anonymized' is used. Defaults to None.
    to_remove : list of str
        List of attributes to overwrite in the `edf_file`. A ValueError is
        raised if one of them is not a header field. Defaults to
        ['patientname', 'birthdate'].
    new_values : list of str
        List of values used for overwriting the attributes specified in
        `to_remove`. Each item in `to_remove` must have a corresponding item
        in `new_values`. Defaults to ['xxx', ''].
    verify : bool
        Compare `edf_file` and `new_file` for equality (i.e., double check that
        values are same). Defaults to False
    verbose : bool, optional
        print progress or not. The default is False.

    Returns
    -------
    bool
        True if successful, or if `verify` is False. Raises an error otherwise.

    """
    if not len(to_remove) == len(new_values):
        raise AssertionError("Each `to_remove` must have one `new_value`")

    if new_file is None:
        file, ext = os.path.splitext(edf_file)
        new_file = f"{file}_anonymized{ext}"

    signals, signal_headers, header = read_edf(edf_file, digital=True, verbose=verbose)

    # a misspelled field would silently stay in the file
    unknown = [attr for attr in to_remove if attr not in header]
    if unknown:
        raise ValueError(f"{unknown} are not header fields, must be in {list(header)}")

    for new_val, attr in zip(new_values, to_remove):
        header[attr] = new_val
    # only "sex" is written, "gender" is its deprecated name
    if "gender" in to_remove and "sex" not in to_remove:
        header["sex"] = header["gender"]

    write_edf(new_file, signals, signal_headers, header, digital=True)
    if verify:
        compare_edf(edf_file, new_file, verbose=verbose)
    return True


def crop_edf(
    edf_file: str,
    *,
    new_file: str | None = None,
    start: datetime | int | float | None = None,
    stop: datetime | int | float | None = None,
    start_format: str = "datetime",
    stop_format: str = "datetime",
    verbose: bool = True,
) -> None:
    """Crop an EDF file to desired start/stop times.

    The new start/end times can be either specified as a datetime.datetime or
    as seconds from the beginning of the recording.
    For example, using `crop_edf(..., start=10, start_format="seconds") will
    remove the first 10-seconds of the recording.

    Annotations with an onset within the new start/stop window are kept and
    shifted to the new start, all other annotations are dropped.

    Parameters
    ----------
    edf_file : str
        The path to the EDF file.
    new_file : str | None
         The path to the new cropped file. If None (default), the input
         filename appended with '_cropped' is used.
    start : datetime.datetime | int | float | None
        The new start. Can be None to keep the original start time of
        the recording.
    stop : datetime.datetime | int | float | None
        The new stop. Can be None to keep the original end time of the
        recording.
    start_format : str
        The format of ``start``: "datetime" (default) or "seconds".
    stop_format : str
        The format of ``stop``: "datetime" (default) or "seconds".
    verbose : bool
        If True (default), print some details about the original and cropped
        file.
    """
    # Check input
    assert start_format in ["datetime", "seconds"]
    assert stop_format in ["datetime", "seconds"]
    if start_format == "datetime":
        assert isinstance(start, (datetime, type(None)))
    else:
        assert isinstance(start, (int, float, type(None)))
    if stop_format == "datetime":
        assert isinstance(stop, (datetime, type(None)))
    else:
        assert isinstance(stop, (int, float, type(None)))

    # Open the original EDF file
    edf = pyedflib.EdfReader(edf_file)
    signals_headers = edf.getSignalHeaders()
    header = edf.getHeader()

    # Define new start time
    current_start = edf.getStartdatetime()
    if start is None:
        start = current_start
    elif start_format == "seconds":
        start = current_start + timedelta(seconds=start)  # type: ignore[arg-type]
    else:
        pass
    assert current_start <= start, "start must not be before current start of recording"  # type: ignore[operator]
    start_diff_from_start = (start - current_start).total_seconds()  # type: ignore[operator,union-attr]

    # Define new stop time
    current_stop = current_start + timedelta(seconds=edf.getFileDuration())
    current_duration = current_stop - current_start
    if stop is None:
        stop = current_stop
    elif stop_format == "seconds":
        stop = current_start + timedelta(seconds=stop)  # type: ignore[arg-type]
    else:
        pass
    assert stop <= current_stop, "new stop value must not be after current end of recording"  # type: ignore[operator]
    assert start < current_stop, "new start value must not be after current end of recording"  # type: ignore[operator]
    assert stop > current_start, "new stop value must not be before current start of recording"  # type: ignore[operator]
    stop_diff_from_start = (stop - current_start).total_seconds()  # type: ignore[operator,union-attr]

    # Crop each signal
    signals = []
    for i in range(len(edf.getSignalHeaders())):
        sf = edf.getSampleFrequency(i)
        # Convert from seconds to samples
        start_idx = int(np.round(start_diff_from_start * sf))
        stop_idx = int(np.round(stop_diff_from_start * sf))
        # We use digital=True in reading and writing to avoid precision loss
        signals.append(edf.readSignal(i, start=start_idx, n=stop_idx - start_idx, digital=True))

    # Keep the annotations whose onset lies within the cropped window,
    # shifted to be relative to the new start of the recording
    annotations = [
        [onset - start_diff_from_start, duration, text]
        for onset, duration, text in zip(*edf.readAnnotations())
        if start_diff_from_start <= onset < stop_diff_from_start
    ]
    edf.close()

    # Update header startdate and save file
    header["startdate"] = start  # type: ignore[assignment]
    header["annotations"] = annotations  # type: ignore[assignment]
    if new_file is None:
        file, ext = os.path.splitext(edf_file)
        new_file = f"{file}_cropped{ext}"
    write_edf(new_file, signals, signals_headers, header, digital=True)

    # Safety check: are we able to load the new EDF file?
    # Get new EDF start, stop and duration
    with pyedflib.EdfReader(new_file) as edf:
        start = edf.getStartdatetime()
        stop = start + timedelta(seconds=edf.getFileDuration())  # type: ignore[operator]
        duration = stop - start  # type: ignore[operator]
        edf.close()

    # Verbose
    if verbose:
        print(f"Original: {current_start} to {current_stop} ({current_duration})")
        print(f"Truncated: {start} to {stop} ({duration})")
        print(f"Successfully written file: {new_file}")


def rename_channels(
    edf_file: str,
    mapping: dict,
    new_file: str | None = None,
    verbose: bool = False,
) -> bool:
    """
    A convenience function to rename channels in an EDF file.

    Parameters
    ----------
    edf_file : str
        an string pointing to an edf file.
    mapping : dict
         a dictionary with channel mappings as key:value.
         eg: {'M1-O2':'A1-O2'}
    new_file : str, optional
        the new filename. If None will be edf_file + '_renamed'
        The default is None.
    verbose : bool, optional
        print progress or not. The default is False.

    Returns
    -------
    bool
        True if successful, False if failed.

    """
    header = read_edf_header(edf_file)
    channels = header["channels"]
    if new_file is None:
        file, ext = os.path.splitext(edf_file)
        new_file = f"{file}_renamed{ext}"

    signal_headers = []
    signals = []
    for ch_nr in tqdm(range(len(channels)), disable=not verbose):
        signal, signal_header, _ = read_edf(edf_file, digital=True, ch_nrs=ch_nr, verbose=verbose)
        ch = signal_header[0]["label"]
        if ch in mapping:
            if verbose:
                print(f"{ch} to {mapping[ch]}")
            ch = mapping[ch]
            signal_header[0]["label"] = ch
        elif verbose:
            print(f"no mapping for {ch}, leave as it is")
        signal_headers.append(signal_header[0])
        signals.append(signal.squeeze())  # type: ignore[union-attr]

    return write_edf(new_file, signals, signal_headers, header, digital=True)


def _verify_polarity(
    edf_source: str,
    edf_target: str,
    inverted: Iterable[int],
    verbose: bool = False,
) -> None:
    """
    Check that `edf_target` holds the physical values of `edf_source` with
    the polarity of the channels in `inverted` flipped, and all other
    channels unchanged.

    Raises an AssertionError if that is not the case.

    Note that compare_edf() cannot be used for this: it compares absolute
    values, so it passes whether or not a channel was actually inverted.
    """
    orig, orig_sheads, _ = read_edf(edf_source, verbose=verbose)
    new, _, _ = read_edf(edf_target, verbose=verbose)
    inverted = set(inverted)
    for i, (s_old, s_new) in enumerate(zip(orig, new)):
        expected = -s_old if i in inverted else s_old
        shead = orig_sheads[i]
        # the physical values are stored in steps of one digital unit, so
        # half a step is a generous tolerance that still catches an error
        # of a whole unit
        step = abs(
            (shead["physical_max"] - shead["physical_min"]) / (shead["digital_max"] - shead["digital_min"])
        )
        if not np.allclose(s_new, expected, atol=step / 2, rtol=0):
            raise AssertionError(
                f"polarity of channel {i} ({shead['label']}) was not correctly inverted in {edf_target}"
            )


def change_polarity(
    edf_file: str,
    channels: list[str | int],
    new_file: str | None = None,
    verify: bool = True,
    verbose: bool = False,
) -> bool:
    """
    Change polarity of certain channels

    Parameters
    ----------
    edf_file : str
        from which file to change polarity.
    channels : list of int or list of str
        the indices or the labels of the channels to invert. Negative
        indices count from the end. Labels are matched case-insensitively.
    new_file : str, optional
        where to save the edf with inverted channels. If None, the input
        filename appended with '_inverted' is used. The default is None.
    verify : bool, optional
        whether to check that the new file holds the negated physical
        values of the selected channels. The default is True.
    verbose : str, optional
        print progress or not. The default is True.

    Returns
    -------
    bool
        True if success.

    """

    if new_file is None:
        file, ext = os.path.splitext(edf_file)
        new_file = f"{file}_inverted{ext}"
    assert edf_file != new_file, "For safety, target must not be source file."

    if isinstance(channels, (str, int)):
        channels = [channels]

    signals, signal_headers, header = read_edf(edf_file, digital=True, verbose=verbose)

    # channels can be given either as labels or as indices
    labels = [shead["label"].lower() for shead in signal_headers]
    to_invert = set()
    for ch in channels:
        if isinstance(ch, str):
            if ch.lower() not in labels:
                raise ValueError(f"channel {ch} is not in {edf_file} (contains {labels})")
            to_invert.add(labels.index(ch.lower()))
        else:
            idx = len(labels) + ch if ch < 0 else ch
            if not 0 <= idx < len(labels):
                raise IndexError(f"channel index {ch} is out of range, {edf_file} has {len(labels)} channels")
            to_invert.add(idx)

    for i in sorted(to_invert):
        if verbose:
            print(f"inverting {signal_headers[i]['label']}")
        shead = signal_headers[i]
        dmin, dmax = int(shead["digital_min"]), int(shead["digital_max"])
        # Inverting the polarity means negating the *physical* values.
        # Reflecting the digital samples within [dmin, dmax] and negating the
        # physical range does exactly that, with integer arithmetic and
        # without rounding, clipping or a change of the digital range.
        # Negating the digital samples alone (as this function used to do) is
        # off by dmin+dmax digital units, and cannot represent the result at
        # all for a physical range that does not straddle zero, e.g. 0...100.
        signals[i] = dmin + dmax - signals[i]
        shead["physical_min"], shead["physical_max"] = -shead["physical_max"], -shead["physical_min"]

    write_edf(new_file, signals, signal_headers, header, digital=True)
    if verify:
        _verify_polarity(edf_file, new_file, to_invert, verbose=verbose)
    return True
