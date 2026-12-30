# Copyright (c) 2019 - 2023 Simon Kern
# Copyright (c) 2015 - 2023 Holger Nahrstaedt
# Copyright (c) 2011, 2015, Chris Lee-Messer
# Copyright (c) 2016-2017 The pyedflib Developers
#                         <https://github.com/holgern/pyedflib>
# See LICENSE for license details.

import math
import numbers
import warnings
from collections.abc import Callable
from datetime import date, datetime
from fractions import Fraction
from functools import reduce
from types import TracebackType
from typing import Any

try:
    from typing import Self  # type: ignore[attr-defined]
except ImportError:
    from typing_extensions import Self

import numpy as np

from ._extensions._pyedflib import (
    FILETYPE_BDF,
    FILETYPE_BDFPLUS,
    FILETYPE_EDF,
    FILETYPE_EDFPLUS,
    blockwrite_digital_samples,
    blockwrite_digital_short_samples,
    blockwrite_physical_samples,
    close_file,
    open_file_writeonly,
    set_admincode,
    set_birthdate,
    set_datarecord_duration,
    set_digital_maximum,
    set_digital_minimum,
    set_equipment,
    set_label,
    set_number_of_annotation_signals,
    set_patient_additional,
    set_patientcode,
    set_patientname,
    set_physical_dimension,
    set_physical_maximum,
    set_physical_minimum,
    set_prefilter,
    set_recording_additional,
    set_samples_per_record,
    set_sex,
    set_startdatetime,
    set_starttime_subsecond,
    set_technician,
    set_transducer,
    write_annotation_latin1,
    write_annotation_utf8,
    write_digital_samples,
    write_digital_short_samples,
    write_errors,
    write_physical_samples,
)

__all__ = ["EdfWriter"]


def check_is_ascii(string: str) -> None:
    """according to the EDF+ specifications, only ASCII chars in ordeal
    range 32...126 are allowed, where 32 is space

    https://www.edfplus.info/specs/edfplus.html#header
    """
    if not all(ord(x) > 32 and ord(x) < 127 for x in string):
        warnings.warn(
            f'Invalid char: header entries should contain only ASCII characters and no spaces: "{string}"'
        )


def check_signal_header_correct(
    channels: list[dict[str, str | float | None]], i: int, file_type: int
) -> None:
    """
    helper function  to check if all entries in the channel dictionary are fine.

    Will give a warning if label, transducer, dimension, prefilter are too long.

    Will throw an exception if dmin, dmax, pmin, pmax are out of bounds or would
    be truncated in such a way as that signal values would be completely off.
    """
    # NOTE: `ch` is a list of dicts where each value can be a string, int or
    # float. This diversity, makes it hard to type hint the `ch` variable
    # because there is no way to specify that the value of a key is a string,
    # int or float. Thus, it will raise many type errors. To avoid this, we
    # are ignoring them using `# type: ignore` comments.
    ch = channels[i]
    label = ch["label"]

    if len(ch["label"]) > 16:  # type: ignore[arg-type]
        warnings.warn(
            'Label of channel {} is longer than 16 ASCII chars. The label will be truncated to "{}"'.format(
                i,
                ch["label"][:16],  # type: ignore[index]
            )
        )
    if len(ch["prefilter"]) > 80:  # type: ignore[arg-type]
        warnings.warn(
            "prefilter of channel {} is longer than 80 ASCII chars. "
            'The label will be truncated to "{}"'.format(i, ch["prefilter"][:80])  # type: ignore[index]
        )
    if len(ch["transducer"]) > 80:  # type: ignore[arg-type]
        warnings.warn(
            "transducer of channel {} is longer than 80 ASCII chars. "
            'The label will be truncated to "{}"'.format(i, ch["transducer"][:80])  # type: ignore[index]
        )
    if len(ch["dimension"]) > 80:  # type: ignore[arg-type]
        warnings.warn(
            "dimension of channel {} is longer than 8 ASCII chars. "
            'The label will be truncated to "{}"'.format(i, ch["dimension"][:8])  # type: ignore[index]
        )

    # these ones actually raise an exception
    dmin, dmax = (-8388608, 8388607) if file_type in (FILETYPE_BDFPLUS, FILETYPE_BDF) else (-32768, 32767)
    if ch["digital_min"] < dmin:  # type: ignore[operator]
        raise ValueError(
            "Digital minimum for channel {} ({}) is {}, but minimum allowed value is {}".format(
                i, label, ch["digital_min"], dmin
            )
        )
    if ch["digital_max"] > dmax:  # type: ignore[operator]
        raise ValueError(
            "Digital maximum for channel {} ({}) is {}, but maximum allowed value is {}".format(
                i, label, ch["digital_max"], dmax
            )
        )

    # if we truncate the physical min before the dot, we potentitally
    # have all the signals incorrect by an order of magnitude.
    if len(str(ch["physical_min"])) > 8 and ch["physical_min"] < -99999999:  # type: ignore[operator]
        raise ValueError(
            "Physical minimum for channel {} ({}) is {}, which has {} chars, "
            "however, EDF+ can only save 8 chars, critical precision loss is expected, "
            "please convert the signals to another dimension (eg uV to mV)".format(
                i, label, ch["physical_min"], len(str(ch["physical_min"]))
            )
        )
    if len(str(ch["physical_max"])) > 8 and ch["physical_max"] > 99999999:  # type: ignore[operator]
        raise ValueError(
            "Physical minimum for channel {} ({}) is {}, which has {} chars, "
            "however, EDF+ can only save 8 chars, critical precision loss is expected, "
            "please convert the signals to another dimension (eg uV to mV).".format(
                i, label, ch["physical_max"], len(str(ch["physical_max"]))
            )
        )
    # if we truncate the physical min behind the dot, we just lose precision,
    # in this case only a warning is enough
    if len(str(ch["physical_min"])) > 8:
        warnings.warn(
            "Physical minimum for channel {} ({}) is {}, which has {} chars, "
            "however, EDF+ can only save 8 chars, will be truncated to {}, "
            "some loss of precision is to be expected".format(
                i, label, ch["physical_min"], len(str(ch["physical_min"])), str(ch["physical_min"])[:8]
            )
        )
    if len(str(ch["physical_max"])) > 8:
        warnings.warn(
            "Physical maximum for channel {} ({}) is {}, which has {} chars, "
            "however, EDF+ can only save 8 chars, will be truncated to {}, "
            "some loss of precision is to be expected.".format(
                i, label, ch["physical_max"], len(str(ch["physical_max"])), str(ch["physical_max"])[:8]
            )
        )


def du(x: str | bytes) -> bytes:
    """encode string to unicode"""
    if isinstance(x, bytes):
        return x
    else:
        return x.encode("utf_8")


def _set(setter: Callable[..., int], handle: int, *args: Any) -> None:
    """
    Call one of the low-level edflib header setters and raise if it failed.

    edflib reports failure by returning a negative value. Discarding that
    value means a header field is silently not written at all, which is
    easy to miss: the file is created, it is valid, and it just does not
    contain what was asked for.

    By far the most common reason is calling a setter after the first data
    record has been written -- edflib refuses to change the header at that
    point (`if(hdrlist[handle]->datarecords) return -1;`).
    """
    if setter(handle, *args) < 0:
        raise OSError(
            f"{setter.__name__}{args!r} was rejected by the EDF library, the "
            "header field has not been written. Header fields must be set "
            "before the first data record is written."
        )


def sex2int(sex: int | str | None) -> int | None:
    if isinstance(sex, int) or sex is None:
        return sex
    elif sex.lower() in ("", "x", "xx", "xxx", "unknown", "?", "??"):
        return None
    elif sex.lower() in ("female", "woman", "f", "w"):
        return 0
    elif sex.lower() in ("male", "man", "m"):
        return 1
    else:
        raise ValueError(f"Unknown sex: '{sex}'")


def gender2int(gender: int | str | None) -> int | None:
    warnings.warn(
        "Function 'gender2int' is deprecated, use 'sex2int' instead.", DeprecationWarning, stacklevel=2
    )
    return sex2int(gender)


def _calculate_record_duration(freqs, max_str_len=8, max_val=60):
    """
    Finds a 'record duration' X in (0, max_val] such that for each freq in freqs:
      * freq * X is an integer (or freq is zero / already integer)
      * len(str(X).rstrip('0').rstrip('.')) <= max_str_len

    Returns:
        float: A suitable multiplier X.
    Raises:
        ValueError: if no suitable multiplier is found.
    """
    # Convert input to float just in case
    freqs = [float(f) for f in freqs]

    # Ignore frequencies that are 0.0 or already integral — these don't impose constraints
    nonint_freqs = []
    for f in freqs:
        if f == 0.0:
            continue
        # If nearly an integer, treat it as integer
        #   or do an exact check if you prefer: if f.is_integer():
        if abs(f - round(f)) < 1e-12:
            continue
        nonint_freqs.append(f)

    # If there's no non-integer frequency, X=1 is trivially fine
    if not nonint_freqs:
        return 1.0

    # Convert each frequency to a fraction with a bounded denominator
    frac_list = [Fraction(f).limit_denominator(10_000_000) for f in nonint_freqs]

    # Compute the LCM of all denominators
    def lcm(a, b):
        return abs(a * b) // math.gcd(a, b)

    denominators = [fr.denominator for fr in frac_list]
    L = reduce(lcm, denominators, 1)

    # For each freq_i = nᵢ / dᵢ, define Mᵢ = L / dᵢ
    # We want X = L / d for some d that divides EVERY (nᵢ × Mᵢ).
    numerators = [fr.numerator for fr in frac_list]
    Ms = [L // fr.denominator for fr in frac_list]

    # G = gcd of all (nᵢ × Mᵢ)
    gcd_val = 0
    for n, M in zip(numerators, Ms):
        gcd_val = math.gcd(gcd_val, n * M)

    # Edge case: if gcd_val == 0, just return 1.0 to avoid dividing by zero
    if gcd_val == 0:
        return 1.0

    # Enumerate all divisors of gcd_val in ascending order
    def all_divisors(num):
        divs = []
        i = 1
        while i * i <= num:
            if num % i == 0:
                divs.append(i)
                if i != num // i:
                    divs.append(num // i)
            i += 1
        return sorted(divs)

    divisors = all_divisors(gcd_val)

    # For each divisor d, form X = L / d and see if it's <= max_val and short enough
    for d in divisors:
        candidate = L / d
        if candidate <= max_val:
            # Build a short string
            c_str = f"{candidate:f}".rstrip("0").rstrip(".")
            if len(c_str) <= max_str_len:
                return float(candidate)

    raise ValueError(
        f"No suitable record_duration (≤ {max_val}) found with ≤ {max_str_len} ASCII chars "
        f"for frequencies: {freqs}"
    )


class ChannelDoesNotExist(Exception):
    def __init__(self, value: Any) -> None:
        self.parameter = value

    def __str__(self) -> str:
        return repr(self.parameter)


class WrongInputSize(Exception):
    def __init__(self, value: Any) -> None:
        self.parameter = value

    def __str__(self) -> str:
        return repr(self.parameter)


class EdfWriter:
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __enter__(self) -> Self:
        return self

    def __del__(self) -> None:
        self.close()

    def __init__(
        self,
        file_name: str,
        n_channels: int,
        file_type: int = FILETYPE_EDFPLUS,
        buffered: bool = False,
        pad_with: int | float | str = 0,
    ) -> None:
        """Initialises an EDF file at file_name.
        file_type is one of
            edflib.FILETYPE_EDFPLUS
            edflib.FILETYPE_BDFPLUS
        n_channels is the number of channels without the annotation channel

        If buffered is True, writeSamples() accepts blocks of arbitrary size
        (e.g. small chunks from a real-time acquisition loop): samples are
        buffered and a data record is only committed to file once a full
        record is available. The last, incomplete record is padded and
        written on close(). With the default buffered=False, every call to
        writeSamples() commits all passed data, padding the last record to
        full length.

        pad_with controls the value used to pad an incomplete last record:
        a number (default 0), or the string 'last' to repeat the last sample
        of each signal, which avoids a step discontinuity at the end of the
        recording. The value is interpreted in the same domain as the written
        samples, i.e. as a physical value when writeSamples() was called with
        digital=False, and as a digital value when digital=True; in the
        latter case pad_with must be an integer.

        channel_info should be a
        list of dicts, one for each channel in the data. Each dict needs
        these values:

            'label' : channel label (string, <= 16 characters, must be unique)
            'dimension' : physical dimension (e.g., mV) (string, <= 8 characters)
            'sample_frequency' : number of samples per record (int)
            'physical_max' : maximum physical value (float)
            'physical_min' : minimum physical value (float)
            'digital_max' : maximum digital value (int, -2**15 <= x < 2**15)
            'digital_min' : minimum digital value (int, -2**15 <= x < 2**15)
        """
        # validate before opening the file, so that a bad argument does not
        # leave a stray empty file behind
        if isinstance(pad_with, str):
            if pad_with != "last":
                raise ValueError(f"pad_with must be a number or 'last', got {pad_with!r}")
        elif isinstance(pad_with, bool) or not isinstance(pad_with, numbers.Number):
            raise TypeError(f"pad_with must be a number or 'last', got {pad_with!r}")

        self.path = file_name
        self.file_type = file_type
        self.patient_name = ""
        self.patient_code = ""
        self.technician = ""
        self.equipment = ""
        self.recording_additional = ""
        self.patient_additional = ""
        self.admincode = ""
        self.sex: int | None = None
        self.recording_start_time = datetime.now().replace(microsecond=0)

        self.birthdate: str | date = ""
        self.record_duration: float = 1  # length of one data record in seconds
        self.number_of_annotations = 1 if file_type in [FILETYPE_EDFPLUS, FILETYPE_BDFPLUS] else 0
        self.n_channels = n_channels
        self.buffered = buffered
        self.pad_with = pad_with
        self._buffered_digital: bool | None = None
        self.channels: list[dict[str, str | int | float | None]] = []
        self.sample_buffer: list[np.ndarray] = [np.array([]) for _ in range(n_channels)]
        # last sample handed to writeSamples() per channel, used by
        # pad_with='last' when a channel has no leftover samples of its own
        self._last_sample: list[int | float] = [0 for _ in range(n_channels)]
        for i in np.arange(self.n_channels):
            if self.file_type in (FILETYPE_BDFPLUS, FILETYPE_BDF):
                self.channels.append(
                    {
                        "label": f"ch{i}",
                        "dimension": "mV",
                        "sample_frequency": 100,
                        "physical_max": 1.0,
                        "physical_min": -1.0,
                        "digital_max": 8388607,
                        "digital_min": -8388608,
                        "prefilter": "",
                        "transducer": "",
                    }
                )
            elif self.file_type in (FILETYPE_EDFPLUS, FILETYPE_EDF):
                self.channels.append(
                    {
                        "label": f"ch{i}",
                        "dimension": "mV",
                        "sample_frequency": 100,
                        "physical_max": 1.0,
                        "physical_min": -1.0,
                        "digital_max": 32767,
                        "digital_min": -32768,
                        "prefilter": "",
                        "transducer": "",
                    }
                )
        self.handle = open_file_writeonly(self.path, self.file_type, self.n_channels)
        if self.handle < 0:
            raise OSError(write_errors[self.handle])
        self._enforce_record_duration = False
        # track how many datarecords and annotations have been written:
        # each datarecord can only store one annotation per annotation signal,
        # any excess annotations are silently discarded by the C library,
        # so we warn about it in close() (see issue #187)
        self._n_records_written = 0
        self._channel_write_pos = 0
        self._n_annotations_written = 0
        # whether the previous writeSamples() call left a padded, incomplete
        # data record behind (see the warning in writeSamples, issue #284)
        self._wrote_partial_record = False
        self._warned_partial_record = False

    def update_header(self) -> None:
        """
        Updates header to edffile struct

        Raises
        ------
        RuntimeError
            if the file already contains data records. edflib refuses any
            header change from that point on, so the new values would be
            silently discarded.
        """
        # edflib guards every header setter with
        # `if(hdrlist[handle]->datarecords) return -1;`, i.e. once the first
        # data record has been written the header is frozen. Discarding those
        # return values made every later header change a silent no-op, which
        # is how e.g. an anonymization could appear to succeed while leaving
        # the patient name in the file.
        if self._n_records_written > 0:
            raise RuntimeError(
                "The header can not be changed after the first data record "
                "has been written, the new values would be discarded "
                "silently. Set all header fields before writing samples."
            )

        # some checks that warn users if header fields exceed 80 chars
        patient_ident = (
            len(self.patient_code) + len(self.patient_name) + len(self.patient_additional) + 3 + 1 + 11
        )  # 3 spaces 1 sex 11 birthdate
        record_ident = (
            len(self.equipment)
            + len(self.technician)
            + len(self.admincode)
            + len(self.recording_additional)
            + len("Startdate")
            + 3
            + 11
        )  # 3 spaces 11 birthdate

        if patient_ident > 80:
            warnings.warn(
                "Patient code, name, sex and birthdate combined must not be larger than 80 chars. "
                f"Currently has len of {patient_ident}. See https://www.edfplus.info/specs/edfplus.html#additionalspecs"
            )
        if record_ident > 80:
            warnings.warn(
                "Equipment, technician, admincode and recording_additional combined must not be larger than 80 chars. "
                f"Currently has len of {record_ident}. See https://www.edfplus.info/specs/edfplus.html#additionalspecs"
            )

        # all data records (i.e. blocks of data of a channel) have one singular
        # length in seconds. If there are different sampling frequencies for
        # the channels, we need to find a common denominator so that all sample
        # frequencies can be represented accurately.
        # this can be overwritten by explicitly calling setDatarecordDuration

        for ch in self.channels:
            # raise exception, can be removed in later release
            if "sample_rate" in ch:
                raise FutureWarning("Use of `sample_rate` is deprecated, use `sample_frequency` instead")

        sample_freqs = [ch["sample_frequency"] for ch in self.channels]
        if not self._enforce_record_duration and not any(f is None for f in sample_freqs):
            assert all(isinstance(f, (float, int)) for f in sample_freqs), (
                f"{sample_freqs=} contains non int/float"
            )
            self.record_duration = _calculate_record_duration(sample_freqs)

        # every setter below reports failure by returning a negative value.
        # _set() raises on that instead of letting the header field go
        # silently unwritten, see _set() for details.
        _set(set_technician, self.handle, du(self.technician))
        _set(set_recording_additional, self.handle, du(self.recording_additional))
        _set(set_patientname, self.handle, du(self.patient_name))
        _set(set_patientcode, self.handle, du(self.patient_code))
        _set(set_patient_additional, self.handle, du(self.patient_additional))
        _set(set_equipment, self.handle, du(self.equipment))
        _set(set_admincode, self.handle, du(self.admincode))
        _set(set_sex, self.handle, sex2int(self.sex))

        _set(set_datarecord_duration, self.handle, self.record_duration)
        # edflib only accepts 1...64 annotation signals. For plain EDF/BDF
        # number_of_annotations is 0, and edflib already defaults those files
        # to no annotation signals at all, so the call is neither needed nor
        # valid there (it silently failed on every non-plus file before).
        if self.number_of_annotations > 0:
            _set(set_number_of_annotation_signals, self.handle, self.number_of_annotations)
        _set(
            set_startdatetime,
            self.handle,
            self.recording_start_time.year,
            self.recording_start_time.month,
            self.recording_start_time.day,
            self.recording_start_time.hour,
            self.recording_start_time.minute,
            self.recording_start_time.second,
        )
        # subseconds are noted in units of 100 nanoseconds, so we multiply by 10
        _set(set_starttime_subsecond, self.handle, self.recording_start_time.microsecond * 10)
        if isinstance(self.birthdate, str):
            if self.birthdate != "":
                birthday = datetime.strptime(self.birthdate, "%d %b %Y").date()
                _set(set_birthdate, self.handle, birthday.year, birthday.month, birthday.day)
        else:
            _set(set_birthdate, self.handle, self.birthdate.year, self.birthdate.month, self.birthdate.day)

        for i in np.arange(self.n_channels):
            check_signal_header_correct(self.channels, i, self.file_type)
            # update_header() also runs while the writer is only partially
            # configured, e.g. when setDatarecordDuration() is called before
            # the signal headers, which can make this value transiently 0.
            # edflib requires >= 1, so skip it: a later update_header() writes
            # the final value, and edflib validates it when the first record
            # is written.
            smp_per_record = self.get_smp_per_record(i)
            if smp_per_record >= 1:
                _set(set_samples_per_record, self.handle, i, smp_per_record)
            _set(set_physical_maximum, self.handle, i, self.channels[i]["physical_max"])
            _set(set_physical_minimum, self.handle, i, self.channels[i]["physical_min"])
            _set(set_digital_maximum, self.handle, i, self.channels[i]["digital_max"])
            _set(set_digital_minimum, self.handle, i, self.channels[i]["digital_min"])
            _set(set_label, self.handle, i, du(self.channels[i]["label"]))
            _set(set_physical_dimension, self.handle, i, du(self.channels[i]["dimension"]))
            _set(set_transducer, self.handle, i, du(self.channels[i]["transducer"]))
            _set(set_prefilter, self.handle, i, du(self.channels[i]["prefilter"]))

    def setHeader(self, fileHeader: dict[str, str | float | int | None]) -> None:
        """
        Sets the file header
        """
        self.technician = fileHeader["technician"]  # type: ignore[assignment]
        self.recording_additional = fileHeader["recording_additional"]  # type: ignore[assignment]
        self.patient_name = fileHeader["patientname"]  # type: ignore[assignment]
        self.patient_additional = fileHeader["patient_additional"]  # type: ignore[assignment]
        self.patient_code = fileHeader["patientcode"]  # type: ignore[assignment]
        self.equipment = fileHeader["equipment"]  # type: ignore[assignment]
        self.admincode = fileHeader["admincode"]  # type: ignore[assignment]
        self.sex = fileHeader["sex"]  # type: ignore[assignment]
        self.recording_start_time = fileHeader["startdate"]  # type: ignore[assignment]
        self.birthdate = fileHeader["birthdate"]  # type: ignore[assignment]
        self.update_header()

    def setSignalHeader(self, edfsignal: int, channel_info: dict[str, str | int | float | None]) -> None:
        """
        Sets the parameter for signal edfsignal.

        channel_info should be a dict with
        these values:

            'label' : channel label (string, <= 16 characters, must be unique)
            'dimension' : physical dimension (e.g., mV) (string, <= 8 characters)
            'sample_frequency' : number of samples per record (int)
            'physical_max' : maximum physical value (float)
            'physical_min' : minimum physical value (float)
            'digital_max' : maximum digital value (int, -2**15 <= x < 2**15)
            'digital_min' : minimum digital value (int, -2**15 <= x < 2**15)
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal].update(channel_info)
        self.update_header()

    def setSignalHeaders(self, signalHeaders: list[dict[str, str | int | float | None]]) -> None:
        """
        Sets the parameter for all signals

        Parameters
        ----------
        signalHeaders : array_like
            containing dict with
                'label' : str
                          channel label (string, <= 16 characters, must be unique)
                'dimension' : str
                          physical dimension (e.g., mV) (string, <= 8 characters)
                'sample_frequency' : int
                          number of samples per record
                'physical_max' : float
                          maximum physical value
                'physical_min' : float
                         minimum physical value
                'digital_max' : int
                         maximum digital value (-2**15 <= x < 2**15)
                'digital_min' : int
                         minimum digital value (-2**15 <= x < 2**15)
        """
        for edfsignal in np.arange(self.n_channels):
            self.channels[edfsignal].update(signalHeaders[edfsignal])
        self.update_header()

    def setTechnician(self, technician: str) -> None:
        """
        Sets the technicians name to `technician`.

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        check_is_ascii(technician)
        self.technician = technician
        self.update_header()

    def setRecordingAdditional(self, recording_additional: str) -> None:
        """
        Sets the additional recordinginfo

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        check_is_ascii(recording_additional)
        self.recording_additional = recording_additional
        self.update_header()

    def setPatientName(self, patient_name: str) -> None:
        """
        Sets the patientname to `patient_name`.

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        check_is_ascii(patient_name)
        self.patient_name = patient_name
        self.update_header()

    def setPatientCode(self, patient_code: str) -> None:
        """
        Sets the patientcode to `patient_code`.

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        check_is_ascii(patient_code)
        self.patient_code = patient_code
        self.update_header()

    def setPatientAdditional(self, patient_additional: str) -> None:
        """
        Sets the additional patientinfo to `patient_additional`.

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        check_is_ascii(patient_additional)
        self.patient_additional = patient_additional
        self.update_header()

    def setEquipment(self, equipment: str) -> None:
        """
        Sets the name of the param equipment used during the acquisition.
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.

        Parameters
        ----------
        equipment : str
            Describes the measurement equpipment

        """
        check_is_ascii(equipment)
        self.equipment = equipment
        self.update_header()

    def setAdmincode(self, admincode: str) -> None:
        """
        Sets the admincode.

        This function is optional and can be called only after opening a file in writemode and before the first sample write action.

        Parameters
        ----------
        admincode : str
            admincode which is written into the header

        """
        check_is_ascii(admincode)
        self.admincode = admincode
        self.update_header()

    def setSex(self, sex: int) -> None:
        """
        Sets the sex. Due to the edf specifications, only binary assignment is possible.
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.

        Parameters
        ----------
        sex : int
            1 is male, 0 is female
        """
        self.sex = sex2int(sex)
        self.update_header()

    def setGender(self, gender: int | str | None) -> None:
        warnings.warn(
            "Function 'setGender' is deprecated, use 'setSex' instead.", DeprecationWarning, stacklevel=2
        )
        self.sex = sex2int(gender)
        self.update_header()

    def setDatarecordDuration(self, record_duration: float | int) -> None:
        """
        Sets the datarecord duration. The default value is 1 second.
        The datarecord duration must be in the range 0.000001 to 60 seconds.
        Durations below 10 milliseconds are stored with a resolution of
        1 microsecond, so they must be an integer multiple of 0.000001.
        Usually, the datarecord duration is calculated automatically to
        ensure that all sample frequencies are representable, nevertheless,
        you can overwrite the datarecord duration manually. This can, however,
        lead to unexpected side-effects in the sample frequency calculations.

        Returns 0 on success, otherwise -1.

        Parameters
        ----------
        record_duration : float
            Sets the datarecord duration in units of seconds

        Notes
        -----
        This function is NOT REQUIRED but can be called after opening a file
        in writemode and before the first sample write action. This function
        can be used when you want to use a samplefrequency which is not an
        integer. For example, if you want to use a sample frequency of 0.5 Hz, set
        the samplefrequency to 5 Hz and the datarecord duration to 10 seconds.
        Do not use this function, except when absolutely necessary!
        """
        warnings.warn(
            "Forcing a specific record_duration might alter calculated sample_frequencies when reading the file"
        )
        self._enforce_record_duration = True
        if 1e-6 > record_duration or record_duration > 60:
            raise ValueError("record_duration must be between 0.000001 and 60 seconds")
        if record_duration < 0.01 and abs(record_duration * 1e6 - round(record_duration * 1e6)) > 1e-6:
            raise ValueError("record_durations below 10 ms must be an integer multiple of 1 microsecond")
        self.record_duration = record_duration
        self.update_header()

    def set_number_of_annotation_signals(self, number_of_annotations: int) -> None:
        """
        Sets the number of annotation signals. The default value is 1
        This function is optional and can be called only after opening a file in writemode
        and before the first sample write action
        Normally you don't need to change the default value. Each datarecord
        can store one annotation per annotation signal, i.e. the total number
        of annotations the file can hold is
        `number_of_annotations * number_of_datarecords`. Use this function to
        increase the storage space for annotations.
        Minimum is 1, maximum is 64

        Parameters
        ----------
        number_of_annotations : integer
            Sets the number of annotation signals
        """
        if not 1 <= int(number_of_annotations) <= 64:
            warnings.warn(
                f"number_of_annotations must be between 1 and 64, "
                f"{number_of_annotations} will be clipped to that range."
            )
        number_of_annotations = max((min((int(number_of_annotations), 64)), 1))
        self.number_of_annotations = number_of_annotations
        self.update_header()

    def setStartdatetime(self, recording_start_time: datetime | str) -> None:
        """
        Sets the recording start Time

        Parameters
        ----------
        recording_start_time: datetime object
            Sets the recording start Time
        """
        if not isinstance(recording_start_time, datetime):
            recording_start_time = datetime.strptime(recording_start_time, "%d %b %Y %H:%M:%S")
        self.recording_start_time = recording_start_time
        self.update_header()

    def setBirthdate(self, birthdate: str | date) -> None:
        """
        Sets the birthdate.

        Parameters
        ----------
        birthdate: date object from datetime

        Examples
        --------
        >>> import pyedflib
        >>> from datetime import datetime, date
        >>> f = pyedflib.EdfWriter('test.bdf', 1, file_type=pyedflib.FILETYPE_BDFPLUS)
        >>> f.setBirthdate(date(1951, 8, 2))
        >>> f.close()

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        if isinstance(birthdate, str):
            birthdate = datetime.strptime(birthdate, "%d.%m.%Y")
        self.birthdate = birthdate
        self.update_header()

    def setSamplefrequency(self, edfsignal: int, samplefrequency: int | float) -> None:
        """
        Sets the samplefrequency of signal edfsignal.

        Parameters
        ----------
        edfsignal: index number of signal
        samplefrequency: int or float stating the sampling frequency in Hz.
                        internally, EDF stores the sampling frequency by
                        setting the smp_per_record and the record_duration.
                        That means, the sampling frequency is not stored
                        explicitly.

        Notes
        -----
        This function is required for every signal and can be called only after
        opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)

        self.channels[edfsignal]["sample_frequency"] = samplefrequency
        self.update_header()

    def setPhysicalMaximum(self, edfsignal: int, physical_maximum: int | float) -> None:
        """
        Sets the physical_maximum of signal edfsignal.

        Parameters
        ----------
        edfsignal: int
            signal number
        physical_maximum: float
            Sets the physical maximum

        Notes
        -----
        This function is required for every signal and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["physical_max"] = physical_maximum
        self.update_header()

    def setPhysicalMinimum(self, edfsignal: int, physical_minimum: int | float) -> None:
        """
        Sets the physical_minimum of signal edfsignal.

        Parameters
        ----------
        edfsignal: int
            signal number
        physical_minimum: float
            Sets the physical minimum

        Notes
        -----
        This function is required for every signal and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["physical_min"] = physical_minimum
        self.update_header()

    def setDigitalMaximum(self, edfsignal: int, digital_maximum: int) -> None:
        """
        Sets the maximum digital value of signal edfsignal.
        Usually, the value 32767 is used for EDF+ and 8388607 for BDF+.

        Parameters
        ----------
        edfsignal : int
            signal number
        digital_maximum : int
            Sets the maximum digital value

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["digital_max"] = digital_maximum
        self.update_header()

    def setDigitalMinimum(self, edfsignal: int, digital_minimum: int) -> None:
        """
        Sets the minimum digital value of signal edfsignal.
        Usually, the value -32768 is used for EDF+ and -8388608 for BDF+. Usually this will be (-(digital_maximum + 1)).

        Parameters
        ----------
        edfsignal : int
            signal number
        digital_minimum : int
            Sets the minimum digital value

        Notes
        -----
        This function is optional and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["digital_min"] = digital_minimum
        self.update_header()

    def setLabel(self, edfsignal: int, label: str) -> None:
        """
        Sets the label (name) of signal edfsignal ("FP1", "SaO2", etc.).

        Parameters
        ----------
        edfsignal : int
            signal number on which the label should be changed
        label : str
            signal label

        Notes
        -----
        This function is recommended for every signal and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["label"] = label
        self.update_header()

    def setPhysicalDimension(self, edfsignal: int, physical_dimension: str) -> None:
        """
        Sets the physical dimension of signal edfsignal ("uV", "BPM", "mA", "Degr.", etc.)

        :param edfsignal: int
        :param physical_dimension: str

        Notes
        -----
        This function is recommended for every signal and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["dimension"] = physical_dimension
        self.update_header()

    def setTransducer(self, edfsignal: int, transducer: str) -> None:
        """
        Sets the transducer of signal edfsignal

        :param edfsignal: int
        :param transducer: str

        Notes
        -----
        This function is optional for every signal and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["transducer"] = transducer  # type: ignore[assignment]
        self.update_header()

    def setPrefilter(self, edfsignal: int, prefilter: str) -> None:
        """
        Sets the prefilter of signal edfsignal ("HP:0.1Hz", "LP:75Hz N:50Hz", etc.)

        :param edfsignal: int
        :param prefilter: str

        Notes
        -----
        This function is optional for every signal and can be called only after opening a file in writemode and before the first sample write action.
        """
        if edfsignal < 0 or edfsignal > self.n_channels:
            raise ChannelDoesNotExist(edfsignal)
        self.channels[edfsignal]["prefilter"] = prefilter  # type: ignore[assignment]
        self.update_header()

    def writePhysicalSamples(self, data: np.ndarray) -> int:
        """
        Writes n physical samples (uV, mA, Ohm) belonging to one signal where n
        is the samplefrequency of the signal.

        data_vec belonging to one signal. The size must be the samplefrequency of the signal.

        Notes
        -----
        Writes n physical samples (uV, mA, Ohm) from data_vec belonging to one signal where n
        is the samplefrequency of the signal. The physical samples will be converted to digital
        samples using the values of physical maximum, physical minimum, digital maximum and digital
        minimum. The number of samples written is equal to the samplefrequency of the signal.
        Call this function for every signal in the file. The order is important! When there are 4
        signals in the file, the order of calling this function must be: signal 0, signal 1, signal 2,
        signal 3, signal 0, signal 1, signal 2, etc.

        Samples outside ``[physical_min, physical_max]`` are silently clipped by EDFlib
        (and very large or non-finite values may overflow to an integer bound).

        All parameters must be already written into the bdf/edf-file.
        """
        return self._count_record(write_physical_samples(self.handle, data))

    def writeDigitalSamples(self, data: np.ndarray) -> int:
        return self._count_record(write_digital_samples(self.handle, data))

    def writeDigitalShortSamples(self, data: np.ndarray) -> int:
        return self._count_record(write_digital_short_samples(self.handle, data))

    def blockWritePhysicalSamples(self, data: np.ndarray) -> int:
        """
        Writes physical samples (uV, mA, Ohm)
        must be filled with samples from all signals
        where each signal has n samples which is the samplefrequency of the signal.

        data_vec belonging to one signal. The size must be the samplefrequency of the signal.

        Notes
        -----
        buf must be filled with samples from all signals, starting with signal 0, 1, 2, etc.
        one block equals one second
        The physical samples will be converted to digital samples using the
        values of physical maximum, physical minimum, digital maximum and digital minimum
        The number of samples written is equal to the sum of the samplefrequencies of all signals
        Size of buf should be equal to or bigger than sizeof(double) multiplied by the sum of the samplefrequencies of all signals
        Returns 0 on success, otherwise -1

        Samples outside ``[physical_min, physical_max]`` are silently clipped by EDFlib
        (and very large or non-finite values may overflow to an integer bound).

        All parameters must be already written into the bdf/edf-file.
        """
        return self._count_record(blockwrite_physical_samples(self.handle, data), block=True)

    def blockWriteDigitalSamples(self, data: np.ndarray) -> int:
        return self._count_record(blockwrite_digital_samples(self.handle, data), block=True)

    def blockWriteDigitalShortSamples(self, data: np.ndarray) -> int:
        return self._count_record(blockwrite_digital_short_samples(self.handle, data), block=True)

    def _count_record(self, write_result: int, block: bool = False) -> int:
        """keep track of the number of datarecords written, which determines
        how many annotations the file can hold (see close())"""
        if write_result >= 0:
            if block:
                self._n_records_written += 1
            else:
                self._channel_write_pos += 1
                if self._channel_write_pos == self.n_channels:
                    self._channel_write_pos = 0
                    self._n_records_written += 1
        return write_result

    def _get_pad_value(self, i: int, digital: bool) -> int | float:
        """
        Returns the value used to pad channel ``i`` to a full data record.

        For ``pad_with='last'`` this is the channel's most recently written
        sample; otherwise it is the configured ``pad_with`` value, which is
        warned about (and later clipped by edflib) if it falls outside the
        channel's physical/digital range.
        """
        if self.pad_with == "last":
            return self._last_sample[i]
        pad_value = self.pad_with
        lim = ("digital_min", "digital_max") if digital else ("physical_min", "physical_max")
        low, high = self.channels[i][lim[0]], self.channels[i][lim[1]]
        if not low <= pad_value <= high:  # type: ignore[operator]
            warnings.warn(
                f"pad_with={pad_value} is outside the range of "
                f"channel {i} ({low}...{high}) and will be clipped"
            )
        return pad_value  # type: ignore[return-value]

    def writeSamples(self, data_list: list[np.ndarray] | np.ndarray, digital: bool = False) -> None:
        """
        Writes physical samples (uV, mA, Ohm) from data belonging to all signals
        The physical samples will be converted to digital samples using the values
        of physical maximum, physical minimum, digital maximum and digital minimum.
        if the samplefrequency of all signals are equal, then the data could be
        saved into a matrix with the size (N,signals) If the samplefrequency
        is different, then sample_freq is a vector containing all the different
        samplefrequencys. The data is saved as list. Each list entry contains
        a vector with the data of one signal.

        If digital is True, digital signals (as directly from the ADC) will be expected.
        (e.g. int16 from 0 to 2048)

        When digital is False, raises ValueError before writing if any sample is
        non-finite (NaN or inf) or falls outside ``[physical_min, physical_max]``
        by more than one digital step.

        If the writer was created with buffered=True, data blocks of arbitrary
        size are accepted: samples are buffered internally and only complete
        data records are committed to file. The remainder is written (padded
        according to `pad_with`) when close() is called.

        All parameters must be already written into the bdf/edf-file.
        """
        if (len(data_list)) == 0:
            raise WrongInputSize("Data list is empty")
        if len(data_list) != len(self.channels):
            raise WrongInputSize(
                f"Number of channels ({len(self.channels)}) \
             unequal to length of data ({len(data_list)})"
            )

        if not all(s.flags.c_contiguous for s in data_list):
            warnings.warn(
                "Some signals are not C-contiguous. Will automatically "
                "transfer to C order for compatibility with edflib."
            )
            # Channels with different sample frequencies can have different lengths.
            data_list = [np.ascontiguousarray(s) for s in data_list]

        if digital and any(not np.issubdtype(a.dtype, np.integer) for a in data_list):
            raise TypeError("Digital = True requires all signals in int")

        if (
            digital
            and not isinstance(self.pad_with, str)
            and not isinstance(self.pad_with, (int, np.integer))
        ):
            raise TypeError(f"Digital = True requires an integer pad_with, got {self.pad_with!r}")

        # Check that all channels have valid physical/digital limits before
        # updating writer state or writing anything to disk.
        for chan in self.channels:
            assert chan["physical_min"] != chan["physical_max"], (
                "In chan {} physical_min {} should be different from physical_max {}".format(
                    chan["label"], chan["physical_min"], chan["physical_max"]
                )
            )
            # edflib only checks this for EDF+/BDF+. In plain EDF/BDF files, all
            # samples would silently be overwritten with a constant value.
            if chan["digital_min"] >= chan["digital_max"]:  # type: ignore[operator]
                raise ValueError(
                    "In chan {} digital_min {} must be smaller than digital_max {}".format(
                        chan["label"], chan["digital_min"], chan["digital_max"]
                    )
                )

        if self.buffered and self._buffered_digital is not None and self._buffered_digital != digital:
            raise TypeError(
                "Cannot mix digital and physical samples in "
                "buffered mode (previous calls used digital="
                f"{self._buffered_digital})"
            )

        # Reject non-finite or out-of-range physical samples before edflib
        # silently clips or overflows them to int (gh-359). Allow one digital
        # step for floating-point rounding on round-tripped EDF data.
        if not digital:
            for chan, data in zip(self.channels, data_list):
                if len(data) == 0:
                    continue
                if not np.all(np.isfinite(data)):
                    raise ValueError(
                        f"In chan {chan['label']} samples contain non-finite values (NaN or inf)"
                    )
                pmin = float(chan["physical_min"])  # type: ignore[arg-type]
                pmax = float(chan["physical_max"])  # type: ignore[arg-type]
                dmin = int(chan["digital_min"])  # type: ignore[arg-type]
                dmax = int(chan["digital_max"])  # type: ignore[arg-type]
                low, high = (pmin, pmax) if pmin < pmax else (pmax, pmin)
                step = (high - low) / (dmax - dmin)
                sig_min = float(np.min(data))
                sig_max = float(np.max(data))
                if sig_min < low - step or sig_max > high + step:
                    raise ValueError(
                        f"In chan {chan['label']} sample range [{sig_min}, {sig_max}] "
                        f"is outside physical range [{low}, {high}]"
                    )

        # remember the most recent sample of each channel for pad_with='last'
        for i, channel in enumerate(data_list):
            if len(channel) > 0:
                self._last_sample[i] = channel[-1]

        # one incomplete record is fine, it is simply padded at the end of the
        # recording. Writing further samples after one, however, means that the
        # padding ends up in the middle of the signal (see issue #284)
        if self._wrote_partial_record and not self._warned_partial_record:
            self._warned_partial_record = True
            warnings.warn(
                "The previous writeSamples() call did not fill a complete data "
                "record and was padded to the full record length. Writing more "
                "samples now places that padding in the middle of the signal and "
                "inflates the file duration. Create the EdfWriter with "
                "buffered=True to buffer incomplete records across calls instead."
            )

        if self.buffered:
            if self._buffered_digital is None:
                self._buffered_digital = digital
            # prepend samples left over from previous writeSamples() calls
            if any(len(buf) > 0 for buf in self.sample_buffer):
                data_list = [
                    np.concatenate([buf, data]) if len(buf) > 0 else data
                    for buf, data in zip(self.sample_buffer, data_list)
                ]

        ind = [0 for i in np.arange(len(data_list))]
        notAtEnd = True

        sampleLength = 0
        smp_per_record = np.zeros(len(data_list), dtype=np.int32)
        for i in np.arange(len(data_list)):
            smp_per_record[i] = self.get_smp_per_record(i)

            if np.size(data_list[i]) < ind[i] + smp_per_record[i]:
                notAtEnd = False
            sampleLength += smp_per_record[i]

        dataRecord = np.array([], dtype=np.int32 if digital else None)

        while notAtEnd:
            del dataRecord
            dataRecord = np.array([], dtype=np.int32 if digital else None)
            for i in np.arange(len(data_list)):
                dataRecord = np.append(
                    dataRecord, data_list[i][int(ind[i]) : int(ind[i] + smp_per_record[i])]
                )
                ind[i] += smp_per_record[i]
            if digital:
                success = self.blockWriteDigitalSamples(dataRecord)
            else:
                success = self.blockWritePhysicalSamples(dataRecord)

            if success < 0:
                raise OSError(f"Unknown error while calling blockWriteSamples: {success}")

            for i in np.arange(len(data_list)):
                if np.size(data_list[i]) < ind[i] + smp_per_record[i]:
                    notAtEnd = False

        if self.buffered:
            # keep the incomplete remainder for the next call; it is written
            # out (padded according to pad_with) on close()
            self.sample_buffer = [
                np.ascontiguousarray(data_list[i][int(ind[i]) :]) for i in range(len(data_list))
            ]
            return

        wrote_partial_record = False
        for i in np.arange(len(data_list)):
            lastSampleInd = int(np.max(data_list[i].shape) - ind[i])
            lastSampleInd = int(np.min((lastSampleInd, smp_per_record[i])))
            if lastSampleInd > 0:
                # a full record needs no padding, fewer samples than that do
                if lastSampleInd < smp_per_record[i]:
                    wrote_partial_record = True
                pad_value = self._get_pad_value(i, digital)
                lastSamples = np.full(smp_per_record[i], pad_value, dtype=np.int32 if digital else np.float64)
                lastSamples[:lastSampleInd] = data_list[i][-lastSampleInd:]
                if digital:
                    success = self.writeDigitalSamples(lastSamples)
                else:
                    success = self.writePhysicalSamples(lastSamples)

                if success < 0:
                    raise OSError(f"Unknown error while calling writeSamples: {success}")

        self._wrote_partial_record = wrote_partial_record

    def writeAnnotation(
        self,
        onset_in_seconds: int | float,
        duration_in_seconds: int | float,
        description: str,
        str_format: str = "utf_8",
    ) -> int:
        """
        Writes an annotation/event to the file
        """
        if self.file_type in [FILETYPE_EDF, FILETYPE_BDF]:
            raise TypeError("Trying to write annotation to EDF/BDF, must use EDF+/BDF+")

        if isinstance(duration_in_seconds, bytes):
            duration_in_seconds = float(duration_in_seconds)

        if str_format == "utf_8":
            if duration_in_seconds >= 0:
                res = write_annotation_utf8(
                    self.handle,
                    np.round(onset_in_seconds * 10000).astype(np.int64),
                    np.round(duration_in_seconds * 10000).astype(int),
                    du(description),
                )
            else:
                res = write_annotation_utf8(
                    self.handle, np.round(onset_in_seconds * 10000).astype(np.int64), -1, du(description)
                )
        elif duration_in_seconds >= 0:
            # FIX: description must be bytes. string will fail in u function
            res = write_annotation_latin1(
                self.handle,
                np.round(onset_in_seconds * 10000).astype(np.int64),
                np.round(duration_in_seconds * 10000).astype(int),
                description.encode("latin1"),
            )
        else:
            # FIX: description must be bytes. string will fail in u function
            res = write_annotation_latin1(
                self.handle,
                np.round(onset_in_seconds * 10000).astype(np.int64),
                -1,
                description.encode("latin1"),
            )
        if res >= 0:
            self._n_annotations_written += 1
        return res

    def close(self) -> None:
        """
        Closes the file.

        If the writer was created with buffered=True, any samples still held
        in the buffer are written as a final data record, padded according to
        the `pad_with` parameter.
        """
        # __init__ may have raised before the file was opened, in which case
        # __del__ still calls close() on a partially constructed object
        if getattr(self, "handle", -1) < 0:
            return

        if self.buffered:
            self._flush_sample_buffer()

        # each datarecord can store at most one annotation per annotation
        # signal. Annotations exceeding this capacity are silently discarded
        # by the C library when the file is closed, so warn about it here.
        capacity = self._n_records_written * self.number_of_annotations
        if self._n_records_written > 0 and self._n_annotations_written > capacity:
            n_lost = self._n_annotations_written - capacity
            if self.number_of_annotations < 64:
                advice = (
                    "Increase the number of annotation signals with "
                    "set_number_of_annotation_signals() before writing "
                    "any samples."
                )
            else:
                advice = (
                    "The maximum of 64 annotation signals is already "
                    "used, use a shorter record_duration to increase "
                    "the number of datarecords."
                )
            warnings.warn(
                f"File can only store {capacity} annotations "
                f"({self._n_records_written} datarecords x "
                f"{self.number_of_annotations} annotation signals), but "
                f"{self._n_annotations_written} were written. The last "
                f"{n_lost} annotation(s) will be lost. {advice}"
            )
        close_file(self.handle)
        self.handle = -1

    def _flush_sample_buffer(self) -> None:
        """
        Writes buffered leftover samples (buffered=True) as one final data
        record, padded to full record length according to `pad_with`.
        """
        if all(len(buf) == 0 for buf in self.sample_buffer):
            return
        digital = bool(self._buffered_digital)
        dtype = np.int32 if digital else np.float64
        for i in range(len(self.sample_buffer)):
            smp_per_record = self.get_smp_per_record(i)
            buf = self.sample_buffer[i][:smp_per_record]
            # for pad_with='last' the last sample of this channel may already
            # have been written to file, so it is not necessarily still in
            # sample_buffer; _get_pad_value reads it from self._last_sample
            pad_value = self._get_pad_value(i, digital)
            lastSamples = np.full(smp_per_record, pad_value, dtype=dtype)
            lastSamples[: len(buf)] = buf
            if digital:
                success = self.writeDigitalSamples(lastSamples)
            else:
                success = self.writePhysicalSamples(lastSamples)

            if success < 0:
                raise OSError(f"Unknown error while calling writeSamples: {success}")
        self.sample_buffer = [np.array([]) for _ in range(self.n_channels)]

    def get_smp_per_record(self, ch_idx: int) -> int:
        """
        gets the calculated number of samples that need to be fit into one
        record (i.e. window/block of data) with the given record duration.
        """
        fs = self.channels[ch_idx]["sample_frequency"]

        record_duration = self.record_duration
        smp_per_record = fs * record_duration  # type: ignore[operator]

        if not np.isclose(np.round(smp_per_record), np.round(smp_per_record, 6)):
            warnings.warn(
                f"Sample frequency {fs} can not be represented accurately. \n"
                f"smp_per_record={smp_per_record}, record_duration={record_duration} seconds,"
                f"calculated sample_frequency will be {np.round(smp_per_record) / record_duration}"
            )
        return int(np.round(smp_per_record))
