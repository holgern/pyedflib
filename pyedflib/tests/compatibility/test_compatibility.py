"""
Check that files can be exchanged between pyedflib and other Python EDF/BDF packages.

Each test either writes a file with pyedflib and reads it with another package, or the
other way round. The other packages are not tested against each other.

These tests are not part of the normal test suite. Run them with:

    pip install -e . --group compatibility
    python -m pytest pyedflib/tests/compatibility

Every package runs every test in every format, also if it does not support a feature. So
failures are expected, they show what does not work with which package. A failure is not
necessarily a bug in pyedflib.

Tested packages: edfio, mne (writes via edfio), EDFlib-Python, wfdb and edfplus. edfplus can
not write files at all, so it is only tested as a reader. It needs Python 3.14 or newer. neo
is missing on purpose, as it uses pyedflib to read EDF files.

To add a package, write a `read_<package>` and/or `write_<package>` function and add it to
READERS and WRITERS. The packages are imported inside of these functions, such that
a package that is broken or not installed only fails its own tests.
"""

import os
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone

import numpy as np
import pytest

import pyedflib

FILE_TYPES = {
    "edf": pyedflib.FILETYPE_EDF,
    "edf+": pyedflib.FILETYPE_EDFPLUS,
    "bdf": pyedflib.FILETYPE_BDF,
    "bdf+": pyedflib.FILETYPE_BDFPLUS,
}
PHYS_MIN, PHYS_MAX = -500, 500
DURATION = 20  # seconds, wfdb writes data records of 10 seconds


@dataclass
class Recording:
    """Content of a file, in the same form for all packages.

    Fields that a package does not support are empty or None.
    """

    signals: list  # physical values in uV
    labels: list
    sample_frequencies: list
    startdate: datetime
    header: dict = field(default_factory=dict)
    # (onset, duration, text), the duration is 0 if there is none. That is -1 in pyedflib and
    # EDFlib-Python and None in edfio, while mne and wfdb do not distinguish it from 0
    annotations: list = field(default_factory=list)
    digital: list | None = None
    file_type: int | None = None  # only set by read_pyedflib


def is_bdf(fmt):
    return fmt.startswith("bdf")


def digital_range(fmt):
    return (-(2**23), 2**23 - 1) if is_bdf(fmt) else (-(2**15), 2**15 - 1)


def make_path(tmp_path, fmt):
    return str(tmp_path / f"test_file.{fmt.rstrip('+')}")


def make_recording(sample_frequencies=(256, 256, 256), **kwargs):
    rng = np.random.default_rng(42)
    signals = []
    for i, fs in enumerate(sample_frequencies):
        t = np.arange(int(DURATION * fs)) / fs
        signals.append(300 * np.sin(2 * np.pi * (i + 1) * t / DURATION) + rng.uniform(-100, 100, len(t)))
    recording = Recording(
        signals=signals,
        labels=[f"EEG {i}" for i in range(len(signals))],
        sample_frequencies=list(sample_frequencies),
        startdate=datetime(2020, 2, 29, 13, 14, 15),
    )
    return replace(recording, **kwargs)


def make_digital_recording(fmt):
    """Random samples that include the limits of the digital range"""
    dmin, dmax = digital_range(fmt)
    recording = make_recording()
    rng = np.random.default_rng(42)
    recording.digital = [
        rng.integers(dmin, dmax, len(s), dtype=np.int32, endpoint=True) for s in recording.signals
    ]
    for signal in recording.digital:
        signal[:7] = [dmin, dmin + 1, -1, 0, 1, dmax - 1, dmax]
    return recording


# ---------------------------------------------------------------------------------------
# pyedflib
# ---------------------------------------------------------------------------------------


def write_pyedflib(path, recording, fmt):
    dmin, dmax = digital_range(fmt)
    signal_headers = [
        {
            "label": label,
            "dimension": "uV",
            "sample_frequency": fs,
            "physical_min": PHYS_MIN,
            "physical_max": PHYS_MAX,
            "digital_min": dmin,
            "digital_max": dmax,
            "prefilter": "HP:0.1Hz",
            "transducer": "AgAgCl electrode",
        }
        for label, fs in zip(recording.labels, recording.sample_frequencies)
    ]
    with pyedflib.EdfWriter(path, len(signal_headers), file_type=FILE_TYPES[fmt]) as f:
        f.setSignalHeaders(signal_headers)
        f.setHeader(
            {**pyedflib.highlevel.make_header(), **recording.header, "startdate": recording.startdate}
        )
        if len(recording.annotations) > DURATION:  # each data record can store one per annotation signal
            f.set_number_of_annotation_signals(len(recording.annotations) // DURATION + 1)
        if recording.digital is not None:
            f.writeSamples(recording.digital, digital=True)
        else:
            f.writeSamples(recording.signals)
        for onset, duration, text in recording.annotations:
            f.writeAnnotation(onset, duration or -1, text)


def read_pyedflib(path):
    with pyedflib.EdfReader(path) as f:
        n = f.signals_in_file
        assert {f.getPhysicalDimension(i) for i in range(n)} == {"uV"}
        header = f.getHeader()
        if header["birthdate"]:
            header["birthdate"] = f.getBirthdate(string=False).date()
        return Recording(
            signals=[f.readSignal(i) for i in range(n)],
            labels=f.getSignalLabels(),
            sample_frequencies=list(f.getSampleFrequencies()),
            startdate=f.getStartdatetime(),
            header=header,
            annotations=[
                (onset, max(duration, 0), str(text)) for onset, duration, text in zip(*f.readAnnotations())
            ],
            digital=[f.readSignal(i, digital=True) for i in range(n)],
            file_type=f.filetype,
        )


# ---------------------------------------------------------------------------------------
# edfio
# ---------------------------------------------------------------------------------------


def write_edfio(path, recording, fmt):
    import edfio

    signal_class, file_class = (edfio.BdfSignal, edfio.Bdf) if is_bdf(fmt) else (edfio.EdfSignal, edfio.Edf)
    signals = []
    for i, (label, fs) in enumerate(zip(recording.labels, recording.sample_frequencies)):
        kwargs = {
            "sampling_frequency": fs,
            "label": label,
            "physical_dimension": "uV",
            "physical_range": (PHYS_MIN, PHYS_MAX),
            "digital_range": digital_range(fmt),
        }
        if recording.digital is not None:
            dtype = np.int32 if is_bdf(fmt) else np.int16
            signals.append(signal_class.from_digital(recording.digital[i].astype(dtype), **kwargs))
        else:
            signals.append(signal_class(recording.signals[i], **kwargs))

    header = {
        key: value.replace(" ", "_") if isinstance(value, str) else value
        for key, value in recording.header.items()
    }
    file_class(
        signals,
        patient=edfio.Patient(
            code=header.get("patientcode", "X"),
            sex=header.get("sex", "X")[0],
            birthdate=header.get("birthdate"),
            name=header.get("patientname", "X"),
        ),
        recording=edfio.Recording(
            startdate=recording.startdate.date(),
            hospital_administration_code=header.get("admincode", "X"),
            investigator_technician_code=header.get("technician", "X"),
            equipment_code=header.get("equipment", "X"),
        ),
        starttime=recording.startdate.time(),
        annotations=[
            edfio.EdfAnnotation(onset, duration or None, text)
            for onset, duration, text in recording.annotations
        ]
        if fmt.endswith("+")
        else None,
    ).write(path)


def read_edfio(path):
    import edfio

    f = edfio.read_bdf(path) if path.endswith(".bdf") else edfio.read_edf(path)
    assert {s.physical_dimension for s in f.signals} == {"uV"}
    recording = Recording(
        signals=[s.data for s in f.signals],
        labels=list(f.labels),
        sample_frequencies=[s.sampling_frequency for s in f.signals],
        startdate=f.startdatetime,
        annotations=[(a.onset, a.duration or 0, a.text) for a in f.annotations],
        digital=[s.digital for s in f.signals],
    )
    if f.reserved.startswith(("EDF+", "BDF+")):
        # subfields are separated by spaces, so spaces inside of them are stored as underscores
        recording.header = {
            "patientcode": f.patient.code,
            "patientname": f.patient.name.replace("_", " "),
            "sex": {"F": "Female", "M": "Male", "X": ""}[f.patient.sex],
            "admincode": f.recording.hospital_administration_code.replace("_", " "),
            "technician": f.recording.investigator_technician_code.replace("_", " "),
            "equipment": f.recording.equipment_code.replace("_", " "),
        }
        if f.patient.get_subfield(2) != "X":  # reading an anonymized birthdate raises an error
            recording.header["birthdate"] = f.patient.birthdate
    return recording


# ---------------------------------------------------------------------------------------
# mne
# ---------------------------------------------------------------------------------------


def write_mne(path, recording, fmt):
    import mne

    if len(set(recording.sample_frequencies)) > 1:
        raise NotImplementedError("mne only supports one sampling frequency for all channels")
    if recording.digital is not None:
        raise NotImplementedError("mne can not write digital values")

    # mne stores volts
    info = mne.create_info(recording.labels, recording.sample_frequencies[0], "eeg")
    raw = mne.io.RawArray(np.array(recording.signals) * 1e-6, info, verbose="ERROR")
    raw.set_meas_date(recording.startdate.replace(tzinfo=timezone.utc))
    if recording.header:
        first_name, last_name = recording.header["patientname"].split(" ")
        raw.info["subject_info"] = {
            "his_id": recording.header["patientcode"],
            "first_name": first_name,
            "last_name": last_name,
            "sex": {"Male": 1, "Female": 2}[recording.header["sex"]],
            "birthday": recording.header["birthdate"],
        }
        raw.info["device_info"] = {"type": recording.header["equipment"].replace(" ", "_")}
    if recording.annotations:
        onsets, durations, texts = zip(*recording.annotations)
        raw.set_annotations(mne.Annotations(onsets, durations, texts))
    mne.export.export_raw(path, raw, physical_range=(PHYS_MIN, PHYS_MAX), verbose="ERROR")


def read_mne(path):
    import mne

    read_raw = mne.io.read_raw_bdf if path.endswith(".bdf") else mne.io.read_raw_edf
    raw = read_raw(path, verbose="ERROR")
    # signals are upsampled to the highest sampling frequency that is loaded, so load them one by one
    channels = [read_raw(path, include=[label], preload=True, verbose="ERROR") for label in raw.ch_names]
    recording = Recording(
        signals=[channel.get_data()[0] * 1e6 for channel in channels],
        labels=raw.ch_names,
        sample_frequencies=[channel.info["sfreq"] for channel in channels],
        startdate=raw.info["meas_date"].replace(tzinfo=None),
        annotations=[(a["onset"], a["duration"], str(a["description"])) for a in raw.annotations],
    )
    subject = raw.info["subject_info"] or {}
    if "birthday" in subject:
        recording.header = {
            "patientcode": subject["his_id"],
            "patientname": f"{subject['first_name']} {subject['last_name']}",
            "sex": {0: "", 1: "Male", 2: "Female"}[int(subject["sex"])],
            "birthdate": subject["birthday"],
        }
    return recording


# ---------------------------------------------------------------------------------------
# EDFlib-Python
# ---------------------------------------------------------------------------------------


def write_edflib_python(path, recording, fmt):
    from EDFlib.edfwriter import EDFwriter

    def check(return_value):
        assert return_value == 0, "EDFlib-Python rejected a value"

    dmin, dmax = digital_range(fmt)
    n_signals = len(recording.labels)
    record_duration = 1 if all(float(fs).is_integer() for fs in recording.sample_frequencies) else 2
    n_per_record = [int(fs * record_duration) for fs in recording.sample_frequencies]
    file_type = {
        "edf": EDFwriter.EDFLIB_FILETYPE_EDF,
        "edf+": EDFwriter.EDFLIB_FILETYPE_EDFPLUS,
        "bdf": EDFwriter.EDFLIB_FILETYPE_BDF,
        "bdf+": EDFwriter.EDFLIB_FILETYPE_BDFPLUS,
    }[fmt]

    f = EDFwriter(path, file_type, n_signals)
    check(f.setDataRecordDuration(record_duration * 1_000_000))
    for i in range(n_signals):
        check(f.setSignalLabel(i, recording.labels[i]))
        check(f.setSampleFrequency(i, n_per_record[i]))
        check(f.setPhysicalDimension(i, "uV"))
        check(f.setPhysicalMinimum(i, PHYS_MIN))
        check(f.setPhysicalMaximum(i, PHYS_MAX))
        check(f.setDigitalMinimum(i, dmin))
        check(f.setDigitalMaximum(i, dmax))

    start = recording.startdate
    subsecond = start.microsecond // 100
    check(
        f.setStartDateTime(
            start.year, start.month, start.day, start.hour, start.minute, start.second, subsecond
        )
    )
    if recording.header:
        birthdate = recording.header["birthdate"]
        check(f.setPatientCode(recording.header["patientcode"]))
        check(f.setPatientName(recording.header["patientname"]))
        check(f.setPatientGender({"Female": 0, "Male": 1}[recording.header["sex"]]))
        check(f.setPatientBirthDate(birthdate.year, birthdate.month, birthdate.day))
        check(f.setAdministrationCode(recording.header["admincode"]))
        check(f.setTechnician(recording.header["technician"]))
        check(f.setEquipment(recording.header["equipment"]))
    if len(recording.annotations) > DURATION:
        check(f.setNumberOfAnnotationSignals(len(recording.annotations) // DURATION + 1))

    signals = recording.signals if recording.digital is None else recording.digital
    for record in range(DURATION // record_duration):
        for signal, n in zip(signals, n_per_record):
            check(f.writeSamples(signal[record * n : (record + 1) * n].copy()))
    for onset, duration, text in recording.annotations:
        check(f.writeAnnotation(round(onset * 10_000), round(duration * 10_000) or -1, text))
    check(f.close())


def read_edflib_python(path):
    from EDFlib.edfreader import EDFreader

    f = EDFreader(path)
    n_signals = f.getNumSignals()
    assert {f.getPhysicalDimension(i).strip() for i in range(n_signals)} == {"uV"}

    data = {}
    for dtype in (np.float64, np.int32):
        data[dtype] = [np.empty(f.getTotalSamples(i), dtype=dtype) for i in range(n_signals)]
        for i, buffer in enumerate(data[dtype]):
            f.rewind(i)
            assert f.readSamples(i, buffer, len(buffer)) == len(buffer)

    recording = Recording(
        signals=data[np.float64],
        labels=[f.getSignalLabel(i).strip() for i in range(n_signals)],
        sample_frequencies=[f.getSampleFrequency(i) for i in range(n_signals)],
        startdate=f.getStartDateTime(),
        annotations=[(a.onset / 1e7, max(a.duration, 0) / 1e7, a.description) for a in f.annotationslist],
        digital=data[np.int32],
    )
    if f.getFileType() in (f.EDFLIB_FILETYPE_EDFPLUS, f.EDFLIB_FILETYPE_BDFPLUS):
        recording.header = {
            "patientcode": f.getPatientCode().strip(),
            "patientname": f.getPatientName().strip(),
            "sex": f.getPatientGender().strip(),
            "admincode": f.getAdministrationCode().strip(),
            "technician": f.getTechnician().strip(),
            "equipment": f.getEquipment().strip(),
        }
        if f.getPatientBirthDate().strip():
            birthdate = datetime.strptime(f.getPatientBirthDate().strip(), "%d %b %Y")
            recording.header["birthdate"] = birthdate.date()
    f.close()
    return recording


# ---------------------------------------------------------------------------------------
# wfdb
# ---------------------------------------------------------------------------------------


def write_wfdb(path, recording, fmt):
    import wfdb
    from wfdb.io.convert.edf import wfdb_to_edf

    if is_bdf(fmt):
        raise NotImplementedError("wfdb does not support BDF")

    # wfdb can only convert its own format to EDF, so write that first. The sampling frequency is
    # that of the slowest signal, the others have several samples per frame
    n_signals = len(recording.labels)
    folder = os.path.dirname(path)
    fs = min(recording.sample_frequencies)
    if recording.digital is None:
        signals = {"e_p_signal": recording.signals}
    else:
        signals = {"e_d_signal": [signal.astype(np.int64) for signal in recording.digital]}
    wfdb.wrsamp(
        "wfdb_record",
        fs=fs,
        samps_per_frame=[int(f / fs) for f in recording.sample_frequencies],
        units=["uV"] * n_signals,
        sig_name=recording.labels,
        fmt=["16"] * n_signals,
        adc_gain=[64] * n_signals,  # digital values per uV, gives a range of +-512 uV
        baseline=[0] * n_signals,
        base_datetime=recording.startdate,
        write_dir=folder,
        **signals,
    )
    # wfdb has no option to write the header fields or annotations
    wfdb_to_edf(os.path.join(folder, "wfdb_record"), output_filename=path, edf_plus=fmt == "edf+")


def read_wfdb(path):
    from wfdb.io.convert.edf import rdedfann, read_edf

    record = read_edf(path)
    assert set(record.units) == {"uV"}
    with open(path, "rb") as f:
        is_edfplus = f.read(256)[192:196] == b"EDF+"
    annotations = []
    if is_edfplus:
        info = rdedfann(path)
        for onset, duration, text in zip(info["onset_time"], info["duration"], info["comment"]):
            hours, minutes, seconds = onset.split(":")
            annotations.append((int(hours) * 3600 + int(minutes) * 60 + float(seconds), duration, text))
    return Recording(
        signals=list(record.p_signal.T),
        labels=record.sig_name,
        sample_frequencies=[record.fs * n for n in record.samps_per_frame],
        startdate=record.base_datetime,
        annotations=annotations,
        digital=list(record.adc().T),
    )


# ---------------------------------------------------------------------------------------
# edfplus
# ---------------------------------------------------------------------------------------


def read_edfplus(path):
    import edfplus

    # digital_samples() only returns the digital values if the file is opened with physical=False
    with edfplus.read_edf(path, physical=False, eager_load_samples=True) as f:
        digital = [s.digital_samples() for s in f.signals]
    with edfplus.read_edf(path, eager_load_samples=True) as f:
        assert {s.physical_dimension for s in f.signals} == {"uV"}
        return Recording(
            signals=[s.physical_samples() for s in f.signals],
            labels=[s.label for s in f.signals],
            sample_frequencies=[s.sample_rate for s in f.signals],
            startdate=f.header.start_datetime,
            header={
                "patientcode": f.header.patient_code,
                "patientname": f.header.patient_name,
                "sex": {"F": "Female", "M": "Male", None: ""}[f.header.patient_sex],
                "birthdate": f.header.patient_birthdate,
                "admincode": f.header.recording_admin_code,
                "technician": f.header.recording_technician,
                "equipment": f.header.recording_equipment,
            },
            annotations=[(a.onset, a.duration or 0, a.text) for a in f.annotations],
            digital=digital,
        )


# ---------------------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------------------


def assert_signals_equal(actual, expected, fmt):
    assert actual.labels == expected.labels
    np.testing.assert_allclose(actual.sample_frequencies, expected.sample_frequencies, rtol=1e-9)
    # EDFlib truncates to digital values instead of rounding, so allow a bit more than one digital step
    dmin, dmax = digital_range(fmt)
    tolerance = 1.1 * (PHYS_MAX - PHYS_MIN) / (dmax - dmin)
    assert len(actual.signals) == len(expected.signals)
    for actual_signal, expected_signal in zip(actual.signals, expected.signals):
        np.testing.assert_allclose(actual_signal, expected_signal, rtol=0, atol=tolerance)


def assert_annotations_equal(actual, expected, atol=1e-4):
    actual, expected = sorted(actual.annotations), sorted(expected.annotations)
    assert [text for _, _, text in actual] == [text for _, _, text in expected]
    np.testing.assert_allclose([a[:2] for a in actual], [a[:2] for a in expected], rtol=0, atol=atol)


def assert_digital_equal(actual, expected):
    assert actual.digital is not None, "the package does not provide digital values"
    assert len(actual.digital) == len(expected.digital)
    for actual_signal, expected_signal in zip(actual.digital, expected.digital):
        np.testing.assert_array_equal(actual_signal, expected_signal)


def assert_header_equal(actual, expected):
    assert {key: actual.header.get(key) for key in expected} == expected


READERS = {
    "edfio": read_edfio,
    "mne": read_mne,
    "EDFlib-Python": read_edflib_python,
    "wfdb": read_wfdb,
    "edfplus": read_edfplus,
}
WRITERS = {
    "edfio": write_edfio,
    "mne": write_mne,
    "EDFlib-Python": write_edflib_python,
    "wfdb": write_wfdb,
}

readers = pytest.mark.parametrize("read", READERS.values(), ids=READERS.keys())
writers = pytest.mark.parametrize("write", WRITERS.values(), ids=WRITERS.keys())
all_formats = pytest.mark.parametrize("fmt", ["edf", "edf+", "bdf", "bdf+"])
# only these have annotations, subseconds and separate fields for the header information
plus_formats = pytest.mark.parametrize("fmt", ["edf+", "bdf+"])


# ---------------------------------------------------------------------------------------
# test data
# ---------------------------------------------------------------------------------------

PATIENT = {
    "patientcode": "P-001",
    "patientname": "Jane Doe",
    "sex": "Female",
    "birthdate": date(1969, 6, 30),
}
EQUIPMENT = {"equipment": "Amplifier 1"}
STAFF = {"admincode": "Admin 1", "technician": "Tech A"}
HEADER = {**PATIENT, **EQUIPMENT, **STAFF}
header_parts = pytest.mark.parametrize(
    "part", [PATIENT, EQUIPMENT, STAFF], ids=["patient", "equipment", "admincode_technician"]
)

ANNOTATIONS = [
    (0, 0, "start"),
    (1.5, 2.25, "with duration"),
    (3.1234, 0.5, "Übung µV 睡眠"),
    (19.5, 0, "end"),
]
# more annotations than data records, these need several annotation signals
MANY_ANNOTATIONS = [(i * 0.25, 0.125, f"event {i}") for i in range(DURATION * 4)]
few_and_many_annotations = pytest.mark.parametrize(
    "annotations", [ANNOTATIONS, MANY_ANNOTATIONS], ids=["few", "many"]
)
SUBSECOND_STARTDATE = datetime(2020, 2, 29, 13, 14, 15, 250_000)


# ---------------------------------------------------------------------------------------
# write with pyedflib, read with another package
# ---------------------------------------------------------------------------------------


def pyedflib_to_package(tmp_path, read, fmt, recording):
    path = make_path(tmp_path, fmt)
    write_pyedflib(path, recording, fmt)
    return read(path)


@readers
@all_formats
def test_read_signals(tmp_path, read, fmt):
    expected = make_recording()
    actual = pyedflib_to_package(tmp_path, read, fmt, expected)
    assert_signals_equal(actual, expected, fmt)
    assert actual.startdate == expected.startdate
    assert actual.annotations == []


@readers
@all_formats
def test_read_digital(tmp_path, read, fmt):
    expected = make_digital_recording(fmt)
    assert_digital_equal(pyedflib_to_package(tmp_path, read, fmt, expected), expected)


@readers
@all_formats
def test_read_different_sample_frequencies(tmp_path, read, fmt):
    expected = make_recording(sample_frequencies=(256, 100, 1, 0.5))
    assert_signals_equal(pyedflib_to_package(tmp_path, read, fmt, expected), expected, fmt)


@readers
@plus_formats
@header_parts
def test_read_header(tmp_path, read, fmt, part):
    assert_header_equal(pyedflib_to_package(tmp_path, read, fmt, make_recording(header=HEADER)), part)


@readers
@plus_formats
@few_and_many_annotations
def test_read_annotations(tmp_path, read, fmt, annotations):
    expected = make_recording(annotations=annotations)
    actual = pyedflib_to_package(tmp_path, read, fmt, expected)
    assert_annotations_equal(actual, expected)
    assert_signals_equal(actual, expected, fmt)


@readers
@plus_formats
def test_read_subsecond_startdate(tmp_path, read, fmt):
    expected = make_recording(startdate=SUBSECOND_STARTDATE)
    assert pyedflib_to_package(tmp_path, read, fmt, expected).startdate == expected.startdate


@readers
@plus_formats
def test_read_annotations_with_subsecond_startdate(tmp_path, read, fmt):
    expected = make_recording(startdate=SUBSECOND_STARTDATE, annotations=ANNOTATIONS)
    assert_annotations_equal(pyedflib_to_package(tmp_path, read, fmt, expected), expected)


# ---------------------------------------------------------------------------------------
# write with another package, read with pyedflib
# ---------------------------------------------------------------------------------------


def package_to_pyedflib(tmp_path, write, fmt, recording):
    path = make_path(tmp_path, fmt)
    write(path, recording, fmt)
    return read_pyedflib(path)


@writers
@all_formats
def test_write_signals(tmp_path, write, fmt):
    expected = make_recording()
    actual = package_to_pyedflib(tmp_path, write, fmt, expected)
    assert_signals_equal(actual, expected, fmt)
    assert actual.startdate == expected.startdate
    assert actual.annotations == []


@writers
@all_formats
def test_write_file_type(tmp_path, write, fmt):
    assert package_to_pyedflib(tmp_path, write, fmt, make_recording()).file_type == FILE_TYPES[fmt]


@writers
@all_formats
def test_write_digital(tmp_path, write, fmt):
    expected = make_digital_recording(fmt)
    assert_digital_equal(package_to_pyedflib(tmp_path, write, fmt, expected), expected)


@writers
@all_formats
def test_write_different_sample_frequencies(tmp_path, write, fmt):
    expected = make_recording(sample_frequencies=(256, 100, 1, 0.5))
    assert_signals_equal(package_to_pyedflib(tmp_path, write, fmt, expected), expected, fmt)


@writers
@plus_formats
@header_parts
def test_write_header(tmp_path, write, fmt, part):
    assert_header_equal(package_to_pyedflib(tmp_path, write, fmt, make_recording(header=HEADER)), part)


@writers
@plus_formats
@few_and_many_annotations
def test_write_annotations(tmp_path, write, fmt, annotations):
    expected = make_recording(annotations=annotations)
    actual = package_to_pyedflib(tmp_path, write, fmt, expected)
    assert_annotations_equal(actual, expected)
    assert_signals_equal(actual, expected, fmt)


@writers
@plus_formats
def test_write_subsecond_startdate(tmp_path, write, fmt):
    expected = make_recording(startdate=SUBSECOND_STARTDATE)
    assert package_to_pyedflib(tmp_path, write, fmt, expected).startdate == expected.startdate


@writers
@plus_formats
def test_write_annotations_with_subsecond_startdate(tmp_path, write, fmt):
    expected = make_recording(startdate=SUBSECOND_STARTDATE, annotations=ANNOTATIONS)
    assert_annotations_equal(package_to_pyedflib(tmp_path, write, fmt, expected), expected)
