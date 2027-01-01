from datetime import datetime

import numpy as np
import pytest

import pyedflib

edfio = pytest.importorskip("edfio")


@pytest.mark.parametrize(
    ("suffix", "file_type", "read", "limit"),
    [
        ("edf", pyedflib.FILETYPE_EDFPLUS, edfio.read_edf, 2**15),
        ("bdf", pyedflib.FILETYPE_BDFPLUS, edfio.read_bdf, 2**23),
    ],
    ids=["EDF+", "BDF+"],
)
def test_edfio_reads_pyedflib(tmp_path, suffix, file_type, read, limit):
    path = tmp_path / f"recording.{suffix}"
    start = datetime(2020, 1, 24, 4, 5, 56, 12345)
    samples = np.array([-limit, -1, 0, limit - 1], dtype=np.int32)
    with pyedflib.EdfWriter(str(path), 1, file_type=file_type) as writer:
        writer.setStartdatetime(start)
        writer.setSamplefrequency(0, 2)
        writer.writeSamples([samples], digital=True)

    recording = read(path)
    assert datetime.combine(recording.startdate, recording.starttime) == start
    np.testing.assert_array_equal(recording.signals[0].digital, samples)


@pytest.mark.parametrize(
    ("suffix", "recording_cls", "signal_cls", "limit"),
    [("edf", edfio.Edf, edfio.EdfSignal, 2**15), ("bdf", edfio.Bdf, edfio.BdfSignal, 2**23)],
    ids=["EDF+", "BDF+"],
)
def test_pyedflib_reads_edfio(tmp_path, suffix, recording_cls, signal_cls, limit):
    path = tmp_path / f"recording.{suffix}"
    start = datetime(2020, 1, 24, 4, 5, 56, 12345)
    signal = signal_cls(np.array([-1.0, 1.0]), sampling_frequency=2.0)
    recording_cls(
        [signal], recording=edfio.Recording(startdate=start.date()), starttime=start.time(), annotations=[]
    ).write(path)

    with pyedflib.EdfReader(str(path)) as reader:
        assert reader.getStartdatetime() == start
        np.testing.assert_array_equal(reader.readSignal(0, digital=True), [-limit, limit - 1])
