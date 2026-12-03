"""Optional cross-reader checks for files written by PyEDFlib."""

import numpy as np
import pytest

import pyedflib


def test_mne_reads_different_sample_rates_and_calibration(tmp_path):
    mne = pytest.importorskip("mne")
    filename = tmp_path / "calibration.edf"
    labels = ["EEG Fz", "EEG Cz"]
    rates = [4, 6]
    digital = [
        np.array([-120, 0, 100, 140, 80, -40, 0, 160], dtype=np.int32),
        np.array([-400, -250, 0, 250, 400, 450] * 2, dtype=np.int32),
    ]
    headers = [
        pyedflib.highlevel.make_signal_header(
            label,
            dimension="uV",
            sample_frequency=rate,
            digital_min=dmin,
            digital_max=dmax,
            physical_min=pmin,
            physical_max=pmax,
        )
        for label, rate, dmin, dmax, pmin, pmax in [
            (labels[0], rates[0], -200, 200, -50, 75),
            (labels[1], rates[1], -500, 500, -120, 200),
        ]
    ]
    with pyedflib.EdfWriter(str(filename), 2, file_type=pyedflib.FILETYPE_EDFPLUS) as writer:
        writer.setSignalHeaders(headers)
        writer.writeSamples(digital, digital=True)
        writer.writeAnnotation(0.5, 0.25, "pulse")

    with pyedflib.EdfReader(str(filename)) as reader:
        assert reader.getSignalLabels() == labels
        for index, (rate, encoded) in enumerate(zip(rates, digital)):
            assert reader.getSampleFrequency(index) == rate
            np.testing.assert_array_equal(reader.readSignal(index, digital=True), encoded)
        onsets, durations, annotations = reader.readAnnotations()
        np.testing.assert_allclose(onsets, [0.5])
        np.testing.assert_allclose(durations, [0.25])
        assert annotations.tolist() == ["pulse"]

    # Read channels independently because MNE upsamples when mixing rates.
    for channel, header, encoded in zip(labels, headers, digital):
        raw = mne.io.read_raw_edf(str(filename), include=[channel], preload=True, verbose="ERROR")
        assert raw.ch_names == [channel]
        assert raw.info["sfreq"] == header["sample_frequency"]
        digital_span = header["digital_max"] - header["digital_min"]
        physical_span = header["physical_max"] - header["physical_min"]
        expected_uv = header["physical_min"] + (encoded - header["digital_min"]) * physical_span / digital_span
        np.testing.assert_allclose(raw.get_data()[0] * 1e6, expected_uv, atol=1e-10)
        assert raw.annotations.description.tolist() == ["pulse"]
        np.testing.assert_allclose(raw.annotations.onset, [0.5])
        np.testing.assert_allclose(raw.annotations.duration, [0.25])
