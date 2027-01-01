# Copyright (c) 2019 - 2020 Simon Kern
# Copyright (c) 2015 Holger Nahrstaedt

import gc
import os
import shutil

# from numpy.testing import (assert_raises, run_module_suite,
#                            assert_equal, assert_allclose, assert_almost_equal)
import unittest
import warnings
from datetime import datetime, timedelta

import numpy as np

from pyedflib import highlevel
from pyedflib.edfreader import EdfReader
from pyedflib.edfwriter import EdfWriter


def _compare_cropped_edf(path_orig_edf, path_cropped_edf):
    # Load original EDF
    orig_signals, orig_signal_headers, orig_header = highlevel.read_edf(path_orig_edf)
    orig_start = orig_header["startdate"]

    # Load cropped EDF
    signals, signal_headers, header = highlevel.read_edf(path_cropped_edf)
    start = header["startdate"]
    duration = signals[0].size / signal_headers[0]["sample_frequency"]
    stop = start + timedelta(seconds=duration)

    # Compare signal headers
    assert signal_headers == orig_signal_headers

    # Compare signal values
    for i in range(signals.shape[0]):
        sf_sig = signal_headers[i]["sample_frequency"]
        idx_start = int(np.round((start - orig_start).seconds * sf_sig))
        idx_stop = int(np.round((stop - orig_start).seconds * sf_sig))
        assert (signals[i] == orig_signals[i, idx_start:idx_stop]).all()


class TestHighLevel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):

        data_dir = os.path.join(os.path.dirname(__file__), "data")

        cls.edfplus_data_file = os.path.join(data_dir, "tmp_test_file_plus.edf")
        cls.test_generator = os.path.join(data_dir, "test_generator.edf")
        cls.test_accented = os.path.join(data_dir, "tmp_áä'üöß.edf")
        cls.test_unicode = os.path.join(data_dir, "tmp_utf8-中文źąşㆆ운ʷᨄⅡəПр🤖.edf")
        cls.anonymized = os.path.join(data_dir, "tmp_anonymized.edf")
        cls.personalized = os.path.join(data_dir, "tmp_personalized.edf")
        cls.drop_from = os.path.join(data_dir, "tmp_drop_from.edf")
        cls.tmp_testfile = os.path.join(data_dir, "tmp")

    @classmethod
    def tearDownClass(cls):
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        tmpfiles = [f for f in os.listdir(data_dir) if f.startswith("tmp")]
        for file in tmpfiles:
            try:
                os.remove(os.path.join(data_dir, file))
            except Exception as e:
                print(e)

    def tearDown(self):
        # small hack to close handles in case of tests throwing an exception
        for obj in gc.get_objects():
            if isinstance(obj, (EdfWriter, EdfReader)):
                obj.close()
                del obj

    def test_dig2phys_calc(self):
        signals_phys, shead, _ = highlevel.read_edf(self.test_generator)
        signals_dig, _, _ = highlevel.read_edf(self.test_generator, digital=True)

        dmin, dmax = shead[0]["digital_min"], shead[0]["digital_max"]
        pmin, pmax = shead[0]["physical_min"], shead[0]["physical_max"]

        # convert to physical
        signal_phys2 = highlevel.dig2phys(signals_dig, dmin, dmax, pmin, pmax)
        np.testing.assert_allclose(signals_phys, signal_phys2)

        # convert to digital
        signals_dig2 = highlevel.phys2dig(signals_phys, dmin, dmax, pmin, pmax)
        signals_dig2 = np.rint(signals_dig2)
        np.testing.assert_allclose(signals_dig, signals_dig2)

    def test_read_write_edf(self):
        startdate = datetime.now()
        t = startdate
        startdate = datetime(t.year, t.month, t.day, t.hour, t.minute, t.second)

        header = highlevel.make_header(
            technician="tech",
            recording_additional="r_add",
            patientname="name",
            patient_additional="p_add",
            patientcode="42",
            equipment="eeg",
            admincode="120",
            sex="Male",
            startdate=startdate,
            birthdate="05.09.1980",
        )
        annotations = [[0.01, -1, "begin"], [0.5, -1, "middle"], [10, -1, "end"]]

        signal_headers1 = highlevel.make_signal_headers(["ch" + str(i) for i in range(5)])

        for file_type in [-1, 0, 1, 2, 3]:
            if file_type in [0, 2]:
                header["annotations"] = []
            else:
                header["annotations"] = annotations

            file = f"{self.tmp_testfile}_{file_type}_phys.edf"
            signals = np.random.rand(5, 256 * 300) * 200  # 5 minutes of eeg
            success = highlevel.write_edf(file, signals, signal_headers1, header, file_type=file_type)
            self.assertTrue(os.path.isfile(file))
            self.assertGreater(os.path.getsize(file), 0)
            self.assertTrue(success)

            signals2, signal_headers2, header2 = highlevel.read_edf(file)

            self.assertEqual(len(signals2), 5)
            self.assertEqual(len(signals2), len(signal_headers2))
            for shead1, shead2 in zip(signal_headers1, signal_headers2):
                self.assertDictEqual(shead1, shead2)
            np.testing.assert_allclose(signals, signals2, atol=0.01)
            if file_type in [-1, 1, 3]:
                self.assertDictEqual(header, header2)

            file = f"{self.tmp_testfile}_{file_type}_dig.edf"
            signals = (signals * 100).astype(np.int8)
            success = highlevel.write_edf(file, signals, signal_headers1, header, digital=True)
            self.assertTrue(os.path.isfile(file))
            self.assertGreater(os.path.getsize(file), 0)
            self.assertTrue(success)

            signals2, signal_headers2, header2 = highlevel.read_edf(file, digital=True)

            self.assertEqual(len(signals2), 5)
            self.assertEqual(len(signals2), len(signal_headers2))
            np.testing.assert_array_equal(signals, signals2)
            for shead1, shead2 in zip(signal_headers1, signal_headers2):
                self.assertDictEqual(shead1, shead2)

            # EDF/BDF header writing does not correctly work yet
            if file_type in [-1, 1, 3]:
                self.assertDictEqual(header, header2)

    def test_read_write_with_annotations(self):
        signals, signal_headers, header = highlevel.read_edf(self.test_generator)
        expected = [[0.0, -1, "Recording starts"], [600.0, -1, "Recording ends"]]
        self.assertEqual(header["annotations"], expected)

        highlevel.write_edf(self.edfplus_data_file, signals, signal_headers, header)
        _signals2, _signal_header2s, header2 = highlevel.read_edf(self.edfplus_data_file)
        self.assertEqual(header["annotations"], header2["annotations"])

    def test_read_header_annotations(self):
        # durations used to come back as bytes, unlike in read_edf()
        file = self.tmp_testfile + "_header_annotations.edf"
        signals = np.random.rand(2, 256 * 20) * 200
        signal_headers = highlevel.make_signal_headers(["ch0", "ch1"])
        header = highlevel.make_header()
        header["annotations"] = [[1.0, 2.5, "with duration"], [5.25, -1, "without"]]
        highlevel.write_edf(file, signals, signal_headers, header)

        _, _, header2 = highlevel.read_edf(file)
        summary = highlevel.read_edf_header(file)
        self.assertEqual(summary["annotations"], header["annotations"])
        self.assertEqual(summary["annotations"], header2["annotations"])

    def test_write_more_annotations_than_datarecords(self):
        # gh-187: more annotations than datarecords were silently dropped.
        # write_edf should scale the number of annotation signals accordingly
        sfreq = 256
        seconds = 60
        n_annotations = 350
        signals = np.random.rand(2, sfreq * seconds)
        signal_headers = highlevel.make_signal_headers(
            ["ch1", "ch2"], sample_frequency=sfreq, physical_min=-1, physical_max=1
        )
        annotations = [
            [round(i * seconds / n_annotations, 4), -1, f"marker_{i}"] for i in range(n_annotations)
        ]
        header = highlevel.make_header()
        header["annotations"] = annotations

        highlevel.write_edf(self.edfplus_data_file, signals, signal_headers, header)
        _, _, header2 = highlevel.read_edf(self.edfplus_data_file)
        read_annotations = sorted(header2["annotations"])
        self.assertEqual(len(read_annotations), n_annotations)
        np.testing.assert_allclose(
            [a[0] for a in read_annotations], sorted(a[0] for a in annotations), atol=1e-4
        )

    def test_quick_write(self):
        signals = np.random.randint(-2048, 2048, [3, 256 * 60])
        highlevel.write_edf_quick(self.edfplus_data_file, signals.astype(np.int32), sfreq=256, digital=True)
        signals2, _, _ = highlevel.read_edf(self.edfplus_data_file, digital=True, verbose=True)
        np.testing.assert_allclose(signals, signals2)
        signals = np.random.rand(3, 256 * 60)  # then rescale to 0-1
        signals = (signals - signals.min()) / (signals.max() - signals.min())
        highlevel.write_edf_quick(self.edfplus_data_file, signals, sfreq=256)
        signals2, _, _ = highlevel.read_edf(self.edfplus_data_file)
        np.testing.assert_allclose(signals, signals2, atol=0.00002)

    def test_fortran_write(self):
        # Create Fortran contiguous array
        signals = np.random.randint(-2048, 2048, [4, 5000000])
        signals = np.asfortranarray(signals)
        # Write
        highlevel.write_edf_quick(self.edfplus_data_file, signals.astype(np.int32), sfreq=250, digital=True)
        # Read and check
        signals2, _, _ = highlevel.read_edf(self.edfplus_data_file, digital=True, verbose=True)
        np.testing.assert_allclose(signals, signals2)

        # Create Fortran contiguous list
        signals = [np.random.randint(-2048, 2048, (5000000,), dtype=np.int32)] * 4
        # Write
        highlevel.write_edf_quick(self.edfplus_data_file, signals, sfreq=250, digital=True)
        # Read and check
        signals2, _, _ = highlevel.read_edf(self.edfplus_data_file, digital=True, verbose=True)
        np.testing.assert_allclose(signals, signals2)

    def test_read_write_decimal_sample_frequencies(self):
        # first test with digital signals
        signals = np.random.randint(-2048, 2048, [3, 256 * 60 + 8])
        highlevel.write_edf_quick(self.edfplus_data_file, signals.astype(np.int32), sfreq=8.5, digital=True)
        signals2, _, _ = highlevel.read_edf(self.edfplus_data_file, digital=True, verbose=True)
        np.testing.assert_allclose(signals, signals2)

        # now with physical signals
        signals = np.random.rand(3, 256 * 60 + 8)  # then rescale to 0-1
        signals = (signals - signals.min()) / (signals.max() - signals.min())
        highlevel.write_edf_quick(self.edfplus_data_file, signals, sfreq=8.5, digital=False)
        signals2, _, _ = highlevel.read_edf(self.edfplus_data_file, digital=False, verbose=True)
        np.testing.assert_allclose(signals, signals2, atol=0.0001)

    def test_read_write_diff_sfreq(self):

        signals = []
        sfreqs = [1, 64, 128, 200]
        sheaders = []
        for sfreq in sfreqs:
            signals.append(np.random.randint(-2048, 2048, sfreq * 60).astype(np.int32))
            shead = highlevel.make_signal_header(f"ch{sfreq}", sample_frequency=sfreq)
            sheaders.append(shead)
        highlevel.write_edf(self.edfplus_data_file, signals, sheaders, digital=True)
        signals2, _sheaders2, _ = highlevel.read_edf(self.edfplus_data_file, digital=True)
        for s1, s2 in zip(signals, signals2):
            np.testing.assert_allclose(s1, s2)

    def test_compare_edf_different_channel_counts(self):
        source = self.tmp_testfile + "_two_channels.edf"
        target = self.tmp_testfile + "_one_channel.edf"
        signals = np.tile(np.arange(100, dtype=np.int32), (2, 1))
        highlevel.write_edf_quick(source, signals, sfreq=100, digital=True)
        highlevel.write_edf_quick(target, signals[:1], sfreq=100, digital=True)

        for first, second in [(source, target), (target, source)]:
            with self.assertRaisesRegex(AssertionError, "channel count"):
                highlevel.compare_edf(first, second)

    def test_compare_edf_different_sample_counts(self):
        source = self.tmp_testfile + "_two_samples.edf"
        target = self.tmp_testfile + "_one_sample.edf"
        headers = highlevel.make_signal_headers(["test"], sample_frequency=1)
        signals = np.ones((1, 2), dtype=np.int32)
        highlevel.write_edf(source, signals, headers, digital=True)
        highlevel.write_edf(target, signals[:, :1], headers, digital=True)

        with self.assertRaisesRegex(AssertionError, "sample count"):
            highlevel.compare_edf(source, target)

    def test_assertion_dmindmax(self):

        # test digital and dmin wrong
        signals = [np.random.randint(-2048, 2048, 256 * 60).astype(np.int16)]
        sheaders = [highlevel.make_signal_header("ch1", sample_frequency=256)]
        sheaders[0]["digital_min"] = -128
        sheaders[0]["digital_max"] = 128
        with self.assertRaises(AssertionError):
            highlevel.write_edf(self.edfplus_data_file, signals, sheaders, digital=True)

        # test physical min and max wrong
        signals = [np.random.randint(-2048, 2048, 256 * 60).astype(np.int16)]
        sheaders = [highlevel.make_signal_header("ch1", sample_frequency=256)]
        sheaders[0]["physical_min"] = -200
        sheaders[0]["physical_max"] = 200

        # a large difference between phys min and values should result in error
        with self.assertRaises(AssertionError):
            highlevel.write_edf(self.edfplus_data_file, signals, sheaders, digital=False)

        # A small roundoff difference between phys min and values should result in warning
        # edf_accuracy is one digital step
        edf_accuracy = (max(signals[0]) - min(signals[0])) / (
            sheaders[0]["digital_max"] - sheaders[0]["digital_min"]
        )

        sheaders[0]["physical_min"] = min(signals[0]) + 0.999 * edf_accuracy
        sheaders[0]["physical_max"] = max(signals[0]) - 0.999 * edf_accuracy

        with self.assertWarnsRegex(expected_warning=UserWarning, expected_regex="phys_min is.*"):
            highlevel.write_edf(self.edfplus_data_file, signals, sheaders, digital=False)

        # It would be nice to doublecheck the written data in the files here.
        # However, the (rather inaccurate) data rescaling of EDF files makes this tricky.

    def test_write_signals_that_were_read(self):
        digital = np.array([-32768, 32767, 0, 1, -1] * 40, dtype=np.int32)
        # 25...221: the largest value is 221.00000000000003 after reading
        for limits in [(-3200, 3200), (25, 221), (0.1, 0.7), (-0.7, -0.1)]:
            for pmin, pmax in [limits, limits[::-1]]:  # a negative gain is also valid
                with self.subTest(physical_min=pmin, physical_max=pmax):
                    headers = highlevel.make_signal_headers(
                        ["ch1"], sample_frequency=100, physical_min=pmin, physical_max=pmax
                    )
                    highlevel.write_edf(self.edfplus_data_file, [digital], headers, digital=True)
                    signals, headers, header = highlevel.read_edf(self.edfplus_data_file)

                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", "phys_(min|max) is")  # rounding errors
                        highlevel.write_edf(self.tmp_testfile + "_again.edf", signals, headers, header)
                    signals2, headers2, _ = highlevel.read_edf(self.tmp_testfile + "_again.edf")
                    np.testing.assert_allclose(signals2, signals, atol=abs(pmax - pmin) / 65535)
                    self.assertEqual(headers2, headers)

    def test_physical_limits_tolerance(self):
        for pmin, pmax in [(-100, 100), (100, 200), (200, 100)]:
            signal = np.linspace(min(pmin, pmax), max(pmin, pmax), 200)
            for extension, dmin, dmax in [
                (".edf", -32768, 32767),
                (".edf", 0, 1023),
                (".bdf", -8388608, 8388607),
            ]:
                with self.subTest(physical_min=pmin, physical_max=pmax, digital_max=dmax):
                    filename = self.tmp_testfile + "_tolerance" + extension
                    headers = highlevel.make_signal_headers(
                        ["ch1"],
                        sample_frequency=100,
                        physical_min=pmin,
                        physical_max=pmax,
                        digital_min=dmin,
                        digital_max=dmax,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        highlevel.write_edf(filename, [signal], headers)

                    digital_step = abs(pmax - pmin) / (dmax - dmin)
                    low, high = ("phys_min", "phys_max") if pmin < pmax else ("phys_max", "phys_min")
                    for sign, message in [
                        (-1, f"{low} is .*, but signal_min is"),
                        (1, f"{high} is .*, but signal_max is"),
                    ]:
                        with self.assertWarnsRegex(UserWarning, message):
                            highlevel.write_edf(filename, [signal + sign * 0.9 * digital_step], headers)
                        with self.assertRaisesRegex(AssertionError, message):
                            highlevel.write_edf(filename, [signal + sign * 1.1 * digital_step], headers)

    def test_digital_min_not_smaller_than_digital_max(self):
        signal = np.linspace(-100, 100, 200)
        headers = highlevel.make_signal_headers(["ch1"], sample_frequency=100)
        highlevel.write_edf(self.edfplus_data_file, [signal], headers)
        file_size = os.path.getsize(self.edfplus_data_file)

        for dmin, dmax in [(32767, -32768), (5, 5)]:
            for limit in (50, 100):  # the signal exceeds the physical limits or not
                with self.subTest(digital_min=dmin, digital_max=dmax, limit=limit):
                    headers[0].update(
                        physical_min=-limit, physical_max=limit, digital_min=dmin, digital_max=dmax
                    )
                    with self.assertRaisesRegex(ValueError, "digital_min"):
                        highlevel.write_edf(self.edfplus_data_file, [signal], headers)
                    # the existing file is kept
                    self.assertEqual(os.path.getsize(self.edfplus_data_file), file_size)

    def test_int16_limits(self):
        # the difference of the limits does not fit in an int16
        signals = np.array([[-20000, 20000] * 100], dtype=np.int16)
        highlevel.write_edf_quick(self.edfplus_data_file, signals, sfreq=100)
        signals2, headers, _ = highlevel.read_edf(self.edfplus_data_file)
        np.testing.assert_allclose(signals2, signals, atol=1)

        headers[0].update(digital_min=np.int16(-32768), digital_max=np.int16(32767))
        highlevel.write_edf(self.edfplus_data_file, signals, headers)

    def test_read_write_accented(self):
        signals = np.random.rand(3, 256 * 60)  # then rescale to 0-1
        signals = (signals - signals.min()) / (signals.max() - signals.min())
        highlevel.write_edf_quick(self.test_accented, signals, sfreq=256)
        signals2, _, _ = highlevel.read_edf(self.test_accented)

        np.testing.assert_allclose(signals, signals2, atol=0.00002)
        # if os.name!='nt':
        self.assertTrue(os.path.isfile(self.test_accented), "File does not exist")

    def test_read_unicode(self):
        signals = np.random.rand(3, 256 * 60)  # then rescale to 0-1
        signals = (signals - signals.min()) / (signals.max() - signals.min())
        success = highlevel.write_edf_quick(self.edfplus_data_file, signals, sfreq=256)
        self.assertTrue(success)
        shutil.copy(self.edfplus_data_file, self.test_unicode)
        _signals2, _, _ = highlevel.read_edf(self.test_unicode)
        self.assertTrue(os.path.isfile(self.test_unicode), "File does not exist")

    def test_read_header(self):

        header = highlevel.read_edf_header(self.test_generator)
        self.assertEqual(len(header), 15)
        self.assertEqual(len(header["channels"]), 11)
        self.assertEqual(len(header["SignalHeaders"]), 11)
        self.assertEqual(header["Duration"], 600)
        self.assertEqual(header["admincode"], "Dr. X")
        self.assertEqual(header["birthdate"], "30 jun 1969")
        self.assertEqual(header["equipment"], "test generator")
        self.assertEqual(header["sex"], "Male")
        self.assertEqual(header["gender"], "Male")
        self.assertEqual(header["patient_additional"], "patient")
        self.assertEqual(header["patientcode"], "abcxyz99")
        self.assertEqual(header["patientname"], "Hans Muller")
        self.assertEqual(header["technician"], "Mr. Spotty")

    def test_anonymize_gender_and_unknown_fields(self):
        header = highlevel.make_header(patientname="name", sex="Male")
        signal_headers = highlevel.make_signal_headers(["ch0"])
        highlevel.write_edf(self.personalized, np.random.rand(1, 256), signal_headers, header)

        for to_remove, new_values, sex in [
            (["gender"], [""], ""),
            (["gender"], ["Female"], "Female"),
            (["sex"], [""], ""),
            (["gender", "sex"], ["", "Female"], "Female"),
            (["patientname"], ["x"], "Male"),
        ]:
            highlevel.anonymize_edf(
                self.personalized, new_file=self.anonymized, to_remove=to_remove, new_values=new_values
            )
            self.assertEqual(highlevel.read_edf_header(self.anonymized)["sex"], sex)

        os.remove(self.anonymized)
        with self.assertRaisesRegex(ValueError, "patient_name"):
            highlevel.anonymize_edf(
                self.personalized,
                new_file=self.anonymized,
                to_remove=["patient_name", "birthdate"],
                new_values=["x", ""],
            )
        self.assertFalse(os.path.exists(self.anonymized))

    def test_anonymize(self):

        header = highlevel.make_header(
            technician="tech",
            recording_additional="radd",
            patientname="name",
            patient_additional="padd",
            patientcode="42",
            equipment="eeg",
            admincode="420",
            sex="Male",
            birthdate="05.09.1980",
        )
        annotations = [[0.01, -1, "begin"], [0.5, -1, "middle"], [10, -1, "end"]]
        header["annotations"] = annotations
        signal_headers = highlevel.make_signal_headers(["ch" + str(i) for i in range(3)])
        signals = np.random.rand(3, 256 * 300) * 200  # 5 minutes of eeg
        signals = (signals - signals.min()) / (signals.max() - signals.min())
        highlevel.write_edf(self.personalized, signals, signal_headers, header)

        highlevel.anonymize_edf(
            self.personalized,
            new_file=self.anonymized,
            to_remove=["patientname", "birthdate", "admincode", "patientcode", "technician"],
            new_values=["x", "", "xx", "xxx", "xxxx"],
            verify=True,
            verbose=True,
        )
        new_header = highlevel.read_edf_header(self.anonymized)
        self.assertEqual(new_header["birthdate"], "")
        self.assertEqual(new_header["patientname"], "x")
        self.assertEqual(new_header["admincode"], "xx")
        self.assertEqual(new_header["patientcode"], "xxx")
        self.assertEqual(new_header["technician"], "xxxx")

        highlevel.anonymize_edf(
            self.personalized,
            to_remove=["patientname", "birthdate", "admincode", "patientcode", "technician"],
            new_values=["x", "", "xx", "xxx", "xxxx"],
            verify=True,
        )
        new_header = highlevel.read_edf_header(self.personalized[:-4] + "_anonymized.edf")
        self.assertEqual(new_header["birthdate"], "")
        self.assertEqual(new_header["patientname"], "x")
        self.assertEqual(new_header["admincode"], "xx")
        self.assertEqual(new_header["patientcode"], "xxx")
        self.assertEqual(new_header["technician"], "xxxx")

        with self.assertRaises(AssertionError):
            highlevel.anonymize_edf(
                self.personalized,
                new_file=self.anonymized,
                to_remove=["patientname", "birthdate", "admincode", "patientcode", "technician"],
                new_values=["x", "", "xx", "xxx"],
                verify=True,
            )

    def test_crop_edf(self):
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        edf_file = os.path.join(data_dir, "test_generator.edf")
        outfile = os.path.join(data_dir, "tmp_test_generator_cropped.edf")
        orig_header = highlevel.read_edf_header(edf_file)
        orig_start = orig_header["startdate"]
        new_start = datetime(2011, 4, 4, 12, 58, 0)
        new_stop = datetime(2011, 4, 4, 13, 0, 0)

        # Test 1: no cropping
        # The output file should be the same as input.
        highlevel.crop_edf(edf_file, new_file=outfile, start=None, stop=None)
        assert highlevel.compare_edf(edf_file, outfile)

        # Test 2: crop using datetimes (default)
        # .. both start and stop
        highlevel.crop_edf(edf_file, new_file=outfile, start=new_start, stop=new_stop)
        # Test that the signal values are correctly cropped
        _compare_cropped_edf(edf_file, outfile)
        # .. only start
        highlevel.crop_edf(edf_file, new_file=outfile, start=new_start)
        _compare_cropped_edf(edf_file, outfile)
        # .. only stop
        highlevel.crop_edf(edf_file, new_file=outfile, stop=new_stop)
        _compare_cropped_edf(edf_file, outfile)

        # Test 3: crop using seconds
        new_start_sec = (new_start - orig_start).seconds
        new_stop_sec = (new_stop - orig_start).seconds
        # .. both start and stop
        highlevel.crop_edf(
            edf_file,
            new_file=outfile,
            start=new_start_sec,
            stop=new_stop_sec,
            start_format="seconds",
            stop_format="seconds",
        )
        _compare_cropped_edf(edf_file, outfile)
        # .. only start
        highlevel.crop_edf(edf_file, new_file=outfile, start=new_start_sec, start_format="seconds")
        _compare_cropped_edf(edf_file, outfile)
        # .. only stop
        highlevel.crop_edf(edf_file, new_file=outfile, stop=new_stop_sec, stop_format="seconds")
        _compare_cropped_edf(edf_file, outfile)

    def test_crop_edf_annotations(self):
        # annotations within the cropped window must be kept and shifted,
        # annotations outside of it dropped
        edf_file = self.tmp_testfile + "_crop_annotations.edf"
        outfile = self.tmp_testfile + "_crop_annotations_cropped.edf"
        header = highlevel.make_header()
        header["annotations"] = [
            [1.0, 0.5, "before"],
            [3.0, -1, "start"],
            [5.25, 1.5, "inside"],
            [7.0, -1, "stop"],
            [9.0, 0.5, "after"],
        ]
        signals = np.random.rand(2, 1000) * 100
        signal_headers = highlevel.make_signal_headers(["a", "b"], sample_frequency=100)
        highlevel.write_edf(edf_file, signals, signal_headers, header)

        highlevel.crop_edf(
            edf_file,
            new_file=outfile,
            start=3,
            stop=7,
            start_format="seconds",
            stop_format="seconds",
            verbose=False,
        )
        _, _, new_header = highlevel.read_edf(outfile)
        annotations = new_header["annotations"]
        self.assertEqual([a[2] for a in annotations], ["start", "inside"])
        np.testing.assert_allclose([a[0] for a in annotations], [0.0, 2.25])
        np.testing.assert_allclose([a[1] for a in annotations], [-1, 1.5])

    def test_drop_channel(self):
        signal_headers = highlevel.make_signal_headers(["ch" + str(i) for i in range(5)])
        signals = np.random.rand(5, 256 * 300) * 200  # 5 minutes of eeg
        signals = (signals - signals.min()) / (signals.max() - signals.min())
        highlevel.write_edf(self.drop_from, signals, signal_headers)

        dropped = highlevel.drop_channels(self.drop_from, to_keep=["ch1", "ch2"], verbose=True)

        signals2, signal_headers, _header = highlevel.read_edf(dropped)

        np.testing.assert_allclose(signals[1:3, :], signals2, atol=0.01)

        highlevel.drop_channels(self.drop_from, self.drop_from[:-4] + "2.edf", to_drop=["ch0", "ch1", "ch2"])
        signals2, signal_headers, _header = highlevel.read_edf(self.drop_from[:-4] + "2.edf")

        np.testing.assert_allclose(signals[3:, :], signals2, atol=0.01)

        with self.assertRaises(AssertionError):
            highlevel.drop_channels(self.drop_from, to_keep=["ch1"], to_drop=["ch3"])

    def test_drop_channel_bdf(self):
        # the default target must keep the .bdf extension, else the 24 bit
        # digital range is written to an EDF+ file and rejected
        bdf_file = self.tmp_testfile + "_drop_from.bdf"
        signal_headers = highlevel.make_signal_headers(
            ["ch" + str(i) for i in range(3)], digital_min=-8388608, digital_max=8388607
        )
        signals = np.random.randint(-8000000, 8000000, (3, 256 * 10), dtype=np.int32)
        highlevel.write_edf(bdf_file, signals, signal_headers, digital=True)

        to_drop = ["ch0"]
        dropped = highlevel.drop_channels(bdf_file, to_drop=to_drop)
        self.assertEqual(dropped, self.tmp_testfile + "_drop_from_dropped.bdf")
        # the caller's list is not modified
        self.assertEqual(to_drop, ["ch0"])

        signals2, signal_headers2, _ = highlevel.read_edf(dropped, digital=True)
        np.testing.assert_array_equal(signals[1:], signals2)
        self.assertEqual([s["label"] for s in signal_headers2], ["ch1", "ch2"])

    def test_annotation_bytestring(self):
        header = highlevel.make_header(
            technician="tech",
            recording_additional="radd",
            patientname="name",
            patient_additional="padd",
            patientcode="42",
            equipment="eeg",
            admincode="420",
            sex="Male",
            birthdate="05.09.1980",
        )
        annotations = [[0.01, b"-1", "begin"], [0.5, b"-1", "middle"], [10, -1, "end"]]
        header["annotations"] = annotations
        signal_headers = highlevel.make_signal_headers(["ch" + str(i) for i in range(3)])
        signals = np.random.rand(3, 256 * 300) * 200  # 5 minutes of eeg
        highlevel.write_edf(self.edfplus_data_file, signals, signal_headers, header)
        _, _, header2 = highlevel.read_edf(self.edfplus_data_file)
        highlevel.write_edf(self.edfplus_data_file, signals, signal_headers, header)
        _, _, header3 = highlevel.read_edf(self.edfplus_data_file)
        self.assertEqual(header2["annotations"], header3["annotations"])

    def test_change_polarity(self):
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        edf_file = os.path.join(data_dir, "tmp_polarity.edf")
        outfile = os.path.join(data_dir, "tmp_polarity_out.edf")

        signal_headers = highlevel.make_signal_headers(
            ["ch0", "ch1", "ch2"], sample_frequency=100, physical_min=-200, physical_max=200
        )
        signals = np.random.rand(3, 100 * 10) * 100
        highlevel.write_edf(edf_file, signals, signal_headers)
        orig, orig_sheads, _ = highlevel.read_edf(edf_file)

        def inverted_channels(file):
            """indices whose physical values were negated, to within the
            resolution the values are stored with"""
            new, _, _ = highlevel.read_edf(file)
            step = (orig_sheads[0]["physical_max"] - orig_sheads[0]["physical_min"]) / (
                orig_sheads[0]["digital_max"] - orig_sheads[0]["digital_min"]
            )
            return {i for i in range(len(new)) if np.allclose(new[i], -orig[i], atol=step / 2, rtol=0)}

        # select by label (case-insensitive), by index and by negative index
        for channels, expected in [
            (["ch1"], {1}),
            (["CH1"], {1}),
            ([1], {1}),
            ([-2], {1}),
            (["ch0", 2], {0, 2}),
            ("ch1", {1}),
            (1, {1}),
        ]:
            assert highlevel.change_polarity(edf_file, channels, new_file=outfile)
            assert inverted_channels(outfile) == expected, channels
            # the channels that were not selected must be untouched
            new, _, _ = highlevel.read_edf(outfile, digital=True)
            orig_dig, _, _ = highlevel.read_edf(edf_file, digital=True)
            for i in set(range(3)) - expected:
                np.testing.assert_array_equal(new[i], orig_dig[i])

        # the default target must not overwrite the source file (gh: the old
        # default resolved to the input path for .edf files)
        default_file = os.path.join(data_dir, "tmp_polarity_inverted.edf")
        highlevel.change_polarity(edf_file, ["ch1"])
        assert os.path.isfile(default_file)
        again, _, _ = highlevel.read_edf(edf_file)
        np.testing.assert_array_equal(again, orig)
        assert inverted_channels(default_file) == {1}

        # unknown labels and out-of-range indices must not pass silently
        with self.assertRaises(ValueError):
            highlevel.change_polarity(edf_file, ["not_a_channel"], new_file=outfile)
        with self.assertRaises(IndexError):
            highlevel.change_polarity(edf_file, [3], new_file=outfile)

    def test_change_polarity_asymmetric_range(self):
        # a physical range that does not straddle zero (e.g. SpO2 in %)
        # cannot be inverted by negating the digital values, the physical
        # range has to be negated as well
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        edf_file = os.path.join(data_dir, "tmp_polarity_asym.edf")
        outfile = os.path.join(data_dir, "tmp_polarity_asym_out.edf")

        signal_headers = highlevel.make_signal_headers(
            ["spo2"], dimension="%", sample_frequency=100, physical_min=0, physical_max=100
        )
        signals = np.random.rand(1, 100 * 10) * 100
        highlevel.write_edf(edf_file, signals, signal_headers)
        orig, orig_sheads, _ = highlevel.read_edf(edf_file)

        # verify=True does the physical round-trip check internally
        assert highlevel.change_polarity(edf_file, ["spo2"], new_file=outfile, verify=True)

        new, new_sheads, _ = highlevel.read_edf(outfile)
        step = 100 / (orig_sheads[0]["digital_max"] - orig_sheads[0]["digital_min"])
        np.testing.assert_allclose(new[0], -orig[0], atol=step / 2, rtol=0)
        # the physical range must have been negated to stay representable
        self.assertEqual(new_sheads[0]["physical_min"], -100)
        self.assertEqual(new_sheads[0]["physical_max"], 0)

    def test_deprecated_sample_rate(self):
        header = highlevel.make_header(
            technician="tech",
            recording_additional="radd",
            patientname="name",
            patient_additional="padd",
            patientcode="42",
            equipment="eeg",
            admincode="420",
            sex="Male",
            birthdate="05.09.1980",
        )
        annotations = [[0.01, b"-1", "begin"], [0.5, b"-1", "middle"], [10, -1, "end"]]
        header["annotations"] = annotations
        signal_headers = highlevel.make_signal_headers(["ch" + str(i) for i in range(3)])
        signal_headers[0]["sample_rate"] = 256
        signals = np.random.rand(3, 256 * 300) * 200  # 5 minutes of eeg
        with self.assertRaises(FutureWarning):
            highlevel.write_edf(self.edfplus_data_file, signals, signal_headers, header)


if __name__ == "__main__":
    # run_module_suite(argv=sys.argv)
    unittest.main()
