"""Write two digital EDF+ records and an annotation."""

import argparse

import numpy as np

import pyedflib


def write_buffered_edf(filename):
    headers = [
        pyedflib.highlevel.make_signal_header(label, sample_frequency=8)
        for label in ("first", "second")
    ]
    with pyedflib.EdfWriter(filename, len(headers), file_type=pyedflib.FILETYPE_EDFPLUS) as writer:
        writer.setSignalHeaders(headers)
        # The record lasts one second. Store eight samples per channel,
        # with the complete first channel followed by the second.
        first_record = np.arange(16, dtype=np.int32)
        second_record = first_record + 16
        for record in (first_record, second_record):
            if writer.blockWriteDigitalSamples(record) != 0:
                raise OSError("Unable to write an EDF data record")
        writer.writeAnnotation(0.5, 0.25, "example event")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", help="Output EDF+ file")
    write_buffered_edf(parser.parse_args().filename)
