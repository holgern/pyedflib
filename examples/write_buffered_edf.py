"""Write arbitrary digital chunks and multiple annotations to an EDF+ file."""

import argparse

import numpy as np

import pyedflib


def write_buffered_edf(filename):
    headers = [
        pyedflib.highlevel.make_signal_header(label, sample_frequency=8)
        for label in ("first", "second")
    ]
    first = np.arange(9, dtype=np.int32)
    second = first + 100

    with pyedflib.EdfWriter(
        filename, len(headers), file_type=pyedflib.FILETYPE_EDFPLUS,
        buffered=True, pad_with="last",
    ) as writer:
        writer.setSignalHeaders(headers)
        # This example uses half-second records, with exactly four samples
        # per record at 8 Hz.
        writer.setDatarecordDuration(0.5)
        # EDF+ stores one annotation per annotation signal per data record.
        # Three half-second records with eight signals can store 24 events.
        writer.set_number_of_annotation_signals(8)

        # Chunk boundaries need not align with data records. When the writer
        # closes, it pads the final partial record with each channel's last sample.
        writer.writeSamples([first[:3], second[:3]], digital=True)
        writer.writeSamples([first[3:], second[3:]], digital=True)
        for index in range(16):
            if writer.writeAnnotation(index * 0.08, 0.02, f"event {index + 1}") < 0:
                raise OSError("Unable to write an EDF annotation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", help="Output EDF+ file")
    write_buffered_edf(parser.parse_args().filename)
