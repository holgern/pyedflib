# PyEDFlib examples

Install PyEDFlib and NumPy. The plotting examples also require Matplotlib.

- `readEDFFile.py` prints the bundled sample file's header, annotations, and sample values.
- `plotEDFFile.py` plots the bundled record as stacked traces.
- `streamingEDFFile.py` animates successive windows of the bundled record.
- `writeEDFFile.py` writes simulated physical signals at different sample rates.
- `write_buffered_edf.py` writes digital samples one record at a time and adds a timed annotation.

Run the buffered example with `python examples/write_buffered_edf.py buffered.edf`.
