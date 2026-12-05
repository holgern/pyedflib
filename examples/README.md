# PyEDFlib examples

Install PyEDFlib and NumPy. The plotting examples require Matplotlib,
and `writeEDFFile.py` requires SciPy.

- `readEDFFile.py` prints the bundled sample file's header, annotations, and sample values.
- `plotEDFFile.py` plots the bundled record as stacked traces.
- `streamingEDFFile.py` animates successive windows of the bundled record.
- `writeEDFFile.py` writes simulated physical signals at different sample rates.
- `write_buffered_edf.py` buffers uneven digital chunks, pads the final partial record, and adds multiple timed annotations. It also shows how to set the record duration and annotation capacity.

Run the buffered example with `python examples/write_buffered_edf.py buffered.edf`.
