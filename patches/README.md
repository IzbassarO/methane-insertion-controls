# Correction of the training window in marss2l 0.2.14

The training experiment (Supporting Information, Section "Training experiment", paragraph "An error in
the package") uses the data loader of [marss2l](https://github.com/UNEP-IMEO-MARS/marss2l), the package
of the MARS-S2L developers, with one correction.

## The error

During training the loader cuts a window out of each image. For an image with a plume it calls
`sample_window` in `marss2l/sampling.py`, which expects the size of the image as one number. The loader
(`postprocess_item` in `marss2l/loaders.py`) passes two numbers, `(rows, columns)`. With windows of 192
pixels in images of 200 pixels, every such call ends with

    TypeError: unsupported operand type(s) for -: 'tuple' and 'int'

- For an **inserted plume** the loader catches the error, writes it to its log and returns the image
  without the plume and without a label. If nobody reads the log, all insertions are lost unnoticed.
- For a **real plume** the error is not caught and the program stops.

With windows as large as the images (200 pixels, the default) `sample_window` is not called and the
error does not appear. It does not tell how the published network was trained: the version of the code
or the window may have been different.

To see the error with the unchanged package:

```python
from marss2l.sampling import sample_window
from rasterio.windows import Window

plume = Window(col_off=80, row_off=60, width=40, height=30)
sample_window(plume, window_size_training=192, window_size_data=(200, 200))  # TypeError
sample_window(plume, window_size_training=192, window_size_data=200)         # works
```

## The correction

There are two equal versions. Both pass one number; the images of the archive are square.

- `marss2l_window.py` changes the call while a program runs. The training programs of this repository
  load it by themselves (`src/insertion_controls/injection/training_insertion.py`), so **nothing has to
  be done** to repeat the experiment.
- `marss2l_0.2.14_window_192.patch` changes the installed package, for use outside this repository:

```bash
cd "$(python -c 'import marss2l, pathlib; print(pathlib.Path(marss2l.__file__).parents[1])')"
patch -p1 --dry-run < /path/to/marss2l_0.2.14_window_192.patch   # only a test
patch -p1 < /path/to/marss2l_0.2.14_window_192.patch
```

## License

The files in this folder change marss2l and are therefore under its license, LGPL-3.0-or-later
(<https://www.gnu.org/licenses/lgpl-3.0.html>). The rest of the repository is under the MIT license.
