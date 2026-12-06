# POP_IMPORTDATA - Import numeric data into an EEG dataset

`pop_importdata` creates an EEG dictionary from an array or supported numeric
file.

Usage:

```python
EEG = pop_importdata("data", "signals.tsv", "srate", 250)
EEG, com = pop_importdata("data", array, "srate", 500, return_com=True)
```

Supported array sources include Python arrays and text, CSV, TSV, NumPy, and
MATLAB array files. Provide `nbchan`, `pnts`, `srate`, `xmin`, and metadata
options when they cannot be inferred from the file.

In the **Data file/array** field, enter a numeric variable from the current
EEGPrep console (for example, `aa`), a nested numeric list, or a NumPy
constructor such as `np.zeros((10, 1000))`. **Python array** and **Auto detect**
both accept these inputs. The supported constructors are `np.array`, `np.zeros`,
`np.ones`, `np.full`, `np.arange`, and `np.linspace`, with literal arguments.
For other calculations, assign the result to a variable in the console first.
Use **MAT file (.mat)** to read data stored in a MAT file.

See also: POP_LOADSET

Call with no arguments, or with `gui=True`, to open import options. The form includes metadata, channel locations, and ICA matrices. ASCII samples-by-channels input is transposed unless `nbchan` specifies otherwise. Imported samples are float32; absent names and locations stay empty. `srate=0` uses and records 1 Hz.
