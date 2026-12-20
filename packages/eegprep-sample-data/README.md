# eegprep-sample-data

The two EEGLAB sample recordings that EEGPrep opens with `eegprep-console cont`
and `eegprep-console epoch`.

`pip install "eegprep[full]"` installs this package. A plain
`pip install eegprep` does not, which keeps that download about 7 MB smaller.

| file | recording |
| --- | --- |
| `eeglab_data.set`, `eeglab_data.fdt` | continuous: 32 channels, 30,504 samples at 128 Hz (238 s), 154 events |
| `eeglab_data_epochs_ica.set`, `eeglab_data_epochs_ica.fdt` | epoched with ICA: 32 channels, 80 epochs of 384 samples (-1 to 2 s), 32 components |

They are byte-identical copies of the files in the `sample_data` folder of the
[EEGPrep repository](https://github.com/sccn/eegprep).

## Use

```python
from eegprep import pop_loadset
from eegprep_sample_data import path

EEG = pop_loadset(path() / "eeglab_data.set")
```
