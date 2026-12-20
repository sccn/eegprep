# pop_spectopo

Plots channel or component power spectra and optional scalp maps at selected
frequencies. When no channel has a finite theta and radius, the spectra are
still drawn and the scalp-map frequency field is disabled.

```python
result, com = pop_spectopo(EEG, dataflag=1, freqs=[6, 10, 22], return_com=True)
```

`dataflag=1` plots channel spectra. `dataflag=0` plots component spectra and
requires ICA activations or ICA weights.

The result holds the outputs of EEGLAB in the same order. `spectra` is always
the spectra of the channels, in dB. For `dataflag=0` these are the channels of
the decomposition (`icachansind`), `speccomp` holds the
spectra of the components, one row per component of the decomposition with
zeros for the components left out by `icacomps`, and `contrib` holds the
percent relative variance of each analysed component at the frequency `freq`.

With `process="ERP"` the epochs are averaged in the precision the data have in
memory, and for `dataflag=0` the component spectra are those of the averaged
epochs. On continuous data with boundary events, the spectrum of each
continuous portion is computed on its own and a portion shorter than one window
is left out. The samples of `timerange` are counted from `xmin` at the sampling
rate.

Use `wintype="hamming"` (the default) or `wintype="blackmanharris"`. For a
Blackman-Harris analysis, `blckhn` divides the requested/default window length
before the next-power-of-two FFT length is chosen, matching EEGLAB.

For `dataflag=0`, the spectra panel overlays the bold black RMS-power curve of
the channel data, marks the analysis frequency with a vertical line, and draws
the scalp maps of the `nicamaps` components with the most power at that
frequency (labeled by component index) alongside the composite
power-at-frequency map, each joined to the marker by a leader line — matching
EEGLAB `spectopo`. Set `icamaps` to map specific components instead.

In an interactive window, click any spectrum trace to print its channel number
(channel spectra) or component number (component spectra) to the console, as in
EEGLAB.

The GUI's "Spectral and scalp map options" field accepts either Python
`key=value` pairs (e.g. `electrodes='off', style='blank'`) or the classic
`'key', value` pairs (e.g. `'electrodes', 'off', 'style', 'blank'`). Multiple
entries in either style are separated by commas.

When scripting, pass `plot='off'` to build and return the figure without
opening a window (`result['figure']`); the default `plot='on'` displays it.
