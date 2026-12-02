# pop_zapline_plus

Remove line noise and other narrow-band noise from continuous EEG with
Zapline-plus (Klug and Kloosterman 2022), which extends ZapLine
(de Cheveigné 2020).

```python
EEG = pop_zapline_plus(EEG, "noisefreqs", "line")
EEG = pop_zapline_plus(EEG, noisefreqs=[50, 100], chunkLength=0)
```

Leave the line noise frequency empty to detect noise peaks between 17 and 99 Hz,
enter `line` to find the stronger of 50 and 60 Hz, or enter the frequencies.
The detector threshold is in dB above the surrounding spectrum. With "Divide
data in chunks", each chunk of the recording is cleaned with its own spatial
filter; otherwise the whole recording is one chunk. With automatic detection,
the number of removed components is chosen per chunk; otherwise the number you
enter is removed.

Options are checked as in MATLAB, and a few degenerate inputs MATLAB accepts
are refused: a negative `fixedNremove`, `minChunkLength` or `segmentLength`,
`detailedFreqBounds*` vectors longer than two, and a noise frequency at or
above Nyquist.

EEGPrep extension (not in the MATLAB plugin): `extra_pass_db`, for example
`pop_zapline_plus(EEG, 'noisefreqs', 'line', 'extra_pass_db', 3)`, runs one
more cleaning pass at each noise frequency whose power still exceeds its
surroundings by that many dB, which happens when the line period is not a
whole number of samples (60 Hz at 200 Hz). It is off by default.

The report is stored in `EEG['etc']['zapline']`: the frequencies found, the
chunks, the components removed per chunk, the power at each noise frequency
before and after, and the fitted filters, which `zapline_plus_apply` re-applies
without re-fitting. EEGPrep draws no result figures.

Cite: Klug, M., and Kloosterman, N. A. (2022). Zapline-plus: A Zapline
extension for automatic and adaptive removal of frequency-specific noise
artifacts in M/EEG. Human Brain Mapping, 43(9), 2743-2758.
https://doi.org/10.1002/hbm.25832. de Cheveigné, A. (2020). ZapLine: A simple
and effective method to remove power line artifacts. NeuroImage, 207, 116356.
https://doi.org/10.1016/j.neuroimage.2019.116356.
