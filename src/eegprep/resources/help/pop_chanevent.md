# POP_CHANEVENT - Import events from a data channel

`pop_chanevent` detects rising, falling, or both edge types in one or more data
channels and converts them to EEG event records.

Usage:

```python
EEG = pop_chanevent(EEG, 1)
EEG, com = pop_chanevent(EEG, [1, 2], "edge", "leading", return_com=True)
```

Channel indices are EEGLAB-style 1-based values. Continuous 2-D datasets are
supported. Options can delete the event channel after import, replace existing
events, append to existing events, and compute event durations from leading and
trailing edges. `edgelen` fuses transitions separated by fewer than the given
number of samples. Binary channels use `typename` (default `chanN`) as their
event type; multivalued channels retain the value at each transition unless
`nbtype` requests a named type.

See also: POP_IMPORTEVENT

Call `pop_chanevent(EEG)` for channel, transform, edge direction, transition length, duration, and deletion options. The transitions list is marked `(click to select)`. The duration checkbox is marked `(set=yes)`, and `Delete event channel(s)?` is marked `(set = yes)`. Channels are 1-based. Duration requires leading edges: choosing `both` or `down (trailing)` clears and greys the duration checkbox. Both events at a coincident rising/falling latency retain their own types. Supported transforms are comparisons such as `X>0` and `X<10`.
