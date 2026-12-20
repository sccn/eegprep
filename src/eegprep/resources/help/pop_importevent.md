# POP_IMPORTEVENT - Import event information

`pop_importevent` imports event records from a text table or record sequence.

Usage:

```python
EEG = pop_importevent(EEG, "event", "events.tsv", "append", "no")
EEG, com = pop_importevent(EEG, "event", records, return_com=True)
```

Imported events are normalized into EEGLAB-style event dictionaries with
1-based sample latencies. Existing events are appended by default; use
`"append", "no"` to replace them. `timeunit` gives the latency unit in seconds,
so millisecond tables use `1e-3`; use `numpy.nan` when values are already sample
positions. Duration values use the same unit and are converted to sample counts.

`align` aligns an imported event to an existing event: `0` aligns the first
events, a positive value selects that zero-based offset in the existing table,
and a negative value selects a later imported event to align to the first
existing event. `optimalign="on"` additionally estimates a sampling-rate ratio
when alignment is requested. `indices` contains 1-based event indices to update
instead of appending rows. Use `delim` for a delimiter that cannot be inferred
from the filename, for example `"delim", ","` for comma-separated `.txt` data.

See also: POP_CHANEVENT, POP_IMPORTPRES, POP_IMPORTERPLAB

In the **Event file or array** field, enter a variable from the current EEGPrep
console (an event array, structured event array, or file path), an event list or
dictionary literal, or a NumPy constructor such as `np.array([[1, 0.25], [2, 0.5]])`
with literal arguments. An existing file of the same name takes priority. Sequence
and numeric array inputs require **Input field (column) names** in column order,
whereas event dictionary and structured array records carry their own field names.

Call `pop_importevent(EEG)` to open field mapping, header lines, units, append, indices, and alignment options. Field names follow the file column order, and the reserved `latency` and `type` fields must be lowercase. For `Type Latency` headers, use `fields=["type", "latency"]` and `skipline=1`. If the import fails, the dialog shows the error and stays open with your file and settings. Cancel preserves EEG and history.
