# pop_editeventvals

Edit individual event values.

Supported command-line actions include `changefield`, `delete`, `insert`,
`append`, `add`, and `sort`. Event indices shown to users are 1-based, matching
EEGLAB. For `append`, `insert`, and `add`, give the event number followed by
values in the original event field order. A `urevent` slot counts toward that
order, but EEGPrep assigns the link.

Enter latency and duration in seconds, or milliseconds if events have an
`epoch` field. EEGPrep stores both in samples. With fields `type`, `latency`,
`duration`, a 100 Hz recording starting at zero, and no epochs,
`append` with `[1, "Z", 3, 0.5]` places Z at sample 301 for 50 samples.

The new row inherits the epoch of the event at the insertion position.
An epoch supplied after latency does not change the sample already computed.

The current GUI keeps the EEGLAB-style field layout. Type an event number and
press Enter, or use the arrows, to show another event. The number stays inside
1 through the event count, matching the clamp in EEGLAB `pop_editeventvals.m`
lines 153-160. An edit is kept on the event you leave, and Ok records every
edit.
