POP_SELECT - Select a subset of EEG data.

Usage:
  EEG = pop_select(EEG, 'key', value, ...)

Common options:
  'time'       - time range to retain, in seconds.
  'rmtime'     - time range to remove, in seconds. On continuous data, a
                 range that starts after the last sample removes nothing and
                 prints a warning, as in EEGLAB after sccn/eeglab issue 1012.
  'point'      - sample range to retain. On epoched data, 'point' excludes
                 the last sample of the range, as in EEGLAB. On continuous
                 data, 'point' includes both endpoints.
  'rmpoint'    - sample range to remove. On continuous data, a range that
                 starts after the last sample removes nothing and prints a
                 warning, as in EEGLAB after sccn/eeglab issue 1012.
  'trial'      - epoch indices to retain. With sorttrial off, a repeated
                 index is kept at its first position. trial [5 4 3 2 1 5]
                 stays [5 4 3 2 1]. EEGLAB unique_bc keeps the last copy,
                 [4 3 2 1 5] (pop_select.m lines 282-286).
  'rmtrial'    - epoch indices to remove.
  'channel'    - channel labels or EEGPrep channel indices to retain.
  'rmchannel'  - channel labels or EEGPrep channel indices to remove.
  'chantype'   - channel types to retain.
  'rmchantype' - channel types to remove.

Use a list for several labels, such as channel=['F3', 'Cz']. Lists skip
missing labels silently. If the channel table exists but none of the
requested labels match, channel returns zero channels. Without a channel
table, select by index, for example channel=[0] for the first channel.

For channel, nochannel and rmchannel, a plain string must match one label.
For example, 'F3 Cz' raises an error unless it matches one label.

Calling pop_select(EEG) opens the dialog. It reports an error for a label
absent from all selected datasets.

Python channel, nochannel, and rmchannel arguments use zero-based indices:
0 through EEG['nbchan'] - 1. The GUI uses one-based numbers: 1 through
EEG['nbchan']. Subtract 1 from EEGLAB channel numbers before calling Python,
or pass channel labels such as channel=['Cz', 'Pz']. After cropping channels,
use the current dataset's count. Python range errors report the invalid
indices, nbchan, and both valid ranges. GUI errors preserve the entered
channel numbers and give the valid one-based range.
