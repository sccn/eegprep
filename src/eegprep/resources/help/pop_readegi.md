# POP_READEGI - Import EGI Simple Binary

`pop_readegi(filename)` reads continuous or segmented EGI `.raw` files. Use `gui=True` for 1-based frame/segment selection, a forced file version, and channel-location selection (`auto`, a file path, or blank). `return_com=True` returns the dataset and command. Cancel returns an empty command.

In the GUI, a segmented RAW file opens a frame and montage selector. The first montage matches the channel count of the recording. Check the cap model before applying it. A continuous recording opens directly.
