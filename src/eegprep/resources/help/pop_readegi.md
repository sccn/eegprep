# POP_READEGI - Import EGI Simple Binary

`pop_readegi(filename)` reads continuous or segmented EGI `.raw` files. `datachunks` selects 1-based frames or segments, `forceversion` overrides the header version, and `fileloc` accepts `auto`, a montage file, or blank. `return_com=True` returns the dataset and command. Cancel returns an empty command.

In the GUI, a segmented RAW file opens a frame and montage selector. The first montage matches the channel count of the recording. Check the cap model before applying it. A continuous recording opens directly.
